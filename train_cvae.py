"""Train Shadovane's conditional VAE (Phase 1: tabular only, no 3D meshes).

Trains on the TRAIN split only and validates on the VAL split. The TEST
split is never read.

What the cVAE learns: given fixed hardpoints + a target Cd, generate the 15
free aero parameters of a real car design. The physics-guided loss adds a
term from the FROZEN AeroSurrogate: the generated design's predicted Cd must
match the target Cd.

Normalization: every parameter is scaled to [-1, 1] with the TRAIN-split
min/max (saved to models/normalization.json for generate.py). Cd is scaled
the same way for the conditioning vector.

Run:
    python train_cvae.py [--epochs 200] [--batch-size 128] [--lr 1e-3]
                         [--beta-kl 1.0] [--lambda-aero 100.0]
                         [--out models/cvae.pt]

Smoke test (2 epochs, proves the loop runs end to end):
    python train_cvae.py --epochs 2 --out models/cvae_smoke.pt
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import config
from models.cvae import ConditionalVAE, cvae_loss
from models.surrogate import load_frozen_surrogate

DEVICE = torch.device("cpu")


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train/val splits from the merged parquet (test never read)."""
    df = pd.read_parquet(config.DATA_PATH)
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)
    return train, val


def build_tensors(
    frame: pd.DataFrame,
    param_mins: np.ndarray,
    param_maxs: np.ndarray,
    cd_min: float,
    cd_max: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (aero, cond, hardpoints, target_cd) tensors for one split.

    aero: (N, 15) normalized aero params. cond: (N, 9) = [Cd_norm, hardpoints_norm].
    hardpoints: (N, 8) normalized hardpoints. target_cd: (N,) physical Cd.
    """
    params = frame[list(config.RAW_GEOMETRY_COLUMNS)].to_numpy(dtype=np.float64)
    params_norm = config.normalize_params(params, param_mins, param_maxs)
    cd = frame["average_cd"].to_numpy(dtype=np.float64)
    cd_norm = 2.0 * (cd - cd_min) / (cd_max - cd_min) - 1.0

    aero = torch.from_numpy(params_norm[:, list(config.AERO_IDX)].astype(np.float32))
    hardpoints = torch.from_numpy(params_norm[:, list(config.HARDPOINT_IDX)].astype(np.float32))
    cond = torch.cat([torch.from_numpy(cd_norm.astype(np.float32)).unsqueeze(1), hardpoints], dim=1)
    target_cd = torch.from_numpy(cd.astype(np.float32))
    return aero, cond, hardpoints, target_cd


@torch.no_grad()
def evaluate(
    model: ConditionalVAE,
    loader: DataLoader,
    surrogate,
    param_mins_t: torch.Tensor,
    param_maxs_t: torch.Tensor,
    cd_min: float,
    cd_max: float,
    beta_kl: float,
    lambda_aero: float,
) -> dict[str, float]:
    """Mean loss components on a split (no gradient)."""
    model.eval()
    totals = {"recon": 0.0, "kl": 0.0, "aero": 0.0, "total": 0.0}
    n_batches = 0
    for aero, cond, hardpoints, target_cd in loader:
        _, parts = cvae_loss(
            aero, cond, hardpoints, target_cd, model, surrogate,
            param_mins_t, param_maxs_t, cd_min, cd_max, beta_kl, lambda_aero,
        )
        for key in totals:
            totals[key] += parts[key]
        n_batches += 1
    return {key: value / max(n_batches, 1) for key, value in totals.items()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--beta-kl", type=float, default=config.BETA_KL)
    parser.add_argument("--lambda-aero", type=float, default=config.LAMBDA_AERO)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--out", type=str, default=str(config.CVAE_PATH))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_df, val_df = load_splits()
    print(f"train rows={len(train_df)} val rows={len(val_df)} (test split never read)")

    # Normalization bounds from TRAIN only (no leakage from val).
    train_params = train_df[list(config.RAW_GEOMETRY_COLUMNS)].to_numpy(dtype=np.float64)
    param_mins = train_params.min(axis=0)
    param_maxs = train_params.max(axis=0)
    cd_min = float(train_df["average_cd"].min())
    cd_max = float(train_df["average_cd"].max())
    config.save_normalization(param_mins, param_maxs, cd_min, cd_max)
    print(f"Cd range (train): [{cd_min:.4f}, {cd_max:.4f}]")

    param_mins_t = torch.from_numpy(param_mins.astype(np.float32))
    param_maxs_t = torch.from_numpy(param_maxs.astype(np.float32))

    train_tensors = build_tensors(train_df, param_mins, param_maxs, cd_min, cd_max)
    val_tensors = build_tensors(val_df, param_mins, param_maxs, cd_min, cd_max)
    train_loader = DataLoader(
        TensorDataset(*train_tensors), batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(TensorDataset(*val_tensors), batch_size=args.batch_size)

    print("Loading frozen AeroSurrogate (weights from ONNX, never retrained)...")
    surrogate = load_frozen_surrogate()

    model = ConditionalVAE()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(
        f"Training cVAE: epochs={args.epochs} batch={args.batch_size} "
        f"latent={config.LATENT_DIM} hidden={config.HIDDEN_DIM} "
        f"beta_kl={args.beta_kl} lambda_aero={args.lambda_aero}"
    )
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_parts = {"recon": 0.0, "kl": 0.0, "aero": 0.0, "total": 0.0}
        n_batches = 0
        for aero, cond, hardpoints, target_cd in train_loader:
            optimizer.zero_grad()
            loss, parts = cvae_loss(
                aero, cond, hardpoints, target_cd, model, surrogate,
                param_mins_t, param_maxs_t, cd_min, cd_max,
                args.beta_kl, args.lambda_aero,
            )
            loss.backward()
            optimizer.step()
            for key in epoch_parts:
                epoch_parts[key] += parts[key]
            n_batches += 1
        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            val_parts = evaluate(
                model, val_loader, surrogate, param_mins_t, param_maxs_t,
                cd_min, cd_max, args.beta_kl, args.lambda_aero,
            )
            train_avg = {k: v / max(n_batches, 1) for k, v in epoch_parts.items()}
            print(
                f"epoch {epoch:4d} | train total={train_avg['total']:.4f} "
                f"recon={train_avg['recon']:.4f} kl={train_avg['kl']:.4f} aero={train_avg['aero']:.6f} "
                f"| val total={val_parts['total']:.4f} recon={val_parts['recon']:.4f} "
                f"kl={val_parts['kl']:.4f} aero={val_parts['aero']:.6f}",
                flush=True,
            )

    print(f"Training done in {time.perf_counter() - started:.1f}s")
    torch.save(model.state_dict(), args.out)
    print(f"Saved cVAE weights to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
