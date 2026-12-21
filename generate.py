"""Generate aero-body parameters for a target Cd (Shadovane Phase 1).

Samples latent vectors from the trained cVAE, decodes candidate aero
parameters for the user's fixed hardpoints + target Cd, scores every
candidate with the frozen AeroSurrogate, and prints the best one.

Falsification check (the point of Phase 1): does the surrogate predict
Cd ~= target Cd for the generated design, and are all 15 generated aero
parameters inside the valid physical min/max bounds of the dataset?

Usage:
    python generate.py --target-cd 0.22
    python generate.py --target-cd 0.24 --car-length 40 --car-width 50
    python generate.py --target-cd 0.22 --n-candidates 1000 --seed 7

Hardpoint flags are the 8 package dimensions in raw units (deltas in mm /
degrees around the baseline DrivAer model, same units as the dataset).
Omitted hardpoints default to their TRAIN-split means.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

import config
from models.cvae import ConditionalVAE
from models.surrogate import load_frozen_surrogate

DEVICE = torch.device("cpu")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-cd", type=float, default=config.DEFAULT_TARGET_CD,
                        help="Target drag coefficient (data range 0.20-0.32)")
    parser.add_argument("--n-candidates", type=int, default=config.N_CANDIDATES,
                        help="Latent samples drawn per call")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--model", type=str, default=str(config.CVAE_PATH),
                        help="Trained cVAE weights")
    # The 8 hardpoints, in raw units. Defaults (None) = train-split means.
    parser.add_argument("--car-length", type=float, default=None)
    parser.add_argument("--car-width", type=float, default=None)
    parser.add_argument("--roof-height", type=float, default=None)
    parser.add_argument("--greenhouse-angle", type=float, default=None)
    parser.add_argument("--windscreen-length", type=float, default=None)
    parser.add_argument("--rear-window-length", type=float, default=None)
    parser.add_argument("--front-bumper-length", type=float, default=None)
    parser.add_argument("--trunklid-length", type=float, default=None)
    return parser.parse_args(argv)


# Cd range present in the merged training data. Targets outside it ask
# the cVAE to extrapolate beyond every design it has seen.
CD_DATA_MIN = 0.20
CD_DATA_MAX = 0.32
# At mean hardpoints the Phase 2 setup could not reach Cd 0.20; the
# observed floor was about 0.2055. Targets below it are legal input
# but should warn instead of silently missing.
CD_REACHABLE_FLOOR = 0.2055


def validate_args(args: argparse.Namespace) -> list[str]:
    """Validate CLI input. Returns warnings; raises ValueError on
    input that cannot produce a meaningful design."""
    if not CD_DATA_MIN <= args.target_cd <= CD_DATA_MAX:
        raise ValueError(
            f"--target-cd {args.target_cd} is outside the training "
            f"data range [{CD_DATA_MIN}, {CD_DATA_MAX}]. The model "
            "has never seen such a design; pick a target inside "
            "the range."
        )
    if args.n_candidates < 1:
        raise ValueError(
            f"--n-candidates must be at least 1, got {args.n_candidates}."
        )
    warnings = []
    if args.target_cd < CD_REACHABLE_FLOOR:
        warnings.append(
            f"Target Cd {args.target_cd:.4f} is below the observed "
            f"reachable floor of about {CD_REACHABLE_FLOOR} at mean "
            "hardpoints. Generation will run, but expect the best "
            "candidate to miss the target."
        )
    return warnings


HARDPOINT_FLAG = {
    "a_car_length": "car_length",
    "a_car_width": "car_width",
    "a_car_roof_height": "roof_height",
    "a_car_green_house_angle": "greenhouse_angle",
    "d_winscreen_length": "windscreen_length",
    "d_rear_window_length": "rear_window_length",
    "h_front_bumper_length": "front_bumper_length",
    "g_trunklid_length": "trunklid_length",
}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        warnings = validate_args(args)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2
    for warning in warnings:
        print(f"warning: {warning}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    param_mins, param_maxs, cd_min, cd_max = config.load_normalization()
    param_mins_t = torch.from_numpy(param_mins.astype(np.float32))
    param_maxs_t = torch.from_numpy(param_maxs.astype(np.float32))

    # Hardpoints: CLI values where given, else train-split means.
    df = pd.read_parquet(config.DATA_PATH)
    train = df[df["split"] == "train"]
    train_means = train[list(config.RAW_GEOMETRY_COLUMNS)].mean()
    hardpoints_raw = np.array(
        [
            getattr(args, HARDPOINT_FLAG[col]) if getattr(args, HARDPOINT_FLAG[col]) is not None
            else float(train_means[col])
            for col in config.HARDPOINT_COLUMNS
        ],
        dtype=np.float64,
    )

    # Conditioning vector: [Cd_target (normalized), hardpoints (normalized)].
    cd_norm = 2.0 * (args.target_cd - cd_min) / (cd_max - cd_min) - 1.0
    hp_norm = config.normalize_params(
        hardpoints_raw,
        param_mins[list(config.HARDPOINT_IDX)],
        param_maxs[list(config.HARDPOINT_IDX)],
    )
    cond = torch.from_numpy(
        np.concatenate([[cd_norm], hp_norm]).astype(np.float32)
    ).unsqueeze(0)

    print(f"Target Cd: {args.target_cd:.4f} (data range [{cd_min:.4f}, {cd_max:.4f}])")
    print("Hardpoints (raw units):")
    for col, value in zip(config.HARDPOINT_COLUMNS, hardpoints_raw):
        print(f"  {col:28s} {value:9.3f}")

    # Load the trained cVAE and the frozen surrogate.
    model = ConditionalVAE()
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.eval()
    surrogate = load_frozen_surrogate()

    # Sample candidates from the prior and decode.
    with torch.no_grad():
        aero_norm = model.sample(cond, n_samples=args.n_candidates)[0]  # (N, 15)
        # Assemble full 23-param vectors (hardpoints fixed, aero generated).
        full_norm = torch.empty(args.n_candidates, config.N_PARAMS)
        full_norm[:, list(config.HARDPOINT_IDX)] = torch.from_numpy(hp_norm.astype(np.float32))
        full_norm[:, list(config.AERO_IDX)] = aero_norm
        pred_cd = surrogate.predict_cd_from_normalized(full_norm, param_mins_t, param_maxs_t)
        errors = torch.abs(pred_cd - args.target_cd)
        best = int(torch.argmin(errors))

    best_aero_norm = aero_norm[best].numpy()
    best_aero_raw = config.denormalize_params(
        best_aero_norm,
        param_mins[list(config.AERO_IDX)],
        param_maxs[list(config.AERO_IDX)],
    )
    best_cd = float(pred_cd[best])
    print(f"\nCandidates sampled: {args.n_candidates} | best |pred Cd - target| = {float(errors[best]):.4f}")
    print(f"Best candidate predicted Cd: {best_cd:.4f} (target {args.target_cd:.4f}, error {best_cd - args.target_cd:+.4f})")

    # Bounds check: every generated aero param must lie inside the
    # train-split min/max for that parameter.
    print("\nGenerated aero parameters (raw units) + bounds check:")
    all_in_bounds = True
    for col, value in zip(config.AERO_COLUMNS, best_aero_raw):
        lo = float(param_mins[list(config.RAW_GEOMETRY_COLUMNS).index(col)])
        hi = float(param_maxs[list(config.RAW_GEOMETRY_COLUMNS).index(col)])
        in_bounds = lo <= value <= hi
        all_in_bounds = all_in_bounds and in_bounds
        print(f"  {col:32s} {value:9.3f}  [{lo:9.3f}, {hi:9.3f}]  {'OK' if in_bounds else 'OUT OF BOUNDS'}")

    print(f"\nFalsification: predicted Cd ~= target Cd? {'YES' if abs(best_cd - args.target_cd) < 0.01 else 'NO (|err| >= 0.01)'}")
    print(f"Falsification: all aero params in bounds? {'YES' if all_in_bounds else 'NO'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
