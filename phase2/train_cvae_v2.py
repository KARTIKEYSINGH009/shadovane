from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import AERO_IDX, HARDPOINT_IDX, RAW_GEOMETRY_COLUMNS, load_normalization
from phase2.cvae_v2 import ConditionalVAEv2, assemble_full_23, cvae_v2_loss, kl_beta_schedule, normalize_cd, save_cvae
from phase2.student import encode_categoricals, load_student

SEED = 42
DATA_CSV = Path.home() / "workspace" / "aerosurrogate" / "data" / "drivaer_merged_for_gemini.csv"
STUDENT_CKPT = Path("phase2/student.pt")
OUT_CKPT = Path("phase2/cvae_v2.pt")
OUT_METRICS = Path("phase2/cvae_v2_metrics.json")
BATCH_SIZE = 128
MAX_EPOCHS = 250
WARMUP_EPOCHS = 40
BETA_MAX = 0.05
FREE_BITS = 0.25
LAMBDA_AERO = 500.0
LR = 2e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 35
KL_COLLAPSE_THRESHOLD = 0.5


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def normalize_geo(values, mins, maxs):
    span = np.where(maxs > mins, maxs - mins, 1.0)
    return (2.0 * (values - mins) / span - 1.0).astype(np.float32)


def prepare_tensors(df, mins, maxs, cd_min, cd_max):
    geo = df[list(RAW_GEOMETRY_COLUMNS)].to_numpy(dtype=np.float64)
    norm23 = torch.from_numpy(normalize_geo(geo, mins, maxs))
    hp_norm = norm23[:, list(HARDPOINT_IDX)]
    aero_norm = norm23[:, list(AERO_IDX)]
    cd_raw = torch.from_numpy(df["average_cd"].to_numpy(dtype=np.float32))
    cd_norm = normalize_cd(cd_raw, cd_min, cd_max).unsqueeze(-1)
    body_oh, wheel_oh = encode_categoricals(df["body_style"].tolist(), df["wheel_type"].tolist(), dtype=torch.float32)
    cond = torch.cat([cd_norm, hp_norm, body_oh, wheel_oh], dim=-1)
    return aero_norm, hp_norm, body_oh, wheel_oh, cond, cd_raw


def evaluate_epoch(model, student, loader, beta):
    model.eval()
    sums = {"total": 0.0, "recon": 0.0, "kl_raw": 0.0, "aero": 0.0}
    n_total = 0
    with torch.no_grad():
        for aero_b, hp_b, body_b, wheel_b, cond_b, cd_b in loader:
            bs = aero_b.shape[0]
            mu, logvar = model.encode(aero_b, cond_b)
            x_recon = model.decode(mu, cond_b)
            full_23 = assemble_full_23(hp_b, x_recon, HARDPOINT_IDX, AERO_IDX)
            student_cd = student.predict_cd(full_23, body_b, wheel_b)
            losses = cvae_v2_loss(aero_b, x_recon, mu, logvar, student_cd, cd_b, beta=beta, lambda_aero=LAMBDA_AERO, free_bits=FREE_BITS)
            for k in sums:
                sums[k] += float(losses[k].item()) * bs
            n_total += bs
    return {k: v / max(n_total, 1) for k, v in sums.items()}


def main():
    t0 = time.time()
    seed_everything(SEED)
    student, _ = load_student(STUDENT_CKPT, map_location="cpu", freeze=True)
    mins, maxs, cd_min, cd_max = load_normalization()
    mins = np.asarray(mins, dtype=np.float64); maxs = np.asarray(maxs, dtype=np.float64)
    df = pd.read_csv(DATA_CSV)
    df["wheel_type"] = df["design_id"].str.split("_").str[2]
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    tr_tensors = prepare_tensors(train_df, mins, maxs, cd_min, cd_max)
    va_tensors = prepare_tensors(val_df, mins, maxs, cd_min, cd_max)
    train_hp_mean_norm = tr_tensors[1].mean(dim=0).numpy()
    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(*tr_tensors), batch_size=BATCH_SIZE, shuffle=True, generator=gen)
    val_loader = DataLoader(TensorDataset(*va_tensors), batch_size=BATCH_SIZE, shuffle=False)
    model = ConditionalVAEv2(aero_dim=15, cond_dim=15, latent_dim=6, hidden_dim=96, dropout=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)
    best_val_loss = float("inf"); best_state = None; best_epoch = 0; no_improve = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        beta = kl_beta_schedule(epoch, WARMUP_EPOCHS, BETA_MAX)
        model.train()
        tr_sums = {"total": 0.0, "recon": 0.0, "kl_raw": 0.0, "aero": 0.0}; n_tr = 0
        for aero_b, hp_b, body_b, wheel_b, cond_b, cd_b in train_loader:
            bs = aero_b.shape[0]
            optimizer.zero_grad(set_to_none=True)
            x_recon, mu, logvar = model(aero_b, cond_b)
            full_23 = assemble_full_23(hp_b, x_recon, HARDPOINT_IDX, AERO_IDX)
            student_cd = student.predict_cd(full_23, body_b, wheel_b)
            losses = cvae_v2_loss(aero_b, x_recon, mu, logvar, student_cd, cd_b, beta=beta, lambda_aero=LAMBDA_AERO, free_bits=FREE_BITS)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            for k in tr_sums:
                tr_sums[k] += float(losses[k].item()) * bs
            n_tr += bs
        scheduler.step()
        tr_avg = {k: v / max(n_tr, 1) for k, v in tr_sums.items()}
        val_avg = evaluate_epoch(model, student, val_loader, beta=BETA_MAX)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | beta={beta:.4f} | tr_recon={tr_avg['recon']:.4f} tr_kl={tr_avg['kl_raw']:.3f} tr_aero={tr_avg['aero']:.6f} | va_recon={val_avg['recon']:.4f} va_kl={val_avg['kl_raw']:.3f} va_aero={val_avg['aero']:.6f}", flush=True)
        if epoch >= WARMUP_EPOCHS:
            if val_avg["total"] < best_val_loss - 1e-5:
                best_val_loss = val_avg["total"]; best_state = copy.deepcopy(model.state_dict()); best_epoch = epoch; no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_total={best_val_loss:.5f})")
                    break
    assert best_state is not None
    model.load_state_dict(best_state); model.eval()
    final_tr = evaluate_epoch(model, student, train_loader, beta=BETA_MAX)
    final_va = evaluate_epoch(model, student, val_loader, beta=BETA_MAX)
    target_cd_val = 0.22
    hp_mean_t = torch.from_numpy(train_hp_mean_norm).unsqueeze(0)
    body_oh, wheel_oh = encode_categoricals("fastback", "WWC", dtype=torch.float32)
    cd_norm_t = torch.tensor([[normalize_cd(target_cd_val, cd_min, cd_max)]], dtype=torch.float32)
    cond_probe = torch.cat([cd_norm_t, hp_mean_t, body_oh.unsqueeze(0), wheel_oh.unsqueeze(0)], dim=-1)
    samples_aero = model.sample(cond_probe, n_samples=500, generator=torch.Generator().manual_seed(SEED))
    full_23_probe = assemble_full_23(hp_mean_t.expand(500, -1), samples_aero, HARDPOINT_IDX, AERO_IDX)
    with torch.no_grad():
        probe_cds = student.predict_cd(full_23_probe, body_oh.unsqueeze(0).expand(500, -1), wheel_oh.unsqueeze(0).expand(500, -1)).numpy()
    cd_std = float(np.std(probe_cds)); mean_param_std = float(samples_aero.std(dim=0).mean().item())
    best_probe_err = float(np.min(np.abs(probe_cds - target_cd_val)))
    kl_ok = final_va["kl_raw"] > KL_COLLAPSE_THRESHOLD
    print("-" * 72)
    print(f"Final Train | recon={final_tr['recon']:.4f}, KL={final_tr['kl_raw']:.3f}, aero={final_tr['aero']:.6f}")
    print(f"Final Val   | recon={final_va['recon']:.4f}, KL={final_va['kl_raw']:.3f}, aero={final_va['aero']:.6f}")
    print(f"Probe (500 samples @ Cd=0.22 fastback WWC) | Cd std={cd_std:.5f}, mean param std={mean_param_std:.4f}, best err={best_probe_err:.5f}, cd mean={float(np.mean(probe_cds)):.5f}")
    print(f"COLLAPSE CHECK: {'PASS' if kl_ok else 'FAIL'} (val KL={final_va['kl_raw']:.3f} vs {KL_COLLAPSE_THRESHOLD})")
    metrics = {
        "seed": SEED, "best_epoch": best_epoch,
        "hyperparams": {"latent_dim": 6, "hidden_dim": 96, "dropout": 0.15, "beta_max": BETA_MAX,
                        "warmup_epochs": WARMUP_EPOCHS, "free_bits": FREE_BITS, "lambda_aero": LAMBDA_AERO},
        "final_train": final_tr, "final_val": final_va,
        "probe_022_fastback_wwc": {"n_samples": 500, "cd_mean": float(np.mean(probe_cds)), "cd_std": cd_std,
                                   "mean_param_std": mean_param_std, "best_abs_error": best_probe_err},
        "collapse_check_passed": kl_ok, "runtime_sec": round(time.time() - t0, 2),
    }
    norm_dict = {"mins": mins.astype(np.float32).tolist(), "maxs": maxs.astype(np.float32).tolist(),
                 "cd_min": float(cd_min), "cd_max": float(cd_max)}
    save_cvae(OUT_CKPT, model, train_hp_mean_norm, norm_dict, metrics)
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_CKPT} and {OUT_METRICS} in {metrics['runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
