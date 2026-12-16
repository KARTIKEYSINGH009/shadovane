from __future__ import annotations

import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset

AERO_MODELS_DIR = Path.home() / "workspace" / "aerosurrogate" / "src" / "models"
if str(AERO_MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(AERO_MODELS_DIR))

from train_pooled_surrogate import (  # noqa: E402
    GEO_COLS,
    build_features,
    fit_blend_weights,
    make_models,
)

from config import RAW_GEOMETRY_COLUMNS, load_normalization  # noqa: E402
from phase2.student import StudentSurrogate, encode_categoricals, save_student  # noqa: E402

SEED = 42
DATA_CSV = Path.home() / "workspace" / "aerosurrogate" / "data" / "drivaer_merged_for_gemini.csv"
OUT_CKPT = Path("phase2/student.pt")
OUT_METRICS = Path("phase2/student_metrics.json")

# Distillation augmentation: 4x train (~11,748 aug + ~2,937 real = ~14,685 total).
# 4x with sigma=0.05 of param range densely covers local 23D neighborhoods for smooth
# gradient matching while staying on-manifold where the GBDT/SVR teacher is reliable.
AUG_MULTIPLIER = 4
AUG_NOISE_SCALE = 0.05

BATCH_SIZE = 256
MAX_EPOCHS = 400
LR = 3e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 40
GATE_VAL_MAE = 0.002


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def normalize_geo(values: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    span = np.where(maxs > mins, maxs - mins, 1.0)
    return (2.0 * (values - mins) / span - 1.0).astype(np.float32)


def predict_teacher(models, weights: np.ndarray, feats: pd.DataFrame) -> np.ndarray:
    preds = np.column_stack([m.predict(feats) for _, m in models])
    return (preds @ weights).astype(np.float64)


def train_teacher(df: pd.DataFrame):
    feats_all, cat_cols, inter_cols, three_way_cols = build_features(df)
    feat_columns = list(feats_all.columns)
    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"
    test_mask = df["split"] == "test"
    X_tr = feats_all.loc[train_mask].reset_index(drop=True)
    y_tr = df.loc[train_mask, "average_cd"].to_numpy(dtype=np.float64)
    X_va = feats_all.loc[val_mask].reset_index(drop=True)
    X_te = feats_all.loc[test_mask].reset_index(drop=True)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    base_models = make_models(cat_cols, inter_cols, three_way_cols)
    oof_mat = np.zeros((len(X_tr), len(base_models)), dtype=np.float64)
    for tr_idx, va_idx in kf.split(X_tr):
        fold_models = make_models(cat_cols, inter_cols, three_way_cols)
        for m_idx, (_, model) in enumerate(fold_models):
            model.fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
            oof_mat[va_idx, m_idx] = model.predict(X_tr.iloc[va_idx])
    weights = np.asarray(fit_blend_weights(oof_mat, y_tr), dtype=np.float64)
    final_models = make_models(cat_cols, inter_cols, three_way_cols)
    for _, model in final_models:
        model.fit(X_tr, y_tr)
    teacher_preds = {
        "train": predict_teacher(final_models, weights, X_tr),
        "val": predict_teacher(final_models, weights, X_va),
        "test": predict_teacher(final_models, weights, X_te),
    }
    return final_models, weights, feat_columns, teacher_preds


def build_augmented_df(train_df, mins, maxs, multiplier, noise_scale, rng):
    n_aug = len(train_df) * multiplier
    src_idx = rng.integers(0, len(train_df), size=n_aug)
    aug_df = train_df.iloc[src_idx].copy().reset_index(drop=True)
    geo = aug_df[list(GEO_COLS)].to_numpy(dtype=np.float64)
    ranges = np.maximum(maxs - mins, 1e-8)
    noise = rng.normal(loc=0.0, scale=noise_scale, size=geo.shape) * ranges
    aug_df[list(GEO_COLS)] = np.clip(geo + noise, mins, maxs)
    return aug_df


def build_student_inputs(df, mins, maxs) -> torch.Tensor:
    geo = df[list(RAW_GEOMETRY_COLUMNS)].to_numpy(dtype=np.float64)
    norm23 = torch.from_numpy(normalize_geo(geo, mins, maxs))
    body_oh, wheel_oh = encode_categoricals(df["body_style"].tolist(), df["wheel_type"].tolist(), dtype=torch.float32)
    return torch.cat([norm23, body_oh, wheel_oh], dim=-1)


def main() -> None:
    t0 = time.time()
    seed_everything(SEED)
    if list(RAW_GEOMETRY_COLUMNS) != list(GEO_COLS):
        raise ValueError("RAW_GEOMETRY_COLUMNS in config.py does not match GEO_COLS order.")
    df = pd.read_csv(DATA_CSV)
    df["wheel_type"] = df["design_id"].str.split("_").str[2]
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"Loaded splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)
    teacher_models, blend_weights, feat_columns, teacher_preds = train_teacher(df)
    y_val_true = val_df["average_cd"].to_numpy(dtype=np.float64)
    y_test_true = test_df["average_cd"].to_numpy(dtype=np.float64)
    t_val_r2 = float(r2_score(y_val_true, teacher_preds["val"]))
    t_val_mae = float(mean_absolute_error(y_val_true, teacher_preds["val"]))
    t_test_r2 = float(r2_score(y_test_true, teacher_preds["test"]))
    t_test_mae = float(mean_absolute_error(y_test_true, teacher_preds["test"]))
    print(f"Teacher blend weights: {np.round(blend_weights, 4).tolist()}")
    print(f"Teacher vs True | Val R2: {t_val_r2:.4f}, MAE: {t_val_mae:.5f} | Test R2: {t_test_r2:.4f}, MAE: {t_test_mae:.5f}", flush=True)
    mins, maxs, cd_min, cd_max = load_normalization()
    mins = np.asarray(mins, dtype=np.float64)
    maxs = np.asarray(maxs, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    aug_df = build_augmented_df(train_df, mins, maxs, AUG_MULTIPLIER, AUG_NOISE_SCALE, rng)
    aug_feats, _, _, _ = build_features(aug_df)
    aug_feats = aug_feats.reindex(columns=feat_columns, fill_value=0.0)
    aug_teacher_y = predict_teacher(teacher_models, blend_weights, aug_feats)
    distill_df = pd.concat([train_df, aug_df], ignore_index=True)
    distill_y = np.concatenate([teacher_preds["train"], aug_teacher_y]).astype(np.float32)
    print(f"Distillation set: {len(train_df)} real + {len(aug_df)} augmented = {len(distill_df)} total", flush=True)
    X_distill = build_student_inputs(distill_df, mins, maxs)
    y_distill = torch.from_numpy(distill_y)
    X_val = build_student_inputs(val_df, mins, maxs)
    y_val_teacher = torch.from_numpy(teacher_preds["val"].astype(np.float32))
    X_test = build_student_inputs(test_df, mins, maxs)
    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(X_distill, y_distill), batch_size=BATCH_SIZE, shuffle=True, generator=gen)
    model = StudentSurrogate(in_dim=29, hidden_dim=128, tail_dim=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)
    criterion = nn.SmoothL1Loss(beta=0.001)
    best_val_mae = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_mae = float(torch.mean(torch.abs(model(X_val) - y_val_teacher)).item())
        if val_mae < best_val_mae - 1e-6:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val S-vs-T MAE {best_val_mae:.5f})")
            break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.freeze()
    with torch.no_grad():
        s_val_pred = model(X_val).numpy().astype(np.float64)
        s_test_pred = model(X_test).numpy().astype(np.float64)
    st_val_mae = float(mean_absolute_error(teacher_preds["val"], s_val_pred))
    st_test_mae = float(mean_absolute_error(teacher_preds["test"], s_test_pred))
    s_val_r2 = float(r2_score(y_val_true, s_val_pred))
    s_val_mae = float(mean_absolute_error(y_val_true, s_val_pred))
    s_test_r2 = float(r2_score(y_test_true, s_test_pred))
    s_test_mae = float(mean_absolute_error(y_test_true, s_test_pred))
    passed = st_val_mae < GATE_VAL_MAE
    print(f"Student vs Teacher | Val MAE: {st_val_mae:.5f} | Test MAE: {st_test_mae:.5f}")
    print(f"Student vs True    | Val R2: {s_val_r2:.4f}, MAE: {s_val_mae:.5f} | Test R2: {s_test_r2:.4f}, MAE: {s_test_mae:.5f}")
    print(f"GATE (Val Student-vs-Teacher MAE < {GATE_VAL_MAE}): {'PASS' if passed else 'FAIL'} ({st_val_mae:.5f})")
    metrics = {
        "seed": SEED, "best_epoch": best_epoch, "aug_samples": len(aug_df),
        "total_distill_samples": len(distill_df),
        "teacher_blend_weights": blend_weights.tolist(),
        "teacher_vs_true": {"val_r2": t_val_r2, "val_mae": t_val_mae, "test_r2": t_test_r2, "test_mae": t_test_mae},
        "student_vs_teacher": {"val_mae": st_val_mae, "test_mae": st_test_mae},
        "student_vs_true": {"val_r2": s_val_r2, "val_mae": s_val_mae, "test_r2": s_test_r2, "test_mae": s_test_mae},
        "gate_threshold": GATE_VAL_MAE, "gate_passed": passed,
        "runtime_sec": round(time.time() - t0, 2),
    }
    save_student(OUT_CKPT, model, mins, maxs, cd_min, cd_max, metrics)
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_CKPT} and {OUT_METRICS} in {metrics['runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
