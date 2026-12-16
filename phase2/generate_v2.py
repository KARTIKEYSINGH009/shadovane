from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import AERO_COLUMNS, AERO_IDX, HARDPOINT_IDX
from phase2.cvae_v2 import assemble_full_23, load_cvae, normalize_cd
from phase2.student import BODY_STYLES, WHEEL_TYPES, encode_categoricals, load_student

CVAE_CKPT = Path("phase2/cvae_v2.pt")
STUDENT_CKPT = Path("phase2/student.pt")


def denormalize_aero(aero_norm, mins, maxs):
    a_mins = mins[list(AERO_IDX)]; a_maxs = maxs[list(AERO_IDX)]
    return 0.5 * (aero_norm + 1.0) * (a_maxs - a_mins) + a_mins


def main():
    parser = argparse.ArgumentParser(description="Generate aerodynamic body parameters with cVAE v2.")
    parser.add_argument("--target-cd", type=float, default=0.22)
    parser.add_argument("--body", type=str, default="fastback", choices=BODY_STYLES)
    parser.add_argument("--wheel", type=str, default="WWC", choices=WHEEL_TYPES)
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    cvae, cvae_ckpt = load_cvae(CVAE_CKPT, map_location="cpu")
    student, _ = load_student(STUDENT_CKPT, map_location="cpu", freeze=True)
    norm = cvae_ckpt["normalization"]
    mins = np.asarray(norm["mins"], dtype=np.float64); maxs = np.asarray(norm["maxs"], dtype=np.float64)
    cd_min = float(norm["cd_min"]); cd_max = float(norm["cd_max"])
    hp_mean_t = torch.tensor(cvae_ckpt["train_hp_mean_norm"], dtype=torch.float32).unsqueeze(0)
    body_oh, wheel_oh = encode_categoricals(args.body, args.wheel, dtype=torch.float32)
    cd_norm_t = torch.tensor([[normalize_cd(args.target_cd, cd_min, cd_max)]], dtype=torch.float32)
    cond = torch.cat([cd_norm_t, hp_mean_t, body_oh.unsqueeze(0), wheel_oh.unsqueeze(0)], dim=-1)
    samples_aero = cvae.sample(cond, n_samples=args.n, generator=torch.Generator().manual_seed(args.seed))
    full_23 = assemble_full_23(hp_mean_t.expand(args.n, -1), samples_aero, HARDPOINT_IDX, AERO_IDX)
    with torch.no_grad():
        student_cds = student.predict_cd(full_23, body_oh.unsqueeze(0).expand(args.n, -1), wheel_oh.unsqueeze(0).expand(args.n, -1)).numpy()
    # HOOK: real ensemble re-ranking plugs in here later (top-K by student, re-score with teacher).
    errors = np.abs(student_cds - args.target_cd)
    best_idx = int(np.argmin(errors))
    best_aero_norm = samples_aero[best_idx].numpy()
    best_aero_phys = denormalize_aero(best_aero_norm, mins, maxs)
    in_bounds = bool(np.all((best_aero_norm >= -1.0) & (best_aero_norm <= 1.0)))
    all_in_bounds = bool(torch.all((samples_aero >= -1.0) & (samples_aero <= 1.0)).item())
    print(f"Target Cd: {args.target_cd:.4f} | Subgroup: {args.body}_{args.wheel} | Samples: {args.n}")
    print(f"Best Student Cd: {student_cds[best_idx]:.5f} | Abs Error: {errors[best_idx]:.5f}")
    print(f"Sample Cd mean: {float(np.mean(student_cds)):.5f} | median abs error: {float(np.median(errors)):.5f}")
    print(f"Diversity | Cd std: {float(np.std(student_cds)):.5f} | Mean per-param std: {float(samples_aero.std(dim=0).mean().item()):.4f}")
    print(f"In-bounds [-1, 1] | Best: {in_bounds} | All {args.n} samples: {all_in_bounds}")
    print("\nBest candidate 15 aero parameters:")
    for name, v_norm, v_phys in zip(AERO_COLUMNS, best_aero_norm, best_aero_phys):
        print(f"  {name:32s} norm={v_norm:+.4f}  phys={v_phys:.4f}")


if __name__ == "__main__":
    main()
