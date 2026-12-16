# Shadovane

Inverse generative car designer.

Most car design tools go forward: give geometry, predict drag.
Shadovane goes backward: give a target drag coefficient, generate
car geometries that hit it.

You fix the platform hardpoints (length, width, roof height, cabin
envelope, overhangs), pick a body style and wheel type, and set a
target Cd. Shadovane generates the 15 aero-body parameters that hit
that Cd, in milliseconds, on a laptop CPU. It is built on
[AeroSurrogate](https://github.com/KARTIKEYSINGH009/aerosurrogate):
the surrogate predicts Cd from geometry, Shadovane inverts it.

## How it works

- A conditional VAE learns the space of car geometry parameters from
  DrivAerNet++ designs: 23 parameters, 8 fixed hardpoints + 15 free
  aero parameters. Conditioning is target Cd + hardpoints + body
  style + wheel type.
- The judge inside the training loss is a differentiable student
  distilled from the pooled AeroSurrogate ensemble (Spline/Poly Ridge
  + pruned SVR + pooled GBDT, test R2 0.9168, MAE 0.00522). The GBDT
  part of the ensemble has no gradients, so the student carries the
  training signal and the real ensemble re-scores generated designs.
- Output is a set of diverse candidate geometries near the target Cd,
  ready for CFD verification. No design here is CFD verified yet.

## Measured results (Phase 2, 2026-12-16)

Full detail in [phase2/RESULTS.md](phase2/RESULTS.md).

- Student judge vs ensemble: val MAE 0.00115 (gate under 0.002, PASS).
  Student vs true Cd: test R2 0.9144, MAE 0.00528.
- Posterior collapse from Phase 1 is fixed: val KL 1.419, Phase 1 was
  near 0.0000 with near-identical samples. Generated shapes are now
  diverse (per-param std 0.225) with Cd tight around the target.
- Generation re-scored by the real ensemble, fastback WWC, mean
  hardpoints, 2000 samples per target:

| Target Cd | Median abs error | Best abs error |
|---|---|---|
| 0.25 | 0.00114 | 0.00011 |
| 0.22 | 0.00108 | 0.00004 |
| 0.21 | 0.00028 | 0.00003 |
| 0.20 | 0.00549 | 0.00474 |

Honest limits: at mean hardpoints the setup cannot reach Cd 0.20, it
lands near 0.2055. Generated Cd runs about 0.001 low at targets 0.22
and 0.25, calibration is a known next fix. Phase 1 at target 0.22
missed by 0.0130. Real trust still needs the OpenFOAM CFD check.

## Layout

```
shadovane/
├── config.py                  # 8 hardpoints + 15 aero = 23 params
├── train_cvae.py              # Phase 1 training
├── generate.py                # Phase 1 generation CLI
├── models/                    # Phase 1 cVAE and frozen surrogate
└── phase2/
    ├── student.py             # distilled differentiable judge
    ├── distill_student.py     # ensemble -> student, with PASS gate
    ├── cvae_v2.py             # cVAE with collapse fixes
    ├── train_cvae_v2.py       # training, KL and diversity report
    ├── generate_v2.py         # generation CLI
    └── RESULTS.md             # measured Phase 2 numbers
```

Trained weights (.pt) are not in the repo. The scripts below rebuild
them. Phase 2 also needs the AeroSurrogate repo beside this one for
the data CSV and the ensemble training code.

## Run

```bash
python -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m phase2.distill_student
python -m phase2.train_cvae_v2
python -m phase2.generate_v2 --target-cd 0.22 --body fastback --wheel WWC --n 2000
```

## Status

Phase 2 core built and measured, 16 Dec 2026. Next: ensemble
re-ranking inside generation, bias calibration, 3D mesh morphing,
then OpenFOAM CFD proof on generated designs.

## Related

- AeroSurrogate: physics-informed ML surrogate for car drag
  https://aerosurrogate.vercel.app
