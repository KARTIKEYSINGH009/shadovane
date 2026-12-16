# Shadovane Phase 2 results (measured 2026-12-16)

## What changed
Phase 1's judge was the old R2 0.64 MLP and the cVAE had posterior collapse
(KL near 0, 500 samples near-identical). Phase 2 distills the pooled
AeroSurrogate ensemble (Spline/Poly Ridge + pruned SVR + pooled GBDT) into a
differentiable MLP student, because the GBDT part has no gradients. The frozen
student is the judge inside the cVAE v2 loss. The real ensemble remains the
final check at generation time. Conditioning is now target Cd + 8 hardpoints +
body style + wheel type. Collapse fixes: hidden 96, latent 6, dropout 0.15,
beta warmup 0 to 0.05 over 40 epochs, free bits 0.25, lambda_aero 500.

## Student judge (distill_student.py)
- Teacher reproduced: val R2 0.9028, test R2 0.9160, test MAE 0.00525
  (live ensemble: val 0.9042, test 0.9168, MAE 0.00522; small gap is the
  HistGradientBoosting fallback, lightgbm is not installed here).
- Student vs teacher MAE: val 0.00115, test 0.00112. Gate under 0.002: PASS.
- Student vs true Cd: val R2 0.9044, test R2 0.9144, test MAE 0.00528.

## cVAE v2 (train_cvae_v2.py)
- Collapse check PASS: final val KL 1.419 (Phase 1: near 0.0000).
- Train recon 0.197 vs val recon 0.225. No Phase 1 style overfit gap
  (was 0.013 vs 0.138), but recon is worse in absolute terms. The generator
  trades exact reconstruction for a live latent space and Cd accuracy.
- Probe, 500 samples at Cd 0.22 fastback WWC, train-mean hardpoints:
  Cd mean 0.21952, Cd std 0.00065, mean per-param std 0.225.
  Shape diversity is real; Cd stays tight around the target, which is what
  conditioning on Cd should do.

## Generation check, scored by the real ensemble (not the student)
2000 samples per target, fastback WWC, train-mean hardpoints. Top 50 by
student re-scored with the live pooled ensemble (pooledEnsemble.ts):
- Target 0.25: teacher mean 0.24924, median abs error 0.00114, best 0.00011
- Target 0.22: teacher mean 0.21896, median abs error 0.00108, best 0.00004
- Target 0.21: teacher mean 0.21007, median abs error 0.00028, best 0.00003
- Target 0.20: teacher mean 0.20550, median abs error 0.00549, best 0.00474
  Honest floor: at mean hardpoints this setup cannot reach 0.20.
- Small systematic bias: generated Cd lands about 0.001 low at 0.22/0.25.
  Calibration offset is a known next fix, not hidden.
- All generated aero params inside dataset bounds.

Phase 1 comparison at target 0.22: error 0.0130, near-identical samples.
Phase 2 at target 0.22: median error 0.00108 under the real ensemble,
diverse shapes. Still not CFD. Real trust needs the OpenFOAM check.

## Run
```
python -m phase2.distill_student
python -m phase2.train_cvae_v2
python -m phase2.generate_v2 --target-cd 0.22 --body fastback --wheel WWC --n 2000
```
