# Shadovane OpenFOAM Proof Package

Runnable steady RANS (`simpleFoam` + `kOmegaSST` + `snappyHexMesh` + `forceCoeffs`) templates and sweep scripts for validating:
1. A known DrivAerML / DrivAerNet++ validation car (`prepare_case.py`).
2. A nominal `Cd 0.220` candidate vs. a MarginForge safe-territory `Cd 0.220` candidate across yaw (`0°, 5°, 10°`) and ride-height (`-20, 0, +20 mm`) sweeps (`run_sweep.py`).
3. Objective comparison of `Target Cd` vs. `Surrogate Predicted Cd` vs. `Real OpenFOAM CFD Cd` (`compare_cfd.py`).

## Commands (requires free OpenFOAM v2212+ / OpenFOAM 11+ installed)
```bash
# 1. Prepare single candidate or known validation car
python openfoam/scripts/prepare_case.py   --stl reports/sample_fastback_wwc.stl   --out /tmp/of_known_car   --label fastback_wwc_rank1   --target-cd 0.220   --predicted-cd 0.2200

# 2. Build 9-case yaw x ride-height sweep (0/5/10 deg x -20/0/+20 mm)
python openfoam/scripts/run_sweep.py   --stl reports/sample_fastback_wwc.stl   --out /tmp/of_sweep_safe   --label safe_rank1   --target-cd 0.220

# 3. Execute in OpenFOAM environment
bash /tmp/of_sweep_safe/run_all_cases.sh

# 4. Parse real coefficient.dat and compare vs surrogate + conformal intervals
python openfoam/scripts/compare_cfd.py --path /tmp/of_sweep_safe
```

> **Honest status:** No OpenFOAM runs have been executed in this build environment. All candidates remain `cfd_verified = false` until real solver outputs are parsed via `compare_cfd.py`.
