# OpenFOAM Proof Status

Date: 2026-12-30 IST
Status: pipeline smoke only. Not known-car validation. Not CFD proof.

## Locked order
1. Validate known DrivAerML car first.
2. Then Shadovane candidate.
3. Compare target Cd, predicted Cd, CFD Cd.
4. One run is a first check, not full proof.

This run did not complete step 1. It only proved the local mesh/solver pipeline can run on the parametric sample STL.

## VM and install routes checked
- VM: Ubuntu 24.04 noble, 4 cores, 7.8 GiB RAM.
- Before install: about 1.6 GiB available. After install/run: about 641 MiB available, swap partly used.
- Disk: about 138 GB available.
- No docker/podman/conda/mamba found.
- Official OpenFOAM 11 apt route exists for noble:
  - Package `openfoam11`, version 20240612.
  - Download size 100,611,038 bytes.
  - Installed size 458,550 KiB for package alone.
  - Full dependency download about 263 MB, 918 MB additional disk.
  - Source: https://openfoam.org/download/11-ubuntu/
  - Install was started, then stopped during download because network was slow and a smaller free route existed.
- Installed route used: Ubuntu universe `openfoam` 1912.200626-2build3.
  - Free apt package.
  - Archives about 120 MB, additional disk about 547 MB.
  - Binaries in `/usr/bin`: `blockMesh`, `snappyHexMesh`, `checkMesh`, `simpleFoam`.
  - Environment: `. /usr/share/openfoam/etc/bashrc`
  - Note: packaged bashrc prints missing `foamEtcFile`/`foamCleanPath` warnings, but solver binaries run.

Install commands used, condensed:
```bash
wget -qO /etc/apt/trusted.gpg.d/openfoam.asc https://dl.openfoam.org/gpg.key
echo 'deb http://dl.openfoam.org/ubuntu noble main' > /etc/apt/sources.list.d/openfoam.list
apt-get update
apt-cache policy openfoam11 openfoam
# Smaller route chosen:
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openfoam
. /usr/share/openfoam/etc/bashrc
simpleFoam -help
```

## Case preparation and dry runs
Commands:
```bash
cd ~/workspace/shadovane/gemini-safe-territory
python3 openfoam/scripts/prepare_case.py \
  --stl reports/sample_fastback_wwc.stl \
  --out openfoam/cases/smoke_candidate \
  --label smoke_candidate_pipeline_only \
  --target-cd 0.22 \
  --predicted-cd 0.220027

python3 openfoam/scripts/run_sweep.py \
  --stl reports/sample_fastback_wwc.stl \
  --out openfoam/cases/sweep_dryrun \
  --label safe_candidate \
  --target-cd 0.22 \
  --predicted-cd 0.220027

python3 openfoam/scripts/compare_cfd.py --path openfoam/cases/smoke_candidate
python3 openfoam/scripts/compare_cfd.py --path openfoam/cases/sweep_dryrun
```

Dry-run result:
- Smoke case prepared.
- Sweep prepared 9 cases: yaw 0/5/10 deg x ride -20/0/+20 mm.
- `compare_cfd.py` correctly returned `PENDING_CFD`, `cfd_cd=null`, `cfd_verified=false` before solver output.
- No placeholders remained in smoke case dictionaries.

Sample STL geometry from manifest:
- Length 4.6473 m
- Width 1.8036 m
- Height 1.3059 m
- Ground clearance 0.1267 m
- Aref estimate 1.9785 m2
- Target Cd 0.220
- Predicted Cd 0.220027

## Template bug fixed
First `blockMesh` failed:
- Opposite side faces shared one `symmetryPlane` patch.
- Error: `Symmetry plane 'sides' is not planar.`

Fix applied to templates and generated cases:
- `sides` patch type changed from `symmetryPlane` to `symmetry`.
- Matching boundary fields in `0/U`, `0/k`, `0/nut`, `0/omega`, `0/p` changed to `symmetry`.

## Coarse smoke mesh and solver run
Smoke case was coarsened for RAM:
- `blockMeshDict`: `(40 12 8)` instead of `(80 24 16)`.
- `snappyHexMeshDict`: surface level `(1 2)`, wake level 1, near-car level 2.
- `maxLocalCells 150000`, `maxGlobalCells 200000`.
- `addLayers false`.
- `controlDict`: `endTime 30`, `writeInterval 30`.

Run:
```bash
bash -lc '. /usr/share/openfoam/etc/bashrc 2>/dev/null; cd openfoam/cases/smoke_candidate && ./Allrun.sh'
```

Result:
- Exit 0.
- Runtime about 2.8 s total.
- Mesh cells: 7,496.
- Mesh faces: 24,490.
- Mesh points: 9,612.
- `checkMesh`: `Mesh OK.`
- Max skewness 1.774273 OK.
- `simpleFoam`: completed 30 iterations, `End`.
- Final iteration initial residuals:
  - Ux 0.008233521
  - Uy 0.01944147
  - Uz 0.01206885
  - p 0.07391141, then 0.004760739
  - omega 0.001163359
  - k 0.005507438
- Not converged. Residuals are still far above 1e-4 target.

## Force coefficient blocker
`forceCoeffs` function object failed in packaged OpenFOAM v1912 environment:
- Error: `FOAM FATAL IO ERROR: error in IOstream "sha1" ...`
- Same failure with original template form, minimal form, packaged `includeEtc forceCoeffsIncompressible.cfg` form, `/tmp` case copy, and `wallShearStress` post-processing.
- Solver without function objects runs cleanly.
- Therefore no `postProcessing/forceCoeffs1/0/coefficient.dat` was produced.
- `compare_cfd.py` still correctly reports `PENDING_CFD` for the smoke case.

Manual coarse force estimate was added:
```bash
python3 openfoam/scripts/manual_force.py \
  --case openfoam/cases/smoke_candidate \
  --time 30
```

Manual estimate:
- Patch faces: 362
- Patch area: 21.3059 m2
- Cd pressure only: 0.28877
- Cd viscous estimate: 0.00889
- Cd total manual estimate: 0.29766
- Cl manual estimate: -0.42171

Honest read:
- Cd 0.298 is only a coarse 30-iteration smoke number.
- Mesh is very coarse, no boundary layers, no wheels, parametric shell, manual integration.
- Cl is not credible.
- Do not quote Cd 0.298 as Shadovane CFD Cd.
- Target 0.220 and predicted 0.220027 remain unverified by CFD.

## Known DrivAerML car validation route
Smallest useful known-car download identified:
- Dataset: https://huggingface.co/datasets/neashton/drivaerml
- Per run geometry STL about 135 MB: `run_1/drivaer_1.stl`
- Force/moment CSV is small: `run_1/force_mom_1.csv`
- Geometry parameters CSV is small: `run_1/geo_parameters_1.csv`
- Do not download boundary VTP about 500 MB or volume VTU about 50 GB for first validation.
- Full dataset is about 31 TB. Do not clone it.

Suggested smallest download, not executed:
```bash
python3 -m pip install -U huggingface_hub
hf download neashton/drivaerml \
  --repo-type dataset \
  --include "run_1/drivaer_1.stl" \
  --include "run_1/force_mom_1.csv" \
  --include "run_1/geo_parameters_1.csv" \
  --local-dir ./drivaerml
```

Validation caution:
- DrivAerML STL is high resolution, about 135 MB.
- VM RAM is tight. Decimation and coarse snappy settings are required before meshing.
- Reference area, reference length, speed, ground/wheel treatment, and force convention must match dataset force CSV before comparing Cd.
- A coarse OpenFOAM run on decimated geometry is a pipeline check, not reproduction of the dataset high-fidelity CFD.

## Precise next route
Option A, this VM:
1. Download one DrivAerML STL plus force CSV only, about 135 MB.
2. Decimate STL to a coarse watertight shell.
3. Prepare known-car case with dataset Aref/lRef/speed.
4. Mesh at 50k to 200k cells first, check RAM.
5. Fix or replace forceCoeffs route: try OpenFOAM 11 install, or keep manual integration with finer mesh and more iterations.
6. Run 300 to 600 iterations only after mesh and force output are stable.
7. Compare dataset Cd vs coarse CFD Cd. Expect large error at coarse resolution.
8. Only then run Shadovane candidate at same mesh settings.

Option B, Kartikey laptop:
```powershell
wsl --install -d Ubuntu-24.04
```
Then in Ubuntu:
```bash
sudo sh -c "wget -O - https://dl.openfoam.org/gpg.key > /etc/apt/trusted.gpg.d/openfoam.asc"
sudo add-apt-repository http://dl.openfoam.org/ubuntu
sudo apt update
sudo apt -y install openfoam11
. /opt/openfoam11/etc/bashrc
simpleFoam -help
```

Option C, free cloud:
- Use a free CPU VM or Colab-style environment only if terms allow OpenFOAM install and file transfer.
- Upload decimated known-car STL and candidate STL, not full DrivAerML volume data.
- Run same case scripts, download logs and coefficient files.

## Files produced
- `openfoam/cases/smoke_candidate/`
- `openfoam/cases/smoke_candidate/log.blockMesh`
- `openfoam/cases/smoke_candidate/log.snappyHexMesh`
- `openfoam/cases/smoke_candidate/log.checkMesh`
- `openfoam/cases/smoke_candidate/log.simpleFoam`
- `openfoam/cases/smoke_candidate/manual_force.json`
- `openfoam/cases/sweep_dryrun/`
- `openfoam/scripts/manual_force.py`
- `OPENFOAM_PROOF_STATUS.md`

## Final verdict
OpenFOAM pipeline smoke passed: install, case generation, coarse mesh, checkMesh, 30 solver iterations.
CFD proof did not pass: no known-car validation, no converged candidate run, no forceCoeffs output, no verified Cd.

## Update 2026-12-30: OpenFOAM 11, known car, candidate, half-car

Status: relative ranking / pipeline proof only. Not mesh-converged absolute Cd.
Not production CFD validation. No fake convergence claimed.

### Force output fixed
- Official OpenFOAM 11 installed free from dl.openfoam.org apt repo
  (`openfoam11 20240612`). Native `forceCoeffs` works, no shim needed.
- VM restart later lost apt install; recovered by extracting cached
  `openfoam11_20240612_amd64.deb` + dependency libs to `openfoam/of11-root/`
  and `openfoam/deps-root/`, `/opt/openfoam11` symlink, env `openfoam/of11-env.sh`.
- v1912 shim cross-check at smoke time 30: Cd 0.29603. OF11 same fields: Cd 0.29601.
  Manual estimate was 0.29766. Force integration is consistent.
- `compare_cfd.py` fixed for OF11 `forceCoeffs.dat` header/columns.

### Known DrivAerML run_1
Downloaded only: `drivaer_1.stl` 142,385,186 bytes ASCII, 753,234 triangles,
49 solids; `force_mom_1.csv`; `geo_parameters_1.csv`; plus small
`geo_ref_1.csv` (lRef 2.972, aRef 2.223, CofR 1.493 0 -0.3176) and
`force_mom_constref_1.csv`. Dataset Cd 0.3035117, Cl 0.067728, Cs 0.047668.
Decimated with quadric simplification (`openfoam/scripts/decimate_drivaerml.py`,
trimesh + fast-simplification): excluded CTRL_SURFACE_* and TirePlinth*,
751,663 -> 79,999 faces, shifted nose x=0, tyre contact z=0.
Bounds 4.704 x 2.021 x 1.512 m. Not watertight as multi-body assembly.

Settings all runs: steady RANS kOmegaSST, U 38.89 m/s, moving ground,
static no-slip car/wheels, no boundary layers, rhoInf 1.225.

| Case | Cells | Mesh check | Iter | Residuals final initial | Cd tail mean | Cl | Known Cd error |
|---|---:|---|---:|---|---:|---:|---:|
| known full coarse | 49,533 | Mesh OK | 500 | p 1.6e-4, U ~1e-5 | 0.32571 | 0.259 | +0.0222 (+7.3%) |
| known full medium | 107,175 | 1 skew face fail | 262 stopped by VM restart | p 2.5e-3 | 0.34525 last, not converged | 0.115 | not quotable |
| known half symmetry | 192,876 | 1 skew face fail | 400 | p 4.7e-3, U 2e-4..1.7e-3 | 0.33070 tail20%, last 0.32998 | 0.146 | +0.0272 (+9.0%) |

Half-car: y>=0 clip (`clip_half_stl.py`, 39,275 tris), symmetry plane,
Aref half 1.1115, snappy maxGlobalCells 300k, serial meshing/solver.
Peak RSS: snappy 285 MB, solver 357 MB. Well under 1.35 GB target.
Solver wall 1167 s under CPU contention. Residuals did not reach 1e-4;
Cd still drifting (last-50 mean 0.33084, sd 0.00112). Not converged.

### Shadovane candidate, same settings
Target Cd 0.220, predicted 0.220027, parametric shell, no wheels,
Aref estimate 1.9785 full / 0.98926 half.

| Case | Cells | Mesh check | Iter | Convergence | Cd tail mean | Cl | Error vs predicted |
|---|---:|---|---:|---|---:|---:|---:|
| candidate full coarse | 50,480 | Mesh OK | 185 | SIMPLE converged, p 1.0e-4 | 0.21059 | -0.246 | -0.00943 |
| candidate half symmetry | 168,774 | Mesh OK | 345 | SIMPLE converged, p 1.0e-4 | 0.17415 | -0.314 | -0.04588 |

Half peak RSS: snappy 273 MB, solver 315 MB. Solver wall 570 s.

### Honest verdict
- Pipeline proof passes: known geometry -> decimate -> mesh -> RANS ->
  native forceCoeffs -> compare, and candidate same route.
- Relative ranking: candidate Cd below known-car Cd in both setups
  (0.211 vs 0.326 coarse; 0.174 vs 0.331 half). Direction consistent.
- Absolute Cd fails validation: known car +7 to +9% Cd error, Cl error huge
  (0.146-0.259 vs 0.068). Candidate Cd moves 0.211 -> 0.174 with mesh,
  so candidate absolute Cd is mesh-sensitive and not verified.
- Causes: coarse mesh, no boundary layers, static wheels, decimated
  underbody/mirrors, steady RANS vs dataset scale-resolving 140M-cell CFD,
  parametric candidate shell without wheels, estimated candidate Aref.
- `cfd_verified` in compare output means solver completed only.
  Do not quote 0.174 or 0.211 as verified Shadovane Cd.
- Next proof step: boundary layers + finer mesh convergence (3 meshes),
  rotating wheels / rolling road matching dataset, then 10 candidates.
