"""Run OpenFOAM case serially, report peak RSS per stage via wait4 rusage."""
import argparse, json, os, resource, subprocess, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--case", required=True); ap.add_argument("--mesh-only", action="store_true")
a = ap.parse_args(); case = Path(a.case).resolve()
env = 'cd "$1" && . "$HOME/workspace/shadovane/gemini-safe-territory/openfoam/of11-env.sh" && '
stages = [("blockMesh", "blockMesh > log.blockMesh 2>&1"),
          ("snappyHexMesh", "snappyHexMesh -overwrite > log.snappyHexMesh 2>&1"),
          ("checkMesh", "checkMesh > log.checkMesh 2>&1")]
if not a.mesh_only:
    stages.append(("foamRun", "foamRun -solver incompressibleFluid > log.simpleFoam 2>&1"))
results = []
for name, cmd in stages:
    t0 = time.time()
    p = subprocess.Popen(["bash", "-lc", env + cmd, "bash", str(case)])
    pid, status, ru = os.wait4(p.pid, 0)
    results.append({"stage": name, "exit": os.waitstatus_to_exitcode(status),
                    "wall_s": round(time.time()-t0, 2), "peak_rss_mb": round(ru.ru_maxrss/1024, 1)})
    print(results[-1], flush=True)
    if results[-1]["exit"] != 0:
        break
(case / "rss.json").write_text(json.dumps(results, indent=2) + "\n")
print(json.dumps(results, indent=2))
