"""Decimate DrivAerML ASCII STL for coarse OpenFOAM meshing on low-RAM VM.
Excludes CTRL_SURFACE_* (control surfaces, not solid) and TirePlinth* (ground patch).
Shifts nose to x=0 and tyre contact to z=0. Honest coarse geometry, not original CAD.
"""
import argparse, json
from pathlib import Path
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--stl", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--faces", type=int, default=80000)
args = ap.parse_args()

scene = trimesh.load(args.stl, force="scene", process=False)
kept, dropped = [], []
for name, geom in scene.geometry.items():
    if name.startswith("CTRL_SURFACE") or name.startswith("TirePlinth"):
        dropped.append((name, int(len(geom.faces))))
    else:
        kept.append(geom)
mesh = trimesh.util.concatenate(kept)
orig_faces = int(len(mesh.faces)); orig_bounds = mesh.bounds.tolist()
mesh.merge_vertices()
simp = mesh.simplify_quadric_decimation(face_count=args.faces)
# shift nose x=0, ground z=0 using original bounds
shift = np.array([-orig_bounds[0][0], 0.0, -orig_bounds[0][2]])
simp.apply_translation(shift)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
simp.export(args.out)
out = {
    "source": args.stl, "out": args.out,
    "dropped_solids": dropped,
    "original_faces_kept": orig_faces,
    "decimated_faces": int(len(simp.faces)),
    "original_bounds": orig_bounds,
    "decimated_bounds_shifted": simp.bounds.tolist(),
    "shift_applied": shift.tolist(),
    "watertight": bool(simp.is_watertight),
    "volume_m3": float(simp.volume) if simp.is_watertight else None,
    "area_m2": float(simp.area),
    "euler_number": int(simp.euler_number),
}
print(json.dumps(out, indent=2))
Path(str(args.out) + ".json").write_text(json.dumps(out, indent=2) + "\n")
