"""Clip binary STL to y>=0 half-car for symmetry-plane OpenFOAM at 0 yaw."""
import argparse, json, struct
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--stl", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
raw = Path(a.stl).read_bytes(); n = struct.unpack("<I", raw[80:84])[0]
tris = np.frombuffer(raw[84:84+n*50], dtype=np.uint8).reshape(n, 50)
# parse vertices float32 at bytes 12..48
verts = np.empty((n, 3, 3), dtype=np.float64)
for i in range(3):
    verts[:, i, :] = np.frombuffer(tris[:, 12+i*12:24+i*12].tobytes(), dtype="<f4").reshape(n, 3)
out = []
for tri in verts:
    poly = [tri[0], tri[1], tri[2]]
    clipped = []
    for i in range(len(poly)):
        cur, nxt = poly[i], poly[(i+1) % len(poly)]
        # Sutherland-Hodgman edge cur->nxt handled in loop below instead
        clipped.append(cur)
    # proper clip
    inp = poly; res = []
    for i in range(len(inp)):
        cur = inp[i]; prev = inp[i-1]
        cur_in = cur[1] >= -1e-9; prev_in = prev[1] >= -1e-9
        if cur_in != prev_in:
            t = prev[1] / (prev[1] - cur[1])
            res.append(prev + t * (cur - prev))
        if cur_in:
            res.append(cur)
    for i in range(1, len(res)-1):
        out.append([res[0], res[i], res[i+1]])
out = np.array(out, dtype=np.float64)
# drop degenerate
area2 = np.linalg.norm(np.cross(out[:,1]-out[:,0], out[:,2]-out[:,0]), axis=1)
out = out[area2 > 1e-12]
with open(a.out, "wb") as f:
    f.write(b"half-car y>=0 symmetry clip".ljust(80, b" "))
    f.write(struct.pack("<I", len(out)))
    for tri in out:
        nrm = np.cross(tri[1]-tri[0], tri[2]-tri[0]); ln = np.linalg.norm(nrm)
        nrm = nrm/ln if ln else nrm
        f.write(struct.pack("<12fH", *nrm, *tri[0], *tri[1], *tri[2], 0))
info = {"source": a.stl, "out": a.out, "source_triangles": int(n), "half_triangles": int(len(out)),
        "bounds_min": out.reshape(-1,3).min(axis=0).tolist(), "bounds_max": out.reshape(-1,3).max(axis=0).tolist()}
print(json.dumps(info, indent=2)); Path(a.out + ".json").write_text(json.dumps(info, indent=2) + "\n")
