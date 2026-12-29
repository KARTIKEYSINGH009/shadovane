"""Coarse manual force integration when forceCoeffs function object is unavailable.

Pressure force uses owner-cell kinematic pressure on carBody faces.
Viscous force estimates wall shear from owner-cell tangential velocity,
face nut, molecular nu, and owner-centroid to face-centroid distance.
This is a pipeline smoke estimate, not a validated Cd.
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np

def numbers_after_count(text: str):
    m = re.search(r"\n\s*(\d+)\s*\n\s*\(", text)
    if not m:
        raise ValueError("count/list not found")
    return int(m.group(1)), text[m.end():]

def parse_points(path: Path):
    n, rest = numbers_after_count(path.read_text())
    vals = np.array(re.findall(r"\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\)", rest), float)
    return vals[:n]

def parse_faces(path: Path):
    n, rest = numbers_after_count(path.read_text())
    faces = []
    for line in rest.splitlines():
        m = re.match(r"\s*(\d+)\(([^)]*)\)", line)
        if m:
            faces.append([int(x) for x in m.group(2).split()])
        if len(faces) == n:
            break
    return faces

def parse_owner(path: Path):
    n, rest = numbers_after_count(path.read_text())
    vals = [int(x) for x in re.findall(r"-?\d+", rest)]
    return np.array(vals[:n])

def parse_boundary(path: Path, patch: str):
    s = path.read_text()
    m = re.search(rf"\b{patch}\s*\{{.*?nFaces\s+(\d+);.*?startFace\s+(\d+);", s, re.S)
    if not m:
        raise ValueError(f"patch {patch} not found")
    return int(m.group(2)), int(m.group(1))

def internal_scalar(path: Path):
    s = path.read_text().split("boundaryField")[0]
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", s, re.S)
    if m:
        return np.array([float(x) for x in m.group(2).split()])
    m = re.search(r"internalField\s+uniform\s+([-+0-9.eE]+)\s*;", s)
    return np.array([float(m.group(1))])

def internal_vector(path: Path):
    s = path.read_text().split("boundaryField")[0]
    m = re.search(r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;", s, re.S)
    if m:
        return np.array(re.findall(r"\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\)", m.group(2)), float)
    m = re.search(r"internalField\s+uniform\s+\(([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\)\s*;", s)
    return np.array([[float(m.group(i)) for i in (1,2,3)]])

def boundary_scalar(path: Path, patch: str):
    s = path.read_text()
    m = re.search(rf"\b{patch}\s*\{{.*?value\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", s, re.S)
    if not m:
        return None
    return np.array([float(x) for x in m.group(2).split()])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--time", default="30")
    ap.add_argument("--patch", default="carBody")
    ap.add_argument("--u-inf", type=float, default=38.89)
    ap.add_argument("--aref", type=float, default=1.9785196173584552)
    ap.add_argument("--rho", type=float, default=1.225)
    ap.add_argument("--nu", type=float, default=1.5e-5)
    args = ap.parse_args()
    case = Path(args.case)
    pts = parse_points(case/"constant/polyMesh/points")
    faces = parse_faces(case/"constant/polyMesh/faces")
    owner = parse_owner(case/"constant/polyMesh/owner")
    start, nfaces = parse_boundary(case/"constant/polyMesh/boundary", args.patch)
    p = internal_scalar(case/args.time/"p")
    U = internal_vector(case/args.time/"U")
    nut_b = boundary_scalar(case/args.time/"nut", args.patch)
    nut_i = internal_scalar(case/args.time/"nut")

    # Approximate owner centroids from all face vertices touching each cell.
    ncells = int(owner.max()) + 1
    cent_sum = np.zeros((ncells,3)); cent_n = np.zeros(ncells)
    for fi, face in enumerate(faces):
        c = pts[face].mean(axis=0)
        o = owner[fi]
        cent_sum[o] += c; cent_n[o] += 1
    cent = cent_sum / np.maximum(cent_n,1)[:,None]

    Fp = np.zeros(3); Fv = np.zeros(3); area_total = 0.0
    for j in range(nfaces):
        fi = start + j
        face = faces[fi]
        v = pts[face]
        # Polygon area vector by fan triangulation, oriented by face order.
        avec = np.zeros(3)
        for t in range(1, len(v)-1):
            avec += 0.5*np.cross(v[t]-v[0], v[t+1]-v[0])
        area = np.linalg.norm(avec)
        if area == 0:
            continue
        n = avec/area
        o = owner[fi]
        # Boundary face normal should point out of owner cell. Flip if needed.
        fc = v.mean(axis=0)
        if np.dot(n, fc-cent[o]) < 0:
            n = -n; avec = -avec
        area_total += area
        # Boundary normal points out of fluid into solid: F/rho = +p * A_vec
        Fp += p[o] * avec
        nut = nut_b[j] if nut_b is not None and j < len(nut_b) else nut_i[min(o,len(nut_i)-1)]
        dist = max(abs(np.dot(fc-cent[o], n)), 0.02)
        u_tan = U[o] - np.dot(U[o], n)*n
        # Fv/rho approx (nu+nut) * dU_tan/dn * A, wall velocity zero.
        Fv += (args.nu + nut) * (u_tan/dist) * area
    q = 0.5*args.rho*args.u_inf**2*args.aref
    out = {
        "case": str(case), "time": args.time, "patch": args.patch,
        "patch_faces": nfaces, "patch_area_m2": area_total,
        "pressure_force_over_rho": Fp.tolist(),
        "viscous_force_over_rho_estimate": Fv.tolist(),
        "total_force_N_estimate": (args.rho*(Fp+Fv)).tolist(),
        "cd_pressure_only": float(args.rho*Fp[0]/q),
        "cd_viscous_estimate": float(args.rho*Fv[0]/q),
        "cd_total_manual_estimate": float(args.rho*(Fp[0]+Fv[0])/q),
        "cl_total_manual_estimate": float(args.rho*(Fp[2]+Fv[2])/q),
        "u_inf_mps": args.u_inf, "aref_m2": args.aref,
        "honesty": "Coarse 30-iteration smoke estimate. Not converged, no boundary layers, manual integration. Not validation or proof."
    }
    print(json.dumps(out, indent=2))
    (case/"manual_force.json").write_text(json.dumps(out, indent=2)+"\n")

if __name__ == "__main__":
    main()
