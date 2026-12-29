"""Shared workbench controller: manages SafeTerritoryEngine, saved runs, STL exports, and reports."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from shadovane_territory.config import (
    AERO_PARAM_NAMES,
    BODY_STYLES,
    HARDPOINT_NAMES,
    HARDPOINT_SPECS,
    KNOWN_REFERENCE_FLOOR_CD,
    MEASURED_BENCHMARKS,
    PROJECT_LINKS,
    REAL_AERO_PARAM_NAMES,
    WHEEL_TYPES,
)
from shadovane_territory.engine import SafeTerritoryEngine
from shadovane_territory.geometry import export_stl_bytes
from shadovane_territory.reporting import render_markdown_report, serialize_report_json

logger = logging.getLogger(__name__)
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def validate_run_id(run_id: object) -> str:
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("Invalid run_id")
    return run_id


def _validate_param_map(
    value: Optional[Dict[str, Any]],
    *,
    allowed: set[str],
    label: str,
    exact: bool = False,
) -> Optional[Dict[str, float]]:
    if value is None:
        if exact:
            raise ValueError(f"{label} parameters are required")
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"Unknown {label} parameter(s): {', '.join(unknown)}")
    if exact and set(value) != allowed:
        missing = sorted(allowed - set(value))
        raise ValueError(f"Missing {label} parameter(s): {', '.join(missing)}")
    cleaned: Dict[str, float] = {}
    for key, raw in value.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{label} parameter {key!r} must be a number")
        number = float(raw)
        if not math.isfinite(number) or abs(number) > 100_000:
            raise ValueError(f"{label} parameter {key!r} must be finite and within +/-100000")
        cleaned[key] = number
    return cleaned


def validate_run_inputs(
    *,
    target_cd: Any,
    body: Any,
    wheel: Any,
    hardpoints: Any,
    n_samples: Any,
    top_k: Any,
    compute_drag_tax: Any,
    seed: Any,
) -> Dict[str, Any]:
    """Validate run inputs for both FastAPI and the stdlib server."""
    if isinstance(target_cd, bool) or not isinstance(target_cd, (int, float)):
        raise ValueError("target_cd must be a number")
    target = float(target_cd)
    if not math.isfinite(target) or not 0.18 <= target <= 0.35:
        raise ValueError("target_cd must be finite and between 0.18 and 0.35")
    if body not in BODY_STYLES:
        raise ValueError(f"body must be one of {list(BODY_STYLES)}")
    if wheel not in WHEEL_TYPES:
        raise ValueError(f"wheel must be one of {list(WHEEL_TYPES)}")
    for name, value, low, high in (
        ("n_samples", n_samples, 60, 2000),
        ("top_k", top_k, 1, 12),
        ("seed", seed, 0, 100000),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer between {low} and {high}")
    if top_k > n_samples:
        raise ValueError("top_k must not exceed n_samples")
    if not isinstance(compute_drag_tax, bool):
        raise ValueError("compute_drag_tax must be a boolean")
    return {
        "target_cd": target,
        "body": body,
        "wheel": wheel,
        "hardpoints": _validate_param_map(
            hardpoints, allowed=set(HARDPOINT_NAMES), label="hardpoint"
        ),
        "n_samples": n_samples,
        "top_k": top_k,
        "compute_drag_tax": compute_drag_tax,
        "seed": seed,
    }


class WorkbenchService:
    """Thread-safe service backing both FastAPI (api/app.py) and stdlib HTTP (api/standalone_server.py)."""

    def __init__(
        self,
        csv_path: Optional[str] = None,
        runs_dir: Optional[str | Path] = None,
        seed: int = 42,
        n_synthetic: int = 4051,
        student_epochs: int = 80,
        vae_epochs: int = 70,
        max_saved_runs: Optional[int] = None,
    ):
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self.csv_path = csv_path or os.environ.get("SHADOVANE_CSV_PATH")
        env_runs_dir = os.environ.get("SHADOVANE_RUNS_DIR")
        self.runs_dir = (
            Path(runs_dir)
            if runs_dir
            else Path(env_runs_dir).expanduser()
            if env_runs_dir
            else Path(__file__).resolve().parent.parent / "reports" / "saved_runs"
        )
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        if max_saved_runs is None:
            try:
                max_saved_runs = int(os.environ.get("SHADOVANE_MAX_SAVED_RUNS", "200"))
            except ValueError:
                max_saved_runs = 200
        self.max_saved_runs = max(1, min(int(max_saved_runs), 100000))
        self._seed = seed
        self._n_synthetic = n_synthetic
        self._student_epochs = student_epochs
        self._vae_epochs = vae_epochs
        self._engine: Optional[SafeTerritoryEngine] = None
        self._runs: Dict[str, Dict[str, Any]] = {}

    @property
    def engine(self) -> SafeTerritoryEngine:
        with self._lock:
            if self._engine is None:
                logger.info("initializing Shadovane engine csv_configured=%s", bool(self.csv_path))
                self._engine = SafeTerritoryEngine(
                    csv_path=self.csv_path,
                    seed=self._seed,
                    n_synthetic=self._n_synthetic,
                    student_epochs=self._student_epochs,
                    vae_epochs=self._vae_epochs,
                )
                logger.info("Shadovane engine ready runtime_mode=%s", self._engine.dataset.runtime_mode)
            return self._engine

    @property
    def engine_ready(self) -> bool:
        return self._engine is not None

    def health(self) -> Dict[str, Any]:
        """Liveness only: never initializes the model engine."""
        return {
            "status": "ok",
            "version": __version__,
            "engine_ready": self.engine_ready,
            "cfd_verified": False,
        }

    def version_info(self) -> Dict[str, Any]:
        return {
            "name": "shadovane-safe-territory",
            "version": __version__,
            "api_version": "1",
            "cfd_verified": False,
        }

    def readiness(self, *, warm: bool = False) -> Dict[str, Any]:
        if warm:
            _ = self.engine
        return {
            "status": "ready" if self.engine_ready else "not_ready",
            "version": __version__,
            "engine_ready": self.engine_ready,
            "runtime_mode": self._engine.dataset.runtime_mode if self._engine else None,
            "cfd_verified": False,
        }

    def get_metadata(self) -> Dict[str, Any]:
        eng = self.engine
        return {
            "project": "Shadovane Safe Territory",
            "version": __version__,
            "runtime_mode": eng.dataset.runtime_mode,
            "dataset_source_note": eng.dataset.source_note,
            "cfd_verified": False,
            "floor_certification": {
                "known_reference_floor_cd": KNOWN_REFERENCE_FLOOR_CD,
                "certification_status_without_cfd": "not_certified",
                "rule": (
                    "Conservative floor = max(raw trust-region floor, empirical local q05 Cd "
                    "from k=25 nearest same body/wheel train cars by hardpoints); reachability "
                    "uses conservative floor. Raw below empirical support, or below "
                    f"{KNOWN_REFERENCE_FLOOR_CD:.4f} for fastback WWC, sets floor_caution=true "
                    "and VERIFY_CFD, not certified, until real CFD verifies it."
                ),
                "empirical_k": 25,
                "conservative_floor_formula": "max(raw_floor_cd, empirical_local_q05_cd)",
            },
            "links": PROJECT_LINKS,
            "body_styles": list(BODY_STYLES),
            "wheel_types": list(WHEEL_TYPES),
            "teacher_recipe": eng.teacher.recipe,
            "hardpoints": [
                {
                    "name": name,
                    "label": next((s.label for s in HARDPOINT_SPECS if s.name == name), name),
                    "unit": "delta" if eng.dataset.runtime_mode == "REAL_DRIVAERNET_CSV" else next((s.unit for s in HARDPOINT_SPECS if s.name == name), ""),
                    "mean": float(eng.dataset.param_means[i]),
                    "std": float(eng.dataset.param_stds[i]),
                    "min": float(eng.dataset.param_mins[i]) if eng.dataset.param_mins is not None else None,
                    "max": float(eng.dataset.param_maxs[i]) if eng.dataset.param_maxs is not None else None,
                }
                for i, name in enumerate(eng.dataset.hardpoint_names)
            ],
            "aero_params": [
                {
                    "name": name,
                    "label": name,
                    "unit": "delta" if eng.dataset.runtime_mode == "REAL_DRIVAERNET_CSV" else "",
                    "mean": float(eng.dataset.param_means[8 + i]),
                    "std": float(eng.dataset.param_stds[8 + i]),
                    "min": float(eng.dataset.param_mins[8 + i]) if eng.dataset.param_mins is not None else None,
                    "max": float(eng.dataset.param_maxs[8 + i]) if eng.dataset.param_maxs is not None else None,
                }
                for i, name in enumerate(eng.dataset.aero_names)
            ],
            "calibration": eng.calibration.to_dict(),
            "measured_benchmarks": MEASURED_BENCHMARKS,
        }

    def _persist_run(self, run_id: str, report: Dict[str, Any]) -> None:
        """Atomically persist a run and enforce the saved-run retention cap."""
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        destination = self.runs_dir / f"{run_id}.json"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{run_id}.", suffix=".tmp", dir=self.runs_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialize_report_json(report))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, destination)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        files = sorted(
            (path for path in self.runs_dir.glob("*.json") if RUN_ID_PATTERN.fullmatch(path.stem)),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for stale in files[self.max_saved_runs :]:
            try:
                stale.unlink()
                self._runs.pop(stale.stem, None)
            except OSError:
                logger.warning("could not prune saved run %s", stale.stem)

    def execute_run(
        self,
        target_cd: float = 0.22,
        body: str = "fastback",
        wheel: str = "WWC",
        hardpoints: Optional[Dict[str, float]] = None,
        n_samples: int = 400,
        top_k: int = 6,
        compute_drag_tax: bool = True,
        seed: int = 42,
    ) -> Dict[str, Any]:
        clean = validate_run_inputs(
            target_cd=target_cd,
            body=body,
            wheel=wheel,
            hardpoints=hardpoints,
            n_samples=n_samples,
            top_k=top_k,
            compute_drag_tax=compute_drag_tax,
            seed=seed,
        )
        # The engine/model stack is not documented as thread-safe. Serialize
        # compute runs; health/metadata reads remain available where possible.
        with self._run_lock:
            report = self.engine.run_safe_territory(
                target_cd=clean["target_cd"],
                body=clean["body"],
                wheel=clean["wheel"],
                hardpoints_physical=clean["hardpoints"],
                n_samples=clean["n_samples"],
                top_k=clean["top_k"],
                compute_drag_tax=clean["compute_drag_tax"],
                include_geometry_checks=True,
                seed=clean["seed"],
            )
            run_id = validate_run_id(str(report["meta"]["run_id"]))
            self._runs[run_id] = report
            while len(self._runs) > self.max_saved_runs:
                self._runs.pop(next(iter(self._runs)))
            try:
                self._persist_run(run_id, report)
            except OSError:
                # A completed compute result is still returned, but the save
                # failure is visible in logs instead of silently swallowed.
                logger.exception("failed to persist run %s", run_id)
            logger.info(
                "run complete run_id=%s body=%s wheel=%s target_cd=%.4f n_samples=%s",
                run_id,
                clean["body"],
                clean["wheel"],
                clean["target_cd"],
                clean["n_samples"],
            )
            return report

    @staticmethod
    def _run_summary(run_id: str, rep: Dict[str, Any]) -> Dict[str, Any]:
        fl = rep["datumdual"]["floor"]
        gc = rep["trust"]["generated"]["gate_counts"]
        # Fallbacks relabel saved pre-rule runs: below-reference floor
        # (e.g. 0.20217 < 0.2055) is VERIFY_CFD / not certified, not ACCEPT.
        floor_cd = float(fl.get("raw_floor_cd", fl["trust_region_floor_cd"]))
        conservative_cd = float(fl.get("conservative_floor_cd", floor_cd))
        floor_caution = bool(fl.get("floor_caution", False))
        known_ref = float(fl.get("known_reference_floor_cd", KNOWN_REFERENCE_FLOOR_CD))
        below_ref = bool(fl.get("below_known_reference_floor", floor_cd < known_ref))
        floor_gate = fl.get("trust_region_gate")
        if (floor_caution or below_ref) and floor_gate == "ACCEPT":
            floor_gate = "VERIFY_CFD"
        return {
            "run_id": run_id,
            "timestamp_utc": rep["meta"]["timestamp_utc"],
            "runtime_mode": rep["meta"]["runtime_mode"],
            "target_cd": rep["target_cd"],
            "body": rep["body"],
            "wheel": rep["wheel"],
            "floor_cd": floor_cd,
            "raw_floor_cd": floor_cd,
            "conservative_floor_cd": conservative_cd,
            "empirical_local_min_cd": fl.get("empirical_local_min_cd"),
            "empirical_local_q05_cd": fl.get("empirical_local_q05_cd"),
            "floor_caution": floor_caution,
            "floor_gate": floor_gate,
            "known_reference_floor_cd": known_ref,
            "below_known_reference_floor": below_ref,
            "floor_certification_status": fl.get("certification_status", "not_certified"),
            "gate_counts": gc,
            "cfd_verified": False,
        }

    def list_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
            raise ValueError("limit must be an integer between 1 and 200")
        # Merge disk runs so history survives process restarts.
        if self.runs_dir.exists():
            disk_files = sorted(
                (path for path in self.runs_dir.glob("*.json") if RUN_ID_PATTERN.fullmatch(path.stem)),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            for path in disk_files[: self.max_saved_runs]:
                if path.stem not in self._runs:
                    try:
                        self._runs[path.stem] = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        logger.warning("skipping unreadable saved run %s", path.stem)
        summaries: List[Dict[str, Any]] = []
        ordered = sorted(
            self._runs.items(),
            key=lambda item: str(item[1].get("meta", {}).get("timestamp_utc", "")),
            reverse=True,
        )
        for run_id, rep in ordered[:limit]:
            try:
                summaries.append(self._run_summary(run_id, rep))
            except (KeyError, TypeError, ValueError):
                logger.warning("skipping malformed saved run %s", run_id)
        return summaries

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        run_id = validate_run_id(run_id)
        if run_id in self._runs:
            return self._runs[run_id]
        disk_path = self.runs_dir / f"{run_id}.json"
        # run_id is regex-validated above; this resolve check is defence in depth.
        if disk_path.resolve().parent != self.runs_dir.resolve():
            raise ValueError("Invalid run_id")
        if disk_path.exists():
            try:
                rep = json.loads(disk_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("saved run %s is unreadable", run_id)
                raise KeyError(f"Run {run_id} is unreadable") from exc
            self._runs[run_id] = rep
            return rep
        return None

    def export_geometry_stl(
        self,
        *,
        body: str,
        wheel: str,
        hardpoints: Dict[str, Any],
        aero_params: Dict[str, Any],
    ) -> bytes:
        if body not in BODY_STYLES:
            raise ValueError(f"body must be one of {list(BODY_STYLES)}")
        if wheel not in WHEEL_TYPES:
            raise ValueError(f"wheel must be one of {list(WHEEL_TYPES)}")
        clean_hp = _validate_param_map(
            hardpoints, allowed=set(HARDPOINT_NAMES), label="hardpoint", exact=True
        )
        aero_keys = set(aero_params) if isinstance(aero_params, dict) else set()
        if aero_keys == set(AERO_PARAM_NAMES):
            clean_aero = _validate_param_map(
                aero_params, allowed=set(AERO_PARAM_NAMES), label="aero", exact=True
            )
        elif aero_keys == set(REAL_AERO_PARAM_NAMES):
            clean_aero = _validate_param_map(
                aero_params, allowed=set(REAL_AERO_PARAM_NAMES), label="aero", exact=True
            )
        else:
            raise ValueError(
                "aero_params must contain exactly the 15 synthetic or 15 real DrivAer aero parameters"
            )
        with self._run_lock:
            mesh = self.engine.build_candidate_mesh(clean_hp, clean_aero, body=body, wheel=wheel)
            return export_stl_bytes(mesh, binary=True)

    def export_candidate_stl(self, run_id: str, rank: int) -> bytes:
        if isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= 12:
            raise ValueError("rank must be an integer between 1 and 12")
        rep = self.get_run(run_id)
        if rep is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        cands = rep.get("top_candidates", [])
        match = next((c for c in cands if int(c.get("rank", -1)) == int(rank)), None)
        if match is None:
            raise KeyError(f"Candidate rank {rank} not found in run {run_id}")
        mesh = self.engine.build_candidate_mesh(
            hardpoints_physical=rep["hardpoints_physical"],
            aero_physical=match["aero_physical"],
            body=rep["body"],
            wheel=rep["wheel"],
        )
        return export_stl_bytes(mesh, binary=True)

    def export_report_markdown(self, run_id: str) -> str:
        rep = self.get_run(run_id)
        if rep is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        return render_markdown_report(rep)

    def export_report_json(self, run_id: str) -> str:
        rep = self.get_run(run_id)
        if rep is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        return serialize_report_json(rep)
