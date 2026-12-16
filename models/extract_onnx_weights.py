"""Extract the trained AeroSurrogate joint-MLP weights from its ONNX file.

Why this exists
---------------
The only saved copy of the trained AeroSurrogate joint MLP lives inside
``~/workspace/aerosurrogate/models/aerosurrogate_joint_mlp.onnx``. No PyTorch
``state_dict`` was ever written to disk. This script reads the ONNX
initializers and writes them out as a PyTorch ``state_dict`` so Shadovane can
load the *exact same trained weights* as a differentiable PyTorch module.

NO retraining happens here. The weights are copied verbatim from the ONNX
graph, which itself was exported from the trained PyTorch model
(``MultiTargetResidualMLP``, in_dim=35, hidden 128, 2 residual blocks,
dropout 0.0, predicting [Cd, Cl, frontal_area]).

Run once:
    python -m models.extract_onnx_weights
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

AEROSURROGATE_ROOT = Path(__file__).resolve().parents[2] / "aerosurrogate"
ONNX_PATH = AEROSURROGATE_ROOT / "models" / "aerosurrogate_joint_mlp.onnx"
OUTPUT_PATH = Path(__file__).resolve().parent / "surrogate_mlp.pt"


def extract_state_dict(onnx_path: Path) -> dict[str, torch.Tensor]:
    """Read ONNX initializers into a PyTorch-style state dict."""
    model = onnx.load(str(onnx_path))
    state: dict[str, torch.Tensor] = {}
    for initializer in model.graph.initializer:
        array = numpy_helper.to_array(initializer)
        state[initializer.name] = torch.from_numpy(array.astype(np.float32))
    return state


def main() -> None:
    if not ONNX_PATH.exists():
        raise FileNotFoundError(
            f"AeroSurrogate ONNX model not found: {ONNX_PATH}. "
            "Expected the deployed joint MLP from the AeroSurrogate project."
        )
    state = extract_state_dict(ONNX_PATH)
    print(f"Extracted {len(state)} tensors from {ONNX_PATH.name}:")
    for name, tensor in sorted(state.items()):
        print(f"  {name:35s} {str(tuple(tensor.shape)):14s}")
    torch.save(state, OUTPUT_PATH)
    print(f"Saved PyTorch state dict to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
