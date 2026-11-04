"""Export and validate the RoomSense model using the challenge input contract."""

import time
from pathlib import Path

import numpy as np
import torch

from .models import RoomSenseCNN, RoomSenseSubmissionModel

FRAMES_SHAPE = (600, 1, 3, 1024, 2)
INTERVALS_SHAPE = (600,)

try:
    import onnx
    import onnxruntime as ort
except ImportError:
    onnx = None
    ort = None


def export_to_onnx(
    model: torch.nn.Module,
    output_path: Path = Path("model.onnx"),
    opset_version: int = 18,
) -> Path:
    """Export a model with raw CSI and ATI inputs named frames and intervals."""
    model.eval()
    example_inputs = (
        torch.zeros(FRAMES_SHAPE, dtype=torch.float32),
        torch.zeros(INTERVALS_SHAPE, dtype=torch.float32),
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[ONNX Export] Exporting model to {output_path}...")
    torch.onnx.export(
        model,
        example_inputs,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["frames", "intervals"],
        output_names=["logits"],
        dynamo=False,
    )
    print("[ONNX Export] Export successful.")
    return output_path


def validate_onnx_model(
    onnx_path: Path,
    max_size_mb: float = 100.0,
    max_inference_sec: float = 0.7,
    num_runs: int = 50,
) -> None:
    """Check ONNX structure, required inputs, output shape, size, and CPU latency."""
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    file_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"\n--- ONNX model validation ---")
    print(f"File size: {file_size_mb:.2f} MB (limit: {max_size_mb} MB)")
    if file_size_mb > max_size_mb:
        raise ValueError(f"ONNX model exceeds the {max_size_mb} MB limit")

    if onnx is None or ort is None:
        raise ImportError("Install onnx and onnxruntime to validate the exported model")

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("ONNX structure is valid.")

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_names = [input_info.name for input_info in session.get_inputs()]
    if input_names != ["frames", "intervals"]:
        raise ValueError(
            "Model input names must be ['frames', 'intervals']; "
            f"found {input_names}"
        )

    inputs = {
        "frames": np.random.randn(*FRAMES_SHAPE).astype(np.float32),
        "intervals": np.random.randn(*INTERVALS_SHAPE).astype(np.float32),
    }

    for _ in range(5):
        outputs = session.run(None, inputs)

    start_time = time.perf_counter()
    for _ in range(num_runs):
        outputs = session.run(None, inputs)
    elapsed = (time.perf_counter() - start_time) / num_runs

    logits = outputs[0]
    if logits.shape != (5,) or logits.dtype != np.float32:
        raise ValueError(
            f"Expected float32 logits with shape (5,), got {logits.dtype} {logits.shape}"
        )

    print(f"Output shape: {logits.shape}")
    print(f"CPU inference: {elapsed:.4f} s/sample (limit: {max_inference_sec} s)")
    if elapsed > max_inference_sec:
        raise ValueError("CPU inference exceeds the time limit")


def main() -> None:
    checkpoint_path = Path("checkpoints/best_model.pt")
    output_onnx_path = Path("model.onnx")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Trained checkpoint not found: {checkpoint_path}. "
            "Run the training script before exporting."
        )

    cnn = RoomSenseCNN(in_channels=6, num_classes=5)
    cnn.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    print(f"Loaded trained weights from {checkpoint_path}.")

    model = RoomSenseSubmissionModel(cnn)
    export_to_onnx(model, output_onnx_path)
    validate_onnx_model(output_onnx_path)


if __name__ == "__main__":
    main()
