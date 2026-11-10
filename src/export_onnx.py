# Model export in ONNX format
"""Train a RoomSense model and export it to ONNX."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch

from src.train_V1 import train_model


def export_model(model, output_path):
    """Export the trained model to ONNX and verify its constraints."""
    model.eval()
    output_path = Path(output_path)

    # Create the output directory if it does not exist.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prepare example inputs for ONNX export.
    frames = torch.zeros(600, 1, 3, 1024, 2, dtype=torch.float32)
    intervals = torch.zeros(600, dtype=torch.float32)
    example = (frames, intervals)

    # Export the PyTorch model to ONNX using the example inputs.
    torch.onnx.export(
        model,
        example,
        str(output_path),
        input_names=["frames", "intervals"],
        output_names=["logits"],
        opset_version=18,
        external_data=False,
    )

    # Configure ONNX Runtime for CPU inference.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    # Load the exported ONNX model into an inference session.
    session = ort.InferenceSession(
        str(output_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    # Prepare the input dictionary using the model's input names.
    inputs = {
        "frames": frames.numpy(),
        "intervals": intervals.numpy(),
    }

    # Run a warm-up inference before measuring execution time.
    session.run(["logits"], inputs)

    # Measure the execution time of a single inference.
    start = perf_counter()
    logits = session.run(["logits"], inputs)[0]
    elapsed = perf_counter() - start

    # Ensure that the model output has the expected shape and data type.
    if logits.shape != (5,) or logits.dtype != np.float32:
        raise ValueError(
            "Model output must be float32 with shape (5,)"
        )

    # Check that the exported ONNX model does not exceed the 100 MB limit.
    size = output_path.stat().st_size
    if size >= 100_000_000:
        raise ValueError("The model must be smaller than 100 MB")

    # Verify that ONNX inference matches PyTorch inference.
    with torch.no_grad():
        torch_logits = model(frames, intervals).cpu().numpy()

    np.testing.assert_allclose(
        logits,
        torch_logits,
        rtol=1e-3,
        atol=1e-5,
    )

    # Display the model path, predicted class, and inference time.
    print(f"Saved {output_path} ({size:,} bytes)")
    print(f"Predicted headcount: {logits.argmax()}")
    print(f"CPU prediction time: {elapsed:.3f} s/sample (after warm-up)")

    # Warn if inference exceeds the allowed CPU execution budget.
    if elapsed >= 0.7:
        print(
            "Warning: prediction exceeds the 0.7 s/sample CPU budget. "
            "Estimate excludes loading overhead; server CPU speed may differ."
        )


def main():
    """Train the model and export it to ONNX."""
    parser = argparse.ArgumentParser(
        description="Train and export the RoomSense model."
    )
    parser.add_argument(
        "data_dir",
        type=Path,
        help="Path to the labeled dataset directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model.onnx"),
        help="Output ONNX file",
    )
    args = parser.parse_args()

    # Train the model and retrieve the trained instance.
    model = train_model(args.data_dir)

    # Export and verify the trained model.
    export_model(model, args.output)


if __name__ == "__main__":
    main()