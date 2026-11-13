"""
Note : This is example.py code provides by Huawei just refactired with useful comments

Load a compressed RoomSense sample and export an untrained PyTorch model.

Run from this folder with Python 3.14:
    python -m pip install -r requirements.txt
    python example_docs.py /path/to/data/labeled --output model.onnx

Replace ExampleModel with your own trained model when preparing a submission.
"""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import blosc2
import numpy as np
import onnxruntime as ort
import torch
from torch import nn


class ExampleModel(nn.Module):
    """Define a simple neural network for headcount classification."""

    def __init__(self):
        """Initialize the model with a linear classification layer."""
        super().__init__()
        self.classifier = nn.Linear(3, 5)

    def forward(self, frames, intervals):
        """
        Process input frames and intervals to produce classification scores.

        Args:
            frames: Input CSI frames represented as a PyTorch tensor.
            intervals: Input ATI intervals represented as a PyTorch tensor.

        Returns:
            A tensor containing five classification scores (logits).
        """
        components = frames.abs().mean(dim=(1, 2, 3)).mean(dim=0)
        interval = intervals.mean().reshape(1)
        return self.classifier(torch.cat((components, interval)))


def load_sample(folder, identifier):
    """
    Load CSI and ATI arrays for a given sample identifier.

    Args:
        folder: Path to the directory containing the sample files.
        identifier: Unique identifier of the sample.

    Returns:
        A tuple containing the CSI and ATI NumPy arrays.
    """
    csi = blosc2.load_array(str(folder / f"CSI_{identifier}.b2"))
    ati = blosc2.load_array(str(folder / f"ATI_{identifier}.b2"))
    return csi, ati


def main():
    """Load sample data, export the model to ONNX, and validate its inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", type=Path, help="Extracted labeled or unlabeled folder"
    )
    parser.add_argument("--output", type=Path, default=Path("model.onnx"))
    args = parser.parse_args()

    # Read the identifier of the first sample from the CSV file.
    with (args.data_dir / "samples.csv").open(newline="") as stream:
        identifier = next(csv.DictReader(stream))["identifier"]

    # Load the CSI and ATI data associated with the selected sample.
    csi, ati = load_sample(args.data_dir, identifier)

    # Convert complex CSI values into real and imaginary float32 components.
    frames = csi[:600].view(np.float32).reshape(600, 1, 3, 1024, 2)

    # Copy the first 600 ATI values and reset the last interval to zero.
    intervals = ati[:600].copy()
    intervals[-1] = 0

    # Convert NumPy arrays into PyTorch tensors for model export.
    example = (torch.from_numpy(frames), torch.from_numpy(intervals))

    # Initialize the model and switch it to evaluation mode.
    model = ExampleModel().eval()

    # Export the PyTorch model to ONNX using the example inputs.
    torch.onnx.export(
        model,
        example,
        str(args.output),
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
        str(args.output), sess_options=options, providers=["CPUExecutionProvider"]
    )

    # Prepare the input dictionary using the model's input names.
    inputs = {"frames": frames, "intervals": intervals}

    # Run a warm-up inference before measuring execution time.
    session.run(["logits"], inputs)

    # Measure the execution time of a single inference.
    start = perf_counter()
    logits = session.run(["logits"], inputs)[0]
    elapsed = perf_counter() - start

    # Ensure that the model output has the expected shape and data type.
    if logits.shape != (5,) or logits.dtype != np.float32:
        raise ValueError("Model output must be float32 with shape (5,)")

    # Check that the exported model does not exceed the 100 MB size limit.
    size = args.output.stat().st_size
    if size >= 100_000_000:
        raise ValueError("The model must be smaller than 100 MB")

    # Display the model path, predicted class, and inference time.
    print(f"Saved {args.output} ({size:,} bytes)")
    print(f"Predicted headcount: {logits.argmax()} (untrained example model)")
    print(f"CPU prediction time: {elapsed:.3f} s/sample (after warm-up)")

    # Warn if the inference time exceeds the allowed CPU execution budget.
    if elapsed >= 0.7:
        print(
            "Warning: prediction exceeds the 0.7 s/sample CPU budget. "
            "Estimate excludes loading overhead; server CPU speed may differ."
        )


if __name__ == "__main__":
    # Execute the main function when the script is run directly.
    main()