import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.export_onnx import FRAMES_SHAPE, INTERVALS_SHAPE, export_to_onnx
from src.models import RoomSenseCNN, RoomSenseSubmissionModel


class SubmissionInterfaceTests(unittest.TestCase):
    def test_onnx_accepts_raw_frames_and_intervals(self):
        model = RoomSenseSubmissionModel(RoomSenseCNN()).eval()
        frames = torch.randn(FRAMES_SHAPE)
        frames[::10] = 0
        intervals = torch.randn(INTERVALS_SHAPE)

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "submission.onnx"
            export_to_onnx(model, model_path)
            session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )

            self.assertEqual(
                [item.name for item in session.get_inputs()],
                ["frames", "intervals"],
            )
            logits = session.run(
                ["logits"],
                {
                    "frames": frames.numpy().astype(np.float32),
                    "intervals": intervals.numpy().astype(np.float32),
                },
            )[0]
            with torch.no_grad():
                expected_logits = model(frames, intervals).numpy()

        self.assertEqual(logits.shape, (5,))
        self.assertEqual(logits.dtype, np.float32)
        self.assertTrue(np.isfinite(logits).all())
        np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
