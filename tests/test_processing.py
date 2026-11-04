import unittest

import torch

from src.processing import (
    DataPipelineTransform,
    SubcarrierNormalizer,
    normalize_over_time,
    stable_atan2,
)


class DataPipelineTransformTests(unittest.TestCase):
    def test_stable_atan2_matches_torch_and_handles_origin(self):
        x = torch.tensor([-1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 0.0])
        y = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0])

        actual = stable_atan2(y, x)
        expected = torch.atan2(y, x)

        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected)

    def test_constant_channels_remain_zero_after_normalization(self):
        x = torch.full((2, 600, 3, 1024), 141.421356)

        normalized = normalize_over_time(x, dim=1)

        self.assertTrue(torch.isfinite(normalized).all())
        self.assertEqual(torch.count_nonzero(normalized).item(), 0)
        torch.testing.assert_close(SubcarrierNormalizer()(x), normalized)

    def test_formats_amplitude_and_phase_as_cnn_channels(self):
        frames = torch.randn(600, 1, 3, 1024, 2)
        intervals = torch.randn(600)

        features, transformed_intervals = DataPipelineTransform()(
            frames,
            intervals,
        )

        self.assertEqual(features.shape, (6, 600, 1024))
        self.assertEqual(transformed_intervals.shape, (600,))
        self.assertTrue(torch.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
