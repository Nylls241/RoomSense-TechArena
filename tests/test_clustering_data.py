import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.clustering_data import (
    UnlabeledWindowDataset,
    get_unlabeled_clustering_loader,
)


class UnlabeledClusteringDataTests(unittest.TestCase):
    def setUp(self):
        self.csi = np.empty((8, 1, 3, 1024), dtype=np.complex64)
        self.csi[:4] = 1 + 1j
        self.csi[4:] = 2 + 2j
        self.ati = np.ones(8, dtype=np.float32)
        self.row = {
            "identifier": "u-sample",
            "layout": "d",
            "room": "d1",
            "acquisition": "hash1",
            "headcount": "unlabeled",
        }

    def test_dataset_emits_all_windows_with_separate_metadata(self):
        with (
            patch("src.clustering_data.FRAME_COUNT", 4),
            patch("src.clustering_data.FRAME_STRIDE", 4),
            patch("src.clustering_data.EXPECTED_FRAME_COUNT", 8),
            patch(
                "src.clustering_data.load_sample_raw",
                return_value=(self.csi, self.ati),
            ) as load_sample,
        ):
            dataset = UnlabeledWindowDataset("unused", [self.row])
            first = dataset[0]
            second = dataset[1]

        self.assertEqual(len(dataset), 2)
        self.assertEqual(first["window_index"], 0)
        self.assertEqual(second["window_index"], 1)
        self.assertEqual(first["features"].shape, (2, 4, 1, 3, 1024))
        self.assertTrue(np.allclose(first["features"][0].numpy(), 2 ** 0.5))
        self.assertTrue(np.allclose(second["features"][0].numpy(), 2 * 2 ** 0.5))
        self.assertEqual(first["sample_id"], "u-sample")
        self.assertEqual(first["room"], "d1")
        self.assertNotIn("headcount", first)
        load_sample.assert_called_once()

    def test_loader_uses_only_unlabeled_rows_and_preserves_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            row = dict(self.row)
            with (data_dir / "samples.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)
            (data_dir / f"CSI_{row['identifier']}.b2").touch()
            (data_dir / f"ATI_{row['identifier']}.b2").touch()

            with (
                patch("src.clustering_data.FRAME_COUNT", 4),
                patch("src.clustering_data.FRAME_STRIDE", 4),
                patch("src.clustering_data.EXPECTED_FRAME_COUNT", 8),
                patch(
                    "src.clustering_data.load_sample_raw",
                    return_value=(self.csi, self.ati),
                ),
            ):
                loader = get_unlabeled_clustering_loader(data_dir)
                batch = next(iter(loader))

        self.assertEqual(len(loader.dataset), 2)
        self.assertEqual(tuple(batch["features"].shape), (1, 2, 4, 1, 3, 1024))
        self.assertEqual(batch["sample_id"], ["u-sample"])
        self.assertEqual(batch["window_index"].tolist(), [0])
        self.assertNotIn("headcount", batch)

    def test_rejects_labeled_rows_in_unlabeled_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            row = dict(self.row, headcount="2")
            with (data_dir / "samples.csv").open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow(row)

            with self.assertRaisesRegex(ValueError, "headcount='unlabeled'"):
                get_unlabeled_clustering_loader(data_dir)


if __name__ == "__main__":
    unittest.main()
