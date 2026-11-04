import unittest

from src.split import get_room_splits


class RoomSplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"room": "room-a"},
            {"room": "room-a"},
            {"room": "room-a"},
            {"room": "room-b"},
            {"room": "room-b"},
            {"room": "room-c"},
        ]

    def test_splits_are_disjoint_and_keep_rooms_together(self):
        splits = get_room_splits(self.rows, n_splits=3)

        self.assertEqual(len(splits), 3)
        for train_indices, val_indices in splits:
            self.assertFalse(set(train_indices) & set(val_indices))
            self.assertEqual(set(train_indices) | set(val_indices), set(range(len(self.rows))))

            train_rooms = {self.rows[index]["room"] for index in train_indices}
            val_rooms = {self.rows[index]["room"] for index in val_indices}
            self.assertFalse(train_rooms & val_rooms)

        validation_indices = [index for _, fold in splits for index in fold]
        self.assertEqual(sorted(validation_indices), list(range(len(self.rows))))

    def test_requires_enough_distinct_rooms(self):
        with self.assertRaisesRegex(ValueError, "distinct rooms"):
            get_room_splits(self.rows, n_splits=4)

    def test_missing_room_values_are_individual_groups(self):
        rows = [
            {"room": "room-a"},
            {"room": "room-b"},
            {"identifier": "sample-1"},
            {"identifier": "sample-2"},
        ]

        splits = get_room_splits(rows, n_splits=3)

        unknown_validation_folds = [
            fold_index
            for fold_index, (_, val_indices) in enumerate(splits)
            for index in val_indices
            if index >= 2
        ]
        self.assertEqual(len(unknown_validation_folds), 2)
        self.assertEqual(len(set(unknown_validation_folds)), 2)

    def test_unknown_rooms_are_individual_groups(self):
        rows = [
            {"room": "room-a"},
            {"room": "room-b"},
            {"room": "unknown"},
            {"room": "Unknown"},
            {"room": ""},
        ]

        splits = get_room_splits(rows, n_splits=3)

        unknown_validation_folds = []
        for fold_index, (_, val_indices) in enumerate(splits):
            unknown_validation_folds.extend(
                (index, fold_index)
                for index in val_indices
                if index >= 2
            )
        self.assertEqual(len(unknown_validation_folds), 3)
        self.assertEqual(
            len({fold_index for _, fold_index in unknown_validation_folds}),
            3,
        )


if __name__ == "__main__":
    unittest.main()
