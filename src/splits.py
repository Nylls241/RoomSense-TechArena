# splits.py
"""Room-grouped, class-balanced cross-validation split generation."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np


_UNKNOWN_VALUES = {"", "unknown", "unk", "none", "n/a"}


def _normalized(value: str | None) -> str:
    return (value or "").strip().casefold()


def sample_group_key(
    row: Mapping[str, str],
    row_index: int,
) -> tuple[str, ...]:
    room = _normalized(row.get("room"))
    layout = _normalized(row.get("layout"))

    if room in _UNKNOWN_VALUES or layout in _UNKNOWN_VALUES:
        return ("unknown", str(row_index))
    return ("room", layout, room)


def _imbalance_score(
    fold_class_counts: list[Counter[int]],
    fold_sizes: list[int],
    total_class_counts: Counter[int],
    total_size: int,
    n_splits: int,
) -> float:
    class_error = 0.0
    for class_id, total in total_class_counts.items():
        target = total / n_splits
        scale = max(target, 1.0)
        class_error += sum(
            ((fold[class_id] - target) / scale) ** 2
            for fold in fold_class_counts
        )

    target_size = total_size / n_splits
    size_error = sum(
        ((fold_size - target_size) / max(target_size, 1.0)) ** 2
        for fold_size in fold_sizes
    )
    return class_error + 0.25 * size_error


def get_group_stratified_splits(
    rows: Sequence[Mapping[str, str]],
    n_splits: int = 3,
    seed: int = 0,
    attempts: int = 128,
) -> list[tuple[list[int], list[int]]]:
    """Create folds that keep known rooms together and balance class counts.

    Rows with unknown room or layout metadata are treated as individual groups.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    if len(rows) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} folds from {len(rows)} samples"
        )

    grouped_indices: dict[tuple[str, ...], list[int]] = defaultdict(list)
    group_class_counts: dict[tuple[str, ...], Counter[int]] = {}
    total_class_counts: Counter[int] = Counter()
    for index, row in enumerate(rows):
        class_id = int(row["headcount"])
        if class_id not in range(5):
            raise ValueError(f"headcount must be between 0 and 4, got {class_id}")
        grouped_indices[sample_group_key(row, index)].append(index)
        total_class_counts[class_id] += 1

    if len(grouped_indices) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} room-based folds from "
            f"{len(grouped_indices)} distinct groups"
        )

    for key, indices in grouped_indices.items():
        group_class_counts[key] = Counter(
            int(rows[index]["headcount"]) for index in indices
        )

    rarity = {
        key: sum(
            count / total_class_counts[class_id]
            for class_id, count in group_class_counts[key].items()
        )
        for key in grouped_indices
    }

    rng = np.random.default_rng(seed)
    group_keys = list(grouped_indices)
    best_folds = None
    best_score = float("inf")

    for _ in range(attempts):
        order = list(group_keys)
        rng.shuffle(order)
        order.sort(
            key=lambda key: (
                -rarity[key],
                -len(grouped_indices[key]),
            )
        )
        fold_groups = [[] for _ in range(n_splits)]
        fold_class_counts = [Counter() for _ in range(n_splits)]
        fold_sizes = [0] * n_splits

        initial_fold_order = list(range(n_splits))
        rng.shuffle(initial_fold_order)
        for position, key in enumerate(order):
            candidate_folds = (
                [initial_fold_order[position]]
                if position < n_splits
                else range(n_splits)
            )
            scored_candidates = []
            for fold_index in candidate_folds:
                fold_class_counts[fold_index].update(group_class_counts[key])
                fold_sizes[fold_index] += len(grouped_indices[key])
                score = _imbalance_score(
                    fold_class_counts,
                    fold_sizes,
                    total_class_counts,
                    len(rows),
                    n_splits,
                )
                fold_sizes[fold_index] -= len(grouped_indices[key])
                fold_class_counts[fold_index].subtract(group_class_counts[key])
                scored_candidates.append((score, int(fold_index)))

            min_score = min(score for score, _ in scored_candidates)
            best_candidates = [
                fold_index
                for score, fold_index in scored_candidates
                if np.isclose(score, min_score)
            ]
            selected_fold = int(rng.choice(best_candidates))
            fold_groups[selected_fold].append(key)
            fold_class_counts[selected_fold].update(group_class_counts[key])
            fold_sizes[selected_fold] += len(grouped_indices[key])

        score = _imbalance_score(
            fold_class_counts,
            fold_sizes,
            total_class_counts,
            len(rows),
            n_splits,
        )
        if score < best_score:
            best_score = score
            best_folds = fold_groups

    assert best_folds is not None
    all_indices = set(range(len(rows)))
    splits = []
    for fold in best_folds:
        validation_indices = sorted(
            index
            for key in fold
            for index in grouped_indices[key]
        )
        validation_set = set(validation_indices)
        train_indices = sorted(all_indices - validation_set)
        splits.append((train_indices, validation_indices))

    return splits