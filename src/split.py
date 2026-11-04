"""Room-grouped cross-validation splits for RoomSense samples."""

from collections import defaultdict
from collections.abc import Mapping, Sequence


def get_room_splits(
    rows: Sequence[Mapping[str, str]],
    n_splits: int = 3,
) -> list[tuple[list[int], list[int]]]:
    """Return train/validation indices, keeping every room within one fold."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    room_to_indices: dict[tuple[str, str | int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        room = row.get("room", "")
        normalized_room = room.strip()
        if normalized_room.casefold() in {"", "unknown"}:
            group_key = ("unknown", index)
        else:
            group_key = ("room", normalized_room)
        room_to_indices[group_key].append(index)

    if len(room_to_indices) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} room-based folds from "
            f"{len(room_to_indices)} distinct rooms"
        )

    folds: list[list[int]] = [[] for _ in range(n_splits)]
    fold_sizes = [0] * n_splits
    groups = sorted(
        room_to_indices,
        key=lambda group: (-len(room_to_indices[group]), group),
    )

    for group in groups:
        fold_index = min(range(n_splits), key=lambda index: (fold_sizes[index], index))
        group_indices = room_to_indices[group]
        folds[fold_index].extend(group_indices)
        fold_sizes[fold_index] += len(group_indices)

    all_indices = set(range(len(rows)))
    splits = []
    for fold in folds:
        val_indices = sorted(fold)
        val_index_set = set(val_indices)
        train_indices = sorted(all_indices - val_index_set)
        splits.append((train_indices, val_indices))

    return splits
