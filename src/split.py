import csv
from collections import defaultdict
from pathlib import Path


def get_room_splits(csv_file: str | Path, n_splits: int = 3):
    """Génère les splits de validation croisée par pièce (room) en utilisant uniquement la bibliothèque standard."""
    csv_path = Path(csv_file)

    # 1. Lecture du CSV et regroupement des index d'échantillons par pièce
    room_to_indices = defaultdict(list)
    with csv_path.open(mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            room_to_indices[row["room"]].append(idx)

    # 2. Tri des pièces par nombre d'échantillons pour équilibrer les folds
    unique_rooms = sorted(
        room_to_indices.keys(),
        key=lambda r: len(room_to_indices[r]),
        reverse=True,
    )

    # 3. Distribution des pièces dans n_splits groupes
    folds_indices = [[] for _ in range(n_splits)]
    for i, room in enumerate(unique_rooms):
        fold_target = i % n_splits
        folds_indices[fold_target].extend(room_to_indices[room])

    # 4. Création des paires (train_idx, val_idx)
    all_indices = set(range(sum(len(indices) for indices in room_to_indices.values())))
    splits = []

    for fold in range(n_splits):
        val_idx = sorted(folds_indices[fold])
        train_idx = sorted(list(all_indices - set(val_idx)))
        splits.append((train_idx, val_idx))

    return splits


if __name__ == "__main__":
    # Test d'exécution rapide
    splits = get_room_splits("data/labeled/samples.csv", n_splits=3)
    for fold, (train_idx, val_idx) in enumerate(splits):
        print(
            f"Fold {fold + 1}: Train = {len(train_idx)} échantillons, Val = {len(val_idx)} échantillons"
        )