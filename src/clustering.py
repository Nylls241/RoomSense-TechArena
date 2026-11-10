# clustering.py
"""Module de clustering et de génération de pseudo-labels sur les données non étiquetées."""

import csv
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans

from clustering_data import get_unlabeled_clustering_loader


def generate_pseudo_labels(
    unlabeled_dir: str | Path = "data/unlabeled",
    output_csv: str | Path = "data/unlabeled/pseudo_samples.csv",
    n_clusters: int = 5,
    seed: int = 0,
):
    """Charge les données non étiquetées, applique K-Means et sauvegarde les pseudo-labels."""
    unlabeled_dir = Path(unlabeled_dir)
    output_csv = Path(output_csv)

    loader = get_unlabeled_clustering_loader(unlabeled_dir)
    total_windows = len(loader.dataset)

    features_list = []
    metadata_list = []

    print("\n--- 1. Extraction des caractéristiques non étiquetées ---")

    # torch.no_grad() désactive le calcul de gradient pour accélérer et économiser la RAM
    with torch.no_grad():
        for step, batch in enumerate(loader, start=1):
            features = batch["features"]          # Shape: (B, 2, 600, 1, 3, 1024)
            sample_ids = batch["sample_id"]
            window_indices = batch["window_index"]
            rooms = batch["room"]
            layouts = batch["layout"]

            # Réduction statistique de l'amplitude (moyenne sur le temps et les récepteurs)
            amp = features[:, 0]  # Shape: (B, 600, 1, 3, 1024)
            stat_summary = amp.mean(dim=(1, 2, 3)).cpu().numpy()  # Vecteur (B, 1024)

            for i in range(len(sample_ids)):
                features_list.append(stat_summary[i])
                metadata_list.append({
                    "identifier": sample_ids[i],
                    "window_index": int(window_indices[i]),
                    "room": rooms[i][0] if isinstance(rooms[i], (list, tuple)) else rooms[i],
                    "layout": layouts[i][0] if isinstance(layouts[i], (list, tuple)) else layouts[i],
                })

            # Affichage natif de la progression
            if step % 100 == 0 or step == total_windows:
                print(f"Avancement : {step}/{total_windows} fenêtres traitées ({step / total_windows * 100:.1f}%)")

    X = np.array(features_list)
    print(f"\nExtraction terminée : {X.shape[0]} fenêtres extraites.")

    print(f"\n--- 2. Clustering K-Means ({n_clusters} clusters) ---")
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    pseudo_labels = kmeans.fit_predict(X)

    print(f"\n--- 3. Écriture du fichier de pseudo-labels : {output_csv} ---")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["identifier", "headcount", "room", "layout", "window_index"])
        writer.writeheader()
        for meta, label in zip(metadata_list, pseudo_labels):
            writer.writerow({
                "identifier": meta["identifier"],
                "headcount": str(label),
                "room": meta["room"],
                "layout": meta["layout"],
                "window_index": meta["window_index"],
            })

    print(f"\nGénération terminée avec succès ! Pseudo-échantillons créés dans {output_csv}")


if __name__ == "__main__":
    generate_pseudo_labels()