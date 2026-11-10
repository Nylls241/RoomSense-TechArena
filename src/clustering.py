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
    
    loader = get_unlabeled_clustering_loader(unlabeled_dir)[cite: 10]
    
    features_list = []
    metadata_list = []

    print("\n--- 1. Extraction des caractéristiques non étiquetées ---")
    for batch in loader:
        features = batch["features"]          # Shape: (B, 2, 600, 1, 3, 1024)[cite: 11]
        sample_ids = batch["sample_id"]      # Ex: ['sample_001'][cite: 11]
        window_indices = batch["window_index"]  # Ex: [0][cite: 11]
        rooms = batch["room"]
        layouts = batch["layout"]

        # Réduction statistique simple de l'amplitude pour le clustering (moyenne temporelle & fréquentielle)
        # features[:, 0] = amplitude, features[:, 1] = phase
        amp = features[:, 0]  # Shape: (B, 600, 1, 3, 1024)
        stat_summary = amp.mean(dim=(1, 2, 3)).numpy()  # Extract vectors (B, 1024)
        
        for i in range(len(sample_ids)):
            features_list.append(stat_summary[i])
            metadata_list.append({
                "identifier": f"{sample_ids[i]}_w{window_indices[i]}",
                "original_id": sample_ids[i],
                "window_index": int(window_indices[i]),
                "room": rooms[i],
                "layout": layouts[i],
            })

    X = np.array(features_list)
    print(f"Extraction terminée : {X.shape[0]} fenêtres extraites.")

    print(f"\n--- 2. Clustering K-Means ({n_clusters} clusters) ---")
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    pseudo_labels = kmeans.fit_predict(X)

    print(f"\n--- 3. Écriture du fichier de pseudo-labels : {output_csv} ---")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["identifier", "headcount", "room", "layout"])
        writer.writeheader()
        for meta, label in zip(metadata_list, pseudo_labels):
            writer.writerow({
                "identifier": meta["identifier"],
                "headcount": str(label),
                "room": meta["room"],
                "layout": meta["layout"],
            })

    print(f"Génération terminée avec succès ! Pseudo-échantillons créés dans {output_csv}")


if __name__ == "__main__":
    generate_pseudo_labels()