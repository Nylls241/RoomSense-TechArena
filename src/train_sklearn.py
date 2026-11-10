# train_sklearn.py
"""
Train and compare Machine Learning baselines (Logistic Regression, Random Forest, SVM)
for RoomSense headcount classification using Scikit-learn.
"""

from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import get_dataloaders


def extract_features_from_sample(frames: torch.Tensor, intervals: torch.Tensor) -> np.ndarray:
    """
    Extract statistical summary features from a single CSI/ATI sample.
    Mirrors the feature engineering performed in models.py (Model_V3).

    Args:
        frames (torch.Tensor): CSI tensor of shape (600, 1, 3, 1024, 2)
        intervals (torch.Tensor): ATI tensor of shape (600,)

    Returns:
        np.ndarray: 1D feature vector of shape (9,)
    """
    # Magnitude (amplitude) over complex components (I/Q)
    abs_frames = frames.abs()

    # CSI statistical aggregations over temporal and spatial dimensions
    mean_val = abs_frames.mean(dim=(1, 2, 3)).mean(dim=0).numpy()       # shape (3,)
    std_val = abs_frames.std(dim=(1, 2, 3)).mean(dim=0).numpy()         # shape (3,)
    min_val = abs_frames.amin(dim=(1, 2, 3)).mean(dim=0).numpy()        # shape (1,) -> squeeze if needed
    max_val = abs_frames.amax(dim=(1, 2, 3)).mean(dim=0).numpy()        # shape (1,)

    # Mean amplitude across all subcarriers/spatial components
    mean_scalar = np.array([mean_val.mean()], dtype=np.float32)
    std_scalar = np.array([std_val.mean()], dtype=np.float32)
    min_scalar = np.array([min_val.mean()], dtype=np.float32)
    max_scalar = np.array([max_val.mean()], dtype=np.float32)

    # ATI temporal interval feature
    interval_scalar = np.array([intervals.mean().item()], dtype=np.float32)

    # Concatenate all scalar features into a single 1D vector (9 features total)
    feature_vector = np.concatenate([
        mean_val.flatten(),       # 3 features
        std_val.flatten(),        # 3 features
        min_scalar,               # 1 feature
        max_scalar,               # 1 feature
        interval_scalar,          # 1 feature
    ])

    return feature_vector


def build_dataset_matrices(loader):
    """
    Iterate over a PyTorch DataLoader and aggregate all samples into 2D NumPy arrays.

    Returns:
        tuple: (X, y) where X has shape (N, num_features) and y has shape (N,)
    """
    X_list = []
    y_list = []

    for frames_batch, intervals_batch, targets_batch in loader:
        # Loop through elements inside batch
        batch_size = frames_batch.size(0)
        for i in range(batch_size):
            feat = extract_features_from_sample(frames_batch[i], intervals_batch[i])
            X_list.append(feat)
            y_list.append(targets_batch[i].item())

    return np.array(X_list), np.array(y_list)


def evaluate_model(name: str, model, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """
    Fit a model, evaluate performance on validation set, and display metrics.
    """
    # Fit model on training set
    model.fit(X_train, y_train)

    # Predict on validation set
    y_pred = model.predict(X_val)

    # Calculate Accuracy and MAE
    acc = accuracy_score(y_val, y_pred)
    mae = mean_absolute_error(y_val, y_pred)

    print(f"| {name:<20} | Accuracy: {acc:.3f} | MAE: {mae:.3f} |")
    return {"model": name, "accuracy": acc, "mae": mae}


def main(data_dir: str = "."):
    """
    Main function to extract dataset matrices and train all 3 baseline models.
    """
    data_path = Path(data_dir)

    print("Loading PyTorch DataLoaders...")
    train_loader, val_loader = get_dataloaders(data_path, val_ratio=0.2, seed=0)

    print("\nExtracting tabular features for Scikit-learn...")
    X_train, y_train = build_dataset_matrices(train_loader)
    X_val, y_val = build_dataset_matrices(val_loader)

    print(f"Features matrix shape -> Train: {X_train.shape}, Val: {X_val.shape}")

    # Define the 3 Machine Learning algorithms
    # Note: StandardScaler is applied to normalize features for Logistic Regression and SVM
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=0)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=0
        ),
        "Support Vector Machine (SVM)": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0, random_state=0)
        )
    }

    print("\n" + "=" * 60)
    print("      BENCHMARK ML BASELINES (Scikit-learn)")
    print("=" * 60)

    results = []
    for name, model in models.items():
        res = evaluate_model(name, model, X_train, y_train, X_val, y_val)
        results.append(res)

    print("=" * 60)


if __name__ == "__main__":
    main()