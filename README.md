# RoomSense — Cross-Room Indoor Occupancy Estimation from Wireless CSI

Solution repository for the **Huawei France Tech Arena 2026 — Future Network (Data Communications)** challenge.  
The objective is to predict exact indoor headcount ($0$ to $4$ people) from Wi-Fi **Channel State Information (CSI)** and **Acquisition Time Intervals (ATI)** while generalizing to **previously unseen physical rooms**.

![Challenge](https://img.shields.io/badge/Tech_Arena_2026-Future_Network-red)
![Baseline](https://img.shields.io/badge/Inference_Accuracy-26%25_(Baseline)-orange)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-ONNX_Export-EE4C2C?logo=pytorch&logoColor=white)

---

## Problem Overview & Key Constraints

Indoor radio propagation is heavily shaped by room geometry, furniture, and transceiver placement. Models trained naively on raw CSI tend to overfit room-specific static multipath signatures rather than human-induced channel variations.

* **Task**: 5-class classification (`0`, `1`, `2`, `3`, `4` people) evaluated by exact classification accuracy.
* **Cross-Room Generalization**: Evaluation rooms are strictly disjoint from labeled training rooms ($\mathcal{R}(S) \cap \mathcal{R}(T) = \emptyset$), though unlabeled samples ($\mathcal{R}(U)$) may overlap with target rooms.
* **Signal Specifications**:
  * **CSI**: Complex tensor of shape `(N, 1, 3, 1024)` (`complex64`) representing 1 Tx antenna, 3 Rx antennas, and 1,024 subcarriers over an 80 MHz bandwidth at ~200 Hz (12,000 frames / 60 s for training traces; 600 frames / 3 s for inference).
  * **ATI**: Float32 vector of shape `(N,)` encoding inter-frame intervals in microseconds ($\mu\text{s}$), capturing irregular medium access delays.

---

## Current Status & Baseline Results

* **Current Benchmark**: **26% inference accuracy** on the online evaluation platform (end-to-end baseline pipeline validated, outperforming the 20% uniform random baseline across 5 classes).
* **Pipeline Implemented**:
  * Lossless Blosc2 (`.b2`) data loading and missing-file integrity filtering (`dataset.py`).
  * Room/layout-aware cross-validation splitting to prevent data leakage across physical rooms (`splits.py`).
  * Unsupervised/clustering feature exploration on labeled and unlabeled traces (`clustering.py`, `clustering_data.py`).
  * PyTorch model training and compliant ONNX graph export (`train.py`, `export_onnx.py`).
* **Next Optimization Targets**:
  * Eliminate I/O overhead during Blosc2 decompression in training/validation loops (`blosc2.load_array`).
  * Improve cross-room feature invariance (subcarrier normalization, phase sanitization, temporal Doppler/variance features, and semi-supervised domain adaptation using `unlabeled/`).

---

## Repository Structure

```text
nylls241-roomsense-techarena/
├── README.md
├── LICENSE
├── requirements.txt             # Python dependencies (PyTorch, blosc2, onnx, onnxruntime, numpy, etc.)
├── example.py                   # Official starter inference/loading example
├── example_docs.py              # Reference documentation & data inspection helpers
├── src/
│   ├── __init__.py
│   ├── clustering.py            # Unsupervised clustering models for cross-room representation
│   ├── clustering_data.py       # Feature extraction & preprocessing for clustering
│   ├── dataset.py               # Blosc2 (.b2) CSI/ATI loader & PyTorch Dataset
│   ├── export_onnx.py           # End-to-end training & ONNX model serialization
│   ├── models.py                # Neural network architectures
│   ├── processing.py            # Signal preprocessing (complex decomposition, normalization)
│   ├── splits.py                # Group/room-aware train-validation splitting
│   └── train.py                 # 3-fold cross-validation & evaluation loop (Accuracy / MAE)
└── tests/
    ├── __init__.py
    ├── test_clustering_data.py  # Unit tests for clustering data pipeline
    └── test_models.py           # Unit tests for model forward pass & tensor shapes

```

---

## Installation & Setup

### 1. Clone and Create Virtual Environment

```bash
git clone [https://github.com/nylls241/roomsense-techarena.git](https://github.com/nylls241/roomsense-techarena.git)
cd roomsense-techarena

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

```

### 2. Download & Verify Datasets

Download the official archives and extract them into `data/` (which automatically creates `data/labeled/` and `data/unlabeled/`):

| Dataset | Archive URL | SHA-256 Checksum |
| --- | --- | --- |
| **Labeled Training Data** | [FutureNetwork-data-labeled.zip](https://www.google.com/search?q=https://dl.r0h.eu/techarena2026-paris/FutureNetwork-data-labeled.zip) | `1f60df2d4c1459c307e444741056e17a5ec537614cf577331ed04eb94d0765c1` |
| **Unlabeled Training Data** | [FutureNetwork-data-unlabeled.zip](https://www.google.com/search?q=https://dl.r0h.eu/techarena2026-paris/FutureNetwork-data-unlabeled.zip) | `4b4adf44827d2f62b87c8ce5dae805562964304f73ab40609b5a9efee83c373a` |

```bash
mkdir -p data && cd data
wget [https://dl.r0h.eu/techarena2026-paris/FutureNetwork-data-labeled.zip](https://dl.r0h.eu/techarena2026-paris/FutureNetwork-data-labeled.zip)
wget [https://dl.r0h.eu/techarena2026-paris/FutureNetwork-data-unlabeled.zip](https://dl.r0h.eu/techarena2026-paris/FutureNetwork-data-unlabeled.zip)

# Verify archive integrity
sha256sum FutureNetwork-data-*.zip

# Extract into data/labeled/ and data/unlabeled/
unzip FutureNetwork-data-labeled.zip
unzip FutureNetwork-data-unlabeled.zip
cd ..

```

---

## Usage

### Train & Export ONNX Model

Run cross-validation training and export the final model with embedded weights to `model.onnx`:

```bash
python src/export_onnx.py data/labeled --output model.onnx

```

### Run Unit Tests

Verify model input/output tensor shapes and preprocessing logic before submitting:

```bash
pytest tests/

```

---

## ONNX Submission Contract

Any model submitted to the Agorize evaluation judge must adhere to the following runtime and I/O specifications:

* **Format & Size**: Single `.onnx` file (`< 100 MB`) with all weights embedded.
* **Runtime Budget**: CPU execution via `onnxruntime`, `< 6 GB` RAM, `< 0.7 s` average inference time per sample.

| Direction | Tensor Name | Shape | Dtype | Description |
| --- | --- | --- | --- | --- |
| **Input** | `frames` | `(600, 1, 3, 1024, 2)` | `float32` | 600 consecutive CSI frames; last dim = `[real, imag]` components |
| **Input** | `intervals` | `(600,)` | `float32` | Inter-frame acquisition intervals in $\mu\text{s}$ (`intervals[-1] = 0`) |
| **Output** | `logits` | `(5,)` | `float32` | Unnormalized class scores for headcount `0..4` (`pred = argmax(logits)`) |

---

## License

This project is licensed under the terms specified in the [LICENSE](https://www.google.com/search?q=LICENSE) file.


