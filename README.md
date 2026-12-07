# RoomSense – Wi-Fi-Based Occupancy Estimation

**RoomSense** is a machine learning project developed for the **Huawei Tech Arena 2026 – Future Network** challenge.

The objective is to estimate the number of people (0 to 4) present in an indoor environment using Wi-Fi signal measurements, without relying on cameras or other visual monitoring systems.

The project uses **Channel State Information (CSI)** and **Amplitude Information (ATI)** extracted from Wi-Fi signals to train a classification model capable of estimating room occupancy.

An important challenge is **cross-room generalization**: developing a model that can estimate occupancy in different indoor environments rather than relying exclusively on data from a single room.

## Competition Results

- **Competition:** Huawei Tech Arena 2026 – Future Network
- **Final ranking:** 81st (tied), among approximately 100 participating teams.
- **Task:** Indoor occupancy classification (0–4 people).
- **Model export:** ONNX.

## Technical Overview

The project follows a machine learning pipeline:

1. **Data processing:** Loading and preparing labeled CSI/ATI measurements.
2. **Model training:** Training a classification model using the available measurements.
3. **Model evaluation:** Evaluating model performance through cross-validation.
4. **Model export:** Exporting the trained model to ONNX format.
5. **Inference:** Using the exported model to predict the number of occupants from new measurements.

### Technologies

- Python
- PyTorch
- NumPy
- ONNX

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Nylls241/RoomSense-TechArena.git
cd RoomSense-TechArena
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

To train the model and export it to ONNX format, run:

```bash
python src/export_onnx.py data/labeled --output model.onnx
```

**Arguments:**

- `data/labeled`: Path to the labeled dataset.
- `--output model.onnx`: Output path for the exported ONNX model.

The process performs model training and exports the resulting model for inference.

## Example Output

A successful execution produces training logs and an ONNX model.

Example:

```text
Epoch 18/20 - loss: 1.5936
Epoch 19/20 - loss: 1.5950
Epoch 20/20 - loss: 1.5942

Training complete. Returning the trained model.

[torch.onnx] Translate the graph into ONNX... ✅
[torch.onnx] Optimize the ONNX graph... ✅

Saved model.onnx (29,535 bytes)

Predicted headcount: 1
CPU prediction time: 0.808 s/sample (after warm-up)
```

The example illustrates the model export and inference process.

## Project Context

RoomSense was developed as part of the Huawei Tech Arena 2026 challenge, focused on future network technologies.

The project explores how Wi-Fi sensing can be used beyond traditional wireless communication, particularly for indoor occupancy estimation.

**Repository:** [Nylls241/RoomSense-TechArena](https://github.com/Nylls241/RoomSense-TechArena)
