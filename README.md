# RoomSense-TechArena

RoomSense — Generalisable Occupancy Estimation  A machine learning solution designed for the **Huawei Tech Arena 2026 (Future Network)** challenge.   This repository implements cross-room generalisable indoor occupancy counting (0–4 people) using Channel State Information (CSI) from Wi-Fi signals. 

## Installation

1. Create and activate a virtual environment: 
Open a terminal, go to the project directory, and type:
```sh
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the required dependencies:
```sh
pip install -r requirements.txt
```

## Run 
```sh
python3 example.py /path/to/data/labeled --output OmniSence.onnx

```

Repo Struc : 
```text
RoomSense-TechArena/
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   └── models.py
├── train.py
└── export_onnx.py

TON POTE
└── preprocessing.py
    ├── Chargement des fichiers CSI / ATI
    ├── Lecture des labels
    ├── Vérification des données
    └── Prétraitement
             │
             ▼
TOI
├── models.py
│   └── Architecture du modèle
│
├── train.py
│   ├── Séparation entraînement / validation
│   ├── Entraînement
│   ├── Évaluation
│   └── Retour du modèle entraîné
│
└── export_onnx.py
    └── Appelle train_model() puis exporte le modèle
