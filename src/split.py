import pandas as pd
from sklearn.model_selection import GroupKFold

def get_room_splits(csv_file="data/labeled/samples.csv", n_splits=3):
    """
    Génère les indices d'entraînement et de validation groupés par 'room'.
    """
    df = pd.read_csv(csv_file)
    
    gkf = GroupKFold(n_splits=n_splits)
    
    splits = []
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, df['headcount'], groups=df['room'])):
        splits.append((train_idx, val_idx))
        print(f"Fold {fold + 1}: Train={len(train_idx)} échantillons, Val={len(val_idx)} échantillons")
        
    return splits
