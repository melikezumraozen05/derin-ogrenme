import os
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, precision_score, recall_score
import matplotlib.pyplot as plt

# Hocanın deep1.py modeli: 128, 64, 32 ReLU, dropout 0.2, Adam, 10 epoch.
# Her deneyde yalnızca belirtilen seçenek değiştirilir.
ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DIABETES_CSV", ROOT / "diabetes_prediction_dataset.csv"))
df = pd.read_csv(DATA)
y = df["diabetes"].to_numpy(dtype=np.int32)
results = []
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
experiments = [
    ("Referans", True, False, True, False, "binary_crossentropy"),
    ("Drop first False", False, False, True, False, "binary_crossentropy"),
    ("5 Fold", True, True, True, False, "binary_crossentropy"),
    ("No scaler", True, False, False, False, "binary_crossentropy"),
    ("Softmax", True, False, True, True, "categorical_crossentropy"),
    ("MSE", True, False, True, False, "mse"),
]
for ax, (name, drop, kfold, scale, softmax, loss) in zip(axes.flat, experiments):
    X = pd.get_dummies(df.drop(columns="diabetes"), columns=["gender", "smoking_history"], drop_first=drop).to_numpy(dtype=np.float32)
    idx = np.arange(len(y))
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X,y) if kfold else [train_test_split(idx, test_size=0.2, random_state=42, stratify=y)]
    all_y, all_p, fold_rows = [], [], []
    for fold, (tr, te) in enumerate(splits, 1):
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        xtr, xte = X[tr], X[te]
        if scale:
            scaler = StandardScaler()
            xtr = scaler.fit_transform(xtr)
            xte = scaler.transform(xte)
        model = keras.Sequential([
            layers.Input(shape=(X.shape[1],)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dense(2 if softmax else 1, activation="softmax" if softmax else "sigmoid")
        ])
        # Softmax iki sınıf için iki nöron gerektirir; etiket ve loss uyarlanır.
        model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
        target = keras.utils.to_categorical(y[tr], 2) if softmax else y[tr]
        model.fit(xtr, target, epochs=10, batch_size=64, validation_split=0.2, verbose=2)
        raw = model.predict(xte, verbose=0)
        p = raw[:,1] if softmax else raw.ravel()
        all_y.extend(y[te]); all_p.extend(p)
    actual, probs = np.asarray(all_y), np.asarray(all_p)
    pred = (probs >= 0.5).astype(int)
    cm = confusion_matrix(actual, pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    row = dict(Deney=name, TN=tn, FP=fp, FN=fn, TP=tp,
               F1=f1_score(actual,pred,zero_division=0),
               AUC=roc_auc_score(actual,probs),
               Precision=precision_score(actual,pred,zero_division=0),
               Specificity=tn/(tn+fp), Recall=recall_score(actual,pred,zero_division=0))
    results.append(row)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set(title=name, xlabel="Tahmin", ylabel="Gerçek", xticks=[0,1], yticks=[0,1])
    print(row)
table = pd.DataFrame(results)
table.to_csv(ROOT / "sonuclar.csv", index=False)
fig.tight_layout()
fig.savefig(ROOT / "confusion_matrix.png", dpi=150)
print(table.to_string(index=False))
