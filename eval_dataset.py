from pathlib import Path
import json, numpy as np
from tensorflow import keras
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve, classification_report,
                             confusion_matrix)
from pathlib import Path

# Rutas
BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "processed"
TEST = DATA / "test"
MODEL_DIR = BASE / "models"
MODEL_FP  = MODEL_DIR / "mobilenet_v2_final.keras"   # tu modelo ya entrenado
THR_FP    = MODEL_DIR / "threshold.json"

IMG_SIZE = (224, 224)
BATCH    = 32

# 1) Cargar modelo (no re-entrena)
model = keras.models.load_model(MODEL_FP)  # .keras format OK :contentReference[oaicite:1]{index=1}

# 2) Dataset de test (respeta estructura test/good|bad)
test_ds = keras.utils.image_dataset_from_directory(
    TEST, image_size=IMG_SIZE, batch_size=BATCH, shuffle=False,
    label_mode="binary", class_names=["good","bad"] 
)  # :contentReference[oaicite:2]{index=2}

# 3) Predicciones
y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds])
y_prob = model.predict(test_ds, verbose=0).ravel()

# 4) Métricas
pr_auc  = average_precision_score(y_true, y_prob)    # PR-AUC
roc_auc = roc_auc_score(y_true, y_prob)              # ROC-AUC
print(f"PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f}")  # :contentReference[oaicite:3]{index=3}

# 5) Calibrar umbral con curva PR (ejemplo: máximo F1)
prec, rec, thr = precision_recall_curve(y_true, y_prob)   # :contentReference[oaicite:4]{index=4}
f1 = 2*prec[:-1]*rec[:-1]/(prec[:-1]+rec[:-1]+1e-9)
thr_f1 = float(thr[(f1).argmax()])
print("Threshold (F1):", thr_f1)

# 6) Reporte a ese umbral
y_pred = (y_prob >= thr_f1).astype(int)
print(confusion_matrix(y_true, y_pred))                    # :contentReference[oaicite:5]{index=5}
print(classification_report(y_true, y_pred, digits=4))     # :contentReference[oaicite:6]{index=6}

# 7) Guardar umbral para el live_inference
with open(THR_FP, "w") as f:
    json.dump({"threshold": thr_f1}, f)
print("Guardado:", THR_FP)
