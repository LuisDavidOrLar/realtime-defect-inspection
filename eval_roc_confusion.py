from pathlib import Path
import numpy as np, json, os
from tensorflow import keras
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Rutas
BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "processed"
TEST = DATA / "test"
MODEL_DIR = BASE / "models"
MODEL_FP  = MODEL_DIR / "mobilenet_v2_final.keras"
THR_FP    = MODEL_DIR / "threshold.json"

IMG_SIZE = (224, 224); BATCH = 32

# 1) Cargar modelo y test
model = keras.models.load_model(MODEL_FP)
test_ds = keras.utils.image_dataset_from_directory(
    TEST, image_size=IMG_SIZE, batch_size=BATCH, shuffle=False,
    label_mode="binary", class_names=["good","bad"]
)  # estructura de carpetas inferida por Keras :contentReference[oaicite:4]{index=4}

y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds])
y_prob = model.predict(test_ds, verbose=0).ravel()

# 2) ROC + AUC
fpr, tpr, _ = roc_curve(y_true, y_prob)            # :contentReference[oaicite:5]{index=5}
auc_roc = roc_auc_score(y_true, y_prob)            # :contentReference[oaicite:6]{index=6}
print(f"ROC-AUC (test): {auc_roc:.4f}")

plt.figure()
plt.plot(fpr, tpr, label=f"ROC (AUC={auc_roc:.3f})")
plt.plot([0,1], [0,1], linestyle="--", label="Azar")
plt.xlabel("FPR (1 - Specificity)"); plt.ylabel("TPR (Recall)")
plt.title("Curva ROC - Test"); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(MODEL_DIR / "roc_curve_test.png", dpi=150); plt.close()

# 3) Matriz de confusión al umbral de producción
thr = 0.5
if os.path.isfile(THR_FP):
    try:
        thr = float(json.load(open(THR_FP))["threshold"])
    except Exception:
        pass

y_pred = (y_prob >= thr).astype(int)
cm = confusion_matrix(y_true, y_pred)              # :contentReference[oaicite:7]{index=7}
print("Matriz de confusión (umbral =", thr, ")\n", cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["good","bad"])  # :contentReference[oaicite:8]{index=8}
fig, ax = plt.subplots()
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Matriz de confusión (thr={thr:.3f}) - Test")
plt.tight_layout(); plt.savefig(MODEL_DIR / "confusion_matrix_test.png", dpi=150); plt.close()
