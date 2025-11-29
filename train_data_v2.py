from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Rutas reales
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR  = BASE_DIR / "dataset" / "processed"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR   = DATA_DIR / "val"
TEST_DIR  = DATA_DIR / "test"   # (para evaluar al final si quieres)
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Sanity checks
assert (TRAIN_DIR/"good").exists() and (TRAIN_DIR/"bad").exists()
assert (VAL_DIR/"good").exists()   and (VAL_DIR/"bad").exists()

IMG_SIZE = (224, 224)
BATCH    = 32
SEED     = 42
AUTOTUNE = tf.data.AUTOTUNE

# Datasets (forzamos orden de clases -> good=0, bad=1)
train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="binary", shuffle=True, seed=SEED,
    class_names=["good","bad"]
).prefetch(AUTOTUNE)

val_ds = keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    label_mode="binary", shuffle=False,
    class_names=["good","bad"]
).prefetch(AUTOTUNE)

# Modelo MobileNetV2 + preprocess (escala a [-1,1])
inputs = keras.Input(shape=IMG_SIZE + (3,))
x = layers.Rescaling(scale=1./127.5, offset=-1)(inputs)  # [-1,1] para MobileNetV2
base = keras.applications.MobileNetV2(
    include_top=False, weights="imagenet", input_tensor=x, pooling="avg"
)
y = layers.Dropout(0.25)(base.output)
outputs = layers.Dense(1, activation="sigmoid")(y)
model = keras.Model(inputs, outputs)

# ===== FASE 1: backbone congelado =====
for l in base.layers: l.trainable = False
cbs = [
    keras.callbacks.ModelCheckpoint(MODEL_DIR / "mobilenet_v2_stage1.keras",
                                    monitor="val_auc_pr", mode="max", save_best_only=True),
    keras.callbacks.EarlyStopping(monitor="val_auc_pr", mode="max",
                                  patience=5, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=2, min_lr=1e-6),
]
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
    metrics=[keras.metrics.AUC(curve="PR", name="val_pr"),
             keras.metrics.AUC(curve="ROC", name="val_roc"),
             keras.metrics.BinaryAccuracy(name="acc")]
)
print("=== FASE 1 ===")
model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=cbs)

# ===== FASE 2: fine-tuning parcial =====
print("=== FASE 2 ===")
model = keras.models.load_model(MODEL_DIR / "mobilenet_v2_stage1.keras")
for l in base.layers: l.trainable = False
for l in base.layers[-50:]: l.trainable = True

model.compile(
    optimizer=keras.optimizers.Adam(3e-5),
    loss=keras.losses.BinaryCrossentropy(label_smoothing=0.02),
    metrics=[keras.metrics.AUC(curve="PR", name="val_pr"),
             keras.metrics.AUC(curve="ROC", name="val_roc"),
             keras.metrics.BinaryAccuracy(name="acc")]
)
model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=cbs)
model.save(MODEL_DIR / "mobilenet_v2_final.keras")
