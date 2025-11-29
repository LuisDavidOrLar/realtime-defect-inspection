# -----------------------------------------------------------------------------
# Prepara el dataset en carpetas train/val/test a partir de dataset/raw/<label>.
# Split por "evento" (eventXXXXXX) para evitar fuga de datos del mismo plato.
# Asegura tamaño mínimo para MobileNetV2 y fija orden de clases.
# -----------------------------------------------------------------------------
import os
import re
import csv
import shutil
import random
import math
from pathlib import Path
from PIL import Image  

# --- RUTAS ---
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
OUT_DIR = os.path.join(BASE_DIR, "dataset", "processed")

# --- CONFIG ---
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
LABELS = ["good", "bad"]  
SEED = 42
MIN_SIZE = (96, 96)  

# ..._event000123_f...
EVENT_RE = re.compile(r"_event(\d{6})_")
IMG_EXTS = {".jpg", ".jpeg", ".png"}  

def valid_image(path):
    """Devuelve (ok_bool, w, h). Considera corruptas o demasiado pequeñas."""
    try:
        with Image.open(path) as img:
            w, h = img.size
            if w < MIN_SIZE[0] or h < MIN_SIZE[1]:
                return False, w, h
            img.verify() 
        return True, w, h
    except Exception:
        return False, 0, 0

def collect_files():
    items = []
    for label in LABELS:
        p = Path(RAW_DIR, label)
        if not p.exists():
            print(f"[warn] No existe {p}")
            continue
        for f in p.iterdir():
            if f.suffix.lower() not in IMG_EXTS: 
                continue
            m = EVENT_RE.search(f.name)
            evt = m.group(1) if m else f"X{hash(f.name) % 10**6:06d}"
            ok, w, h = valid_image(f)  # NEW
            items.append({
                "label": label,
                "path": str(f),
                "name": f.name,
                "event": evt,
                "ok": ok, "w": w, "h": h
            })
    return items

def split_by_event(items):
    """Split por evento con mínimos para no dejar train/val vacíos."""
    by_evt = {}
    for it in items:
        key = (it["label"], it["event"])
        by_evt.setdefault(key, []).append(it)

    random.seed(SEED)
    out = {"train": [], "val": [], "test": []}

    for label in LABELS:
        keys = [k for k in by_evt.keys() if k[0] == label]
        random.shuffle(keys)
        n = len(keys)

        if n >= 3:
            n_train = max(1, math.ceil(n * SPLITS["train"]))
            n_val   = max(1, math.ceil(n * SPLITS["val"]))
            if n_train + n_val > n:
                n_val = max(1, n - n_train)
            n_test  = max(0, n - n_train - n_val)
            ks_train = keys[:n_train]
            ks_val   = keys[n_train:n_train+n_val]
            ks_test  = keys[n_train+n_val:]
        elif n == 2:
            ks_train, ks_val, ks_test = [keys[0]], [keys[1]], []
        elif n == 1:
            ks_train, ks_val, ks_test = [keys[0]], [], []
        else:
            ks_train = ks_val = ks_test = []

        for k in ks_train: out["train"].extend(by_evt[k])
        for k in ks_val:   out["val"].extend(by_evt[k])
        for k in ks_test:  out["test"].extend(by_evt[k])

    return out

def prepare_dirs():
    for split in SPLITS.keys():
        for label in LABELS:
            Path(OUT_DIR, split, label).mkdir(parents=True, exist_ok=True)
    Path(OUT_DIR, "_discarded").mkdir(parents=True, exist_ok=True)  # NEW
    # NEW: guarda orden de clases (útil para keras.utils.image_dataset_from_directory)
    (Path(OUT_DIR) / "class_names.txt").write_text("\n".join(LABELS), encoding="utf-8")

def copy_split(splits):
    prepare_dirs()

    manifest_rows = []
    discarded = []

    for split, items in splits.items():
        for it in items:
            src = Path(it["path"])
            if not it["ok"]:
                # mover a descartados si es corrupta o <96px
                dst_bad = Path(OUT_DIR, "_discarded", f"{split}__{it['label']}__{it['name']}")
                shutil.copy2(src, dst_bad)
                discarded.append([split, it["label"], it["event"], str(dst_bad), it["w"], it["h"]])
                continue

            dst = Path(OUT_DIR, split, it["label"], it["name"])
            if dst.exists():
                stem, suf = dst.stem, dst.suffix
                k = 1
                while True:
                    new_dst = dst.with_name(f"{stem}__{k}{suf}")
                    if not new_dst.exists():
                        dst = new_dst
                        break
                    k += 1
            shutil.copy2(src, dst)
            manifest_rows.append([split, it["label"], it["event"], str(dst), it["w"], it["h"]])

    # Manifiestos
    with open(Path(OUT_DIR, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "event", "path", "width", "height"])
        w.writerows(manifest_rows)

    with open(Path(OUT_DIR, "discarded.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "event", "path", "width", "height"])
        w.writerows(discarded)

def main():
    print("[i] Reuniendo archivos...")
    items = collect_files()
    if not items:
        print("[!] No se encontraron imágenes en dataset/raw.")
        return
    print(f"[i] Total imágenes encontradas: {len(items)}")

    # Reporte de eventos detectados por clase
    events_per_label = {l: set() for l in LABELS}
    for it in items:
        events_per_label[it["label"]].add(it["event"])
    for l in LABELS:
        print(f"[i] {l}: {len(events_per_label[l])} eventos")

    print("[i] Split por evento...")
    splits = split_by_event(items)

    print("[i] Copiando archivos a processed/train|val|test ...")
    copy_split(splits)

    # Resumen por split/clase (solo válidas)
    counts = {s: {l: 0 for l in LABELS} for s in SPLITS.keys()}
    for s, lst in splits.items():
        for it in lst:
            if it["ok"]:
                counts[s][it["label"]] += 1
    print("[i] Resumen válidas:")
    for s in ["train", "val", "test"]:
        print(f"  {s}: " + ", ".join([f"{l}={counts[s][l]}" for l in LABELS]))
    print(f"[i] Manifest en: {Path(OUT_DIR, 'manifest.csv')}")
    print(f"[i] Descartadas (<{MIN_SIZE[0]}x{MIN_SIZE[1]} o corruptas): {Path(OUT_DIR, 'discarded.csv')}")

if __name__ == "__main__":
    main()
