import cv2, time
import os
from pathlib import Path

# --- Cámara ---
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  
if not cap.isOpened():
    print("No se pudo acceder a la cámara.")
    raise SystemExit

cap.set(cv2.CAP_PROP_SETTINGS, 1)

BASE_DIR = Path(__file__).resolve().parent
save_path = BASE_DIR / "DefectDetectionSystem"

save_path.mkdir(parents=True, exist_ok=True)
image_count = 0

# --- ROI inicial (x1, y1, x2, y2) ---
roi = [130, 40, 510, 440]

# --- Modo de redimensionado ---
resize_mode = False
step = 10           
min_w, min_h = 40, 40  

# Códigos de flechas con waitKeyEx 
KEY_LEFT  = 2424832
KEY_UP    = 2490368
KEY_RIGHT = 2555904
KEY_DOWN  = 2621440

def clamp_roi_to_bounds(cx, cy, w, h, W, H):

    half_w = w // 2
    half_h = h // 2

    # Ajusta para no salirte por los bordes
    x1 = max(0, cx - half_w)
    y1 = max(0, cy - half_h)
    x2 = min(W - 1, cx + half_w)
    y2 = min(H - 1, cy + half_h)

    # Si el recorte anterior redujo demasiado, recalcula w/h reales
    if x2 <= x1:  
        x2 = min(W - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(H - 1, y1 + 1)

    return [x1, y1, x2, y2]

print("S = activar/desactivar tamaño | Flechas = escalar uniforme | [ / ] = paso | C = capturar | Q = salir")

while True:
    ok, frame = cap.read()
    if not ok:
        print("No se pudo leer el frame. Saliendo")
        break

    H, W = frame.shape[:2]
    print(roi)
    # Asegura que el ROI actual esté dentro de la imagen
    x1, y1, x2, y2 = roi
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w // 2
    cy = y1 + h // 2
    roi = clamp_roi_to_bounds(cx, cy, w, h, W, H)
    x1, y1, x2, y2 = roi
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w // 2
    cy = y1 + h // 2

    # Dibujo (verde si estás en modo tamaño)
    color = (0, 255, 0) if resize_mode else (255, 0, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)  # docs: cv2.rectangle(img, pt1, pt2, color, thickness) :contentReference[oaicite:1]{index=1}
    cv2.putText(frame, f"Resize: {'ON' if resize_mode else 'OFF'} | step={step}",
                (0, 0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Captura con Webcam", frame)

    key = cv2.waitKeyEx(1)  # waitKeyEx detecta flechas mejor que waitKey :contentReference[oaicite:2]{index=2}

    if key in (ord('q'), ord('Q')):
        break

    elif key in (ord('c'), ord('C')):
        crop = frame[y1:y2, x1:x2]
        image_path = os.path.join(save_path, f"image_{image_count}.jpg")
        cv2.imwrite(image_path, crop)
        print(f"Guardada: {image_path}")
        image_count += 1

    elif key in (ord('s'), ord('S')):
        resize_mode = not resize_mode

    elif key == ord('['):
        step = max(1, step - 1)
    elif key == ord(']'):
        step = min(200, step + 1)

    # --- Escalado uniforme desde el centro ---
    if resize_mode and key != -1:
        new_w, new_h = w, h
        if key == KEY_LEFT:         # crecer ancho (uniforme)
            new_w = w + 2 * step
        elif key == KEY_RIGHT:      # decrecer ancho (uniforme)
            new_w = max(min_w, w - 2 * step)
        elif key == KEY_UP:         # crecer alto (uniforme)
            new_h = h + 2 * step
        elif key == KEY_DOWN:       # decrecer alto (uniforme)
            new_h = max(min_h, h - 2 * step)

        # Limita tamaño máximo para no salirte del frame (según centro actual)
        max_w = 2 * min(cx, (W - 1) - cx)
        max_h = 2 * min(cy, (H - 1) - cy)
        new_w = int(max(min_w, min(new_w, max_w if max_w > 0 else w)))
        new_h = int(max(min_h, min(new_h, max_h if max_h > 0 else h)))

        # Recalcula ROI desde el centro
        roi = clamp_roi_to_bounds(cx, cy, new_w, new_h, W, H)

cap.release()
cv2.destroyAllWindows()


