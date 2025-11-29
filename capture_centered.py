# capture_centered.py 
# -----------------------------------------------------------------------------
# Captura manual guiada en la ROI.
# N = nuevo evento, C = guardar en evento actual, G/B = etiqueta good/bad
# -----------------------------------------------------------------------------
import cv2
import os
import time
import json
import math
from collections import deque
from datetime import datetime
from pathlib import Path
import numpy as np

# -------------------- CONFIGURACIÓN --------------------
BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = os.path.join(BASE_DIR, "dataset", "raw")  # se crearán raw\good y raw\bad
os.makedirs(os.path.join(SAVE_DIR, "good"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "bad"), exist_ok=True)

CAM_INDEX = 1
USE_DIRECTSHOW = True
SHOW_WINDOW = True

# ROI (x1, y1, x2, y2)
ROI = [110, 40, 530, 440]

# Procesamiento (para overlay/guía visual)
USE_BG_SUBTRACTOR = False
CANNY_LOW, CANNY_HIGH = 80, 160
GAUSS_BLUR = 5
MORPH_K = 3

# Teclas
KEY_QUIT = ('q', 'Q')
KEY_TOGGLE_BG = ('f', 'F')
KEY_LABEL_GOOD = ('g', 'G')
KEY_LABEL_BAD = ('b', 'B')
KEY_SAVE_RAW_FRAME = ('c', 'C')  
KEY_NEW_EVENT = ('n', 'N')       
KEY_TOGGLE_DRAW = ('v', 'V')
KEY_PRINT_CAL = ('p', 'P')

# -------------------- ESTADO --------------------
curr_label = "good"  
draw_overlay = True

# Buffers 
meas_hist = deque(maxlen=4)
frame_hist = deque(maxlen=8)
cal_areas = []

# Evento manual
event_counter = int(time.time()) % 1000000 
event_active = False                        
saved_in_event = 0                          

# -------------------- UTILIDADES --------------------
bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)

def setup_camera(index, use_dshow=True):
    if use_dshow:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_SETTINGS, 0)
    else:
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_SETTINGS, 0)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara.")
    return cap

def center_of_rect(x, y, w, h):
    return (x + w // 2, y + h // 2)

def process_roi(roi_bgr, use_bg=False):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if GAUSS_BLUR > 0:
        gray = cv2.GaussianBlur(gray, (GAUSS_BLUR, GAUSS_BLUR), 0)
    if use_bg:
        fgmask = bg.apply(gray)
        kernel = np.ones((MORPH_K, MORPH_K), np.uint8)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel, iterations=1)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel, iterations=2)
        bin_img = fgmask
    else:
        edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
        kernel = np.ones((MORPH_K, MORPH_K), np.uint8)
        bin_img = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, bin_img
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    x, y, w, h = cv2.boundingRect(cnt)
    cx, cy = center_of_rect(x, y, w, h)
    return {"cnt": cnt, "area": area, "bbox": (x, y, w, h), "cx": cx, "cy": cy}, bin_img

def save_crop(crop_bgr, label, event_id, frame_idx):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    fname = f"{label}_event{event_id:06d}_f{frame_idx:03d}_{ts}.jpg"
    out_path = os.path.join(SAVE_DIR, label, fname)
    cv2.imwrite(out_path, crop_bgr)
    return out_path

def main():
    global curr_label, draw_overlay, event_counter, event_active, saved_in_event, USE_BG_SUBTRACTOR

    cap = setup_camera(CAM_INDEX, USE_DIRECTSHOW)
    print("[i] Cámara abierta.")
    print("   Teclas: N=nuevo evento · C=guardar en evento · G/B=label · F=BG · V=overlay · P=cal · Q=salir")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[!] No se pudo leer frame.")
            break

        x1, y1, x2, y2 = ROI
        roi_clean = frame[y1:y2, x1:x2].copy()   
        roi_vis = roi_clean.copy()              
        roi_h, roi_w = roi_clean.shape[:2]
        frame_hist.append(roi_clean.copy())

        meas, bin_img = process_roi(roi_clean, use_bg=USE_BG_SUBTRACTOR)

        # overlays
        if draw_overlay:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0) if event_active else (255,0,0), 2)
            cv2.putText(frame, f"Label:{curr_label} BG:{'ON' if USE_BG_SUBTRACTOR else 'OFF'} "
                                f"EV:{event_counter if event_active else '-'} "
                                f"f:{saved_in_event if event_active else '-'}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        if meas is not None:
            cal_areas.append(meas["area"])
            if draw_overlay:
                bx, by, bw, bh = meas["bbox"]
                cv2.rectangle(roi_vis, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
                cv2.circle(roi_vis, (meas["cx"], meas["cy"]), 4, (0, 255, 255), -1)

        # Mostrar
        if SHOW_WINDOW:
            vis = roi_vis.copy()
            if draw_overlay:
                cv2.circle(vis, (roi_w//2, roi_h//2), 4, (255, 0, 0), -1)
            cv2.imshow("ROI (vista)", vis)
            if draw_overlay:
                cv2.imshow("ROI bin", bin_img)
            cv2.imshow("Frame", frame)

        # Teclas
        key = cv2.waitKey(1) & 0xFFFF
        if key != 0xFFFF:
            ch = chr(key) if 32 <= key <= 126 else ''
            if ch in KEY_QUIT:
                break
            elif ch in KEY_TOGGLE_BG:
                USE_BG_SUBTRACTOR = not USE_BG_SUBTRACTOR
                print(f"[*] BG Subtractor: {'ON' if USE_BG_SUBTRACTOR else 'OFF'}")
            elif ch in KEY_LABEL_GOOD:
                curr_label = "good"
                print("[*] Label = GOOD")
            elif ch in KEY_LABEL_BAD:
                curr_label = "bad"
                print("[*] Label = BAD")
            elif ch in KEY_TOGGLE_DRAW:
                draw_overlay = not draw_overlay
            elif ch in KEY_NEW_EVENT:  # <<< NUEVO >>>
                event_counter += 1
                saved_in_event = 0
                event_active = True
                print(f"[*] Nuevo evento: {event_counter:06d} (label={curr_label})")
            elif ch in KEY_SAVE_RAW_FRAME:  # <<< NUEVO >>>
                if not event_active:
                    print("[!] No hay evento activo. Presiona N para iniciar uno.")
                else:
                    out_path = save_crop(roi_clean, curr_label, event_counter, saved_in_event)
                    print(f"[+] Guardado: {out_path}")
                    saved_in_event += 1
            elif ch in KEY_PRINT_CAL:
                if cal_areas:
                    arr = np.array(cal_areas)
                    print(f"[cal] muestras={len(arr)}  area_mediana={np.median(arr):.1f}  min={arr.min():.1f}  max={arr.max():.1f}")

    cap.release()
    cv2.destroyAllWindows()

    # bitacora
    log = {
        "timestamp": datetime.now().isoformat(),
        "roi": ROI,
        "use_bg_subtractor": USE_BG_SUBTRACTOR,
        "events_last_id": event_counter,
        "note": "Captura manual (N inicia evento, C guarda dentro del evento)."
    }
    with open(os.path.join(SAVE_DIR, "capture_log.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps(log) + "\n")
    print("[i] Captura finalizada.")

if __name__ == "__main__":
    main()

