import os, json, time
import numpy as np
import cv2
from tensorflow import keras
from pathlib import Path

# --- GUI ---
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# --- Excel/fecha ---
import pandas as pd
from datetime import datetime

# --- Serial (Arduino) ---
try:
    import serial
    import serial.tools.list_ports as list_ports
except Exception:
    serial = None
    list_ports = None

# ------------------ CONFIG ------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_FP   = os.path.join(BASE_DIR, "models", "mobilenet_v2_final.keras")
THR_FP     = os.path.join(BASE_DIR, "models", "threshold.json")

# Splash (logo + frase)
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
LOGO_FP    = os.path.join(ASSETS_DIR, "logo_unet_azul.png")
SPLASH_TEXT = (
    "Desarrollo de un sistema de inspección automática de calidad con visión artificial "
    "para los productos plásticos de Plásticos Michelena C.A."
)

CAM_INDEX        = 1
USE_DIRECTSHOW   = True
USE_CLAHE        = False

ROI = [110, 40, 530, 440]            # x1,y1,x2,y2
PRED_THRESHOLD   = 0.652
IMG_SIZE         = (224, 224)
SHOW_BIN         = True
DRAW             = True

# Presencia muy simple (una decisión por "pieza")
MISSING_TO_RESET = 3
MIN_AREA_PX      = 2000
MAX_AREA_PX      = 10_000_000
GAUSS_BLUR       = 5
CANNY_LOW, CANNY_HIGH = 80, 160
MORPH_K          = 3

# ------------------ Helpers ------------------
def try_load_threshold():
    global PRED_THRESHOLD
    if os.path.isfile(THR_FP):
        try:
            with open(THR_FP, "r") as f:
                PRED_THRESHOLD = float(json.load(f).get("threshold", PRED_THRESHOLD))
                print(f"[*] Umbral cargado: {PRED_THRESHOLD:.3f}")
        except Exception as e:
            print(f"[!] No se pudo leer threshold.json: {e}")

def setup_camera(index, use_dshow=True):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if use_dshow else cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara.")
    return cap

def process_roi(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if GAUSS_BLUR > 0:
        gray = cv2.GaussianBlur(gray, (GAUSS_BLUR, GAUSS_BLUR), 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    kernel = np.ones((MORPH_K, MORPH_K), np.uint8)
    bin_img = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, bin_img
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < MIN_AREA_PX or area > MAX_AREA_PX:
        return None, bin_img

    x, y, w, h = cv2.boundingRect(cnt)
    return {"bbox": (x,y,w,h), "area": area}, bin_img

def predict_bad_prob(model, crop_bgr):
    img = cv2.resize(crop_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)

    x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)  # [0..255], Rescaling está en el modelo
    x = np.expand_dims(x, axis=0)
    return float(model.predict(x, verbose=0).ravel()[0])

# ------------------ Serial muy simple ------------------
class ArduinoSerial:
    def __init__(self):
        self.ser = None

    def list_ports(self):
        if list_ports is None:
            return []
        return [p.device for p in list_ports.comports()]

    def connect(self, port, baud=9600, timeout=0.5):
        if serial is None:
            raise RuntimeError("pyserial no está instalado.")
        self.close()
        self.ser = serial.Serial(port=port, baudrate=baud, timeout=timeout)
        time.sleep(1.8)
        try:
            self.ser.reset_input_buffer(); self.ser.reset_output_buffer()
        except Exception:
            pass
        try:
            self.ser.dtr = True
        except Exception:
            pass
        return True

    def close(self):
        try:
            if self.ser and self.ser.is_open:
                self.ser.close()
        except Exception:
            pass
        self.ser = None

    def send(self, data_str):
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(data_str.encode('ascii'))
                self.ser.flush()
                return True
            except Exception:
                return False
        return False

# ------------------ App Tkinter ------------------
class InferenceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Defect Detection - Live Inference")

        # Estado general (aún sin interfaz ni cámara)
        self.model = None
        self.cap = None
        self.x1, self.y1, self.x2, self.y2 = ROI
        self.fps = 0.0
        self.t_prev = time.time()
        self.show_bin = SHOW_BIN
        self.draw = DRAW

        # Arduino / estado
        self.arduino = ArduinoSerial()
        self.arduino_connected = False
        self.conveyor_running = False

        # Evento simple por presencia
        self.event_active = False
        self.missing_cnt = 0
        self.good_total = 0
        self.bad_total  = 0
        self.last_prob  = None  # para mostrar score

        # Turno y N° lote
        self.shift_var = tk.StringVar(value="Mañana")
        self.lot_no    = 1

        # Construir SPLASH primero
        self._build_splash()

        # handlers comunes
        self._after_id = None
        self.root.bind('<KeyPress>', self.on_key)

    # ---------- Splash ----------
    def _build_splash(self):
        self.splash = ttk.Frame(self.root, padding=24)
        self.splash.pack(fill=tk.BOTH, expand=True)

        # Logo (si existe)
        self.logo_imgtk = None
        if os.path.isfile(LOGO_FP):
            try:
                img = Image.open(LOGO_FP)
                # Escalar para que quepa bien (ancho aprox 300 px)
                w = 150
                ratio = w / float(img.width)
                h = int(img.height * ratio)
                img = img.resize((w, h), Image.LANCZOS)
                self.logo_imgtk = ImageTk.PhotoImage(img)
                ttk.Label(self.splash, image=self.logo_imgtk, anchor="center").pack(pady=(10,16))
            except Exception:
                pass

        # Frase centrada
        lbl = ttk.Label(
            self.splash,
            text=SPLASH_TEXT,
            anchor="center",
            justify="center",
            wraplength=620,
            font=("Segoe UI", 12, "bold")  # <-- sube el tamaño
        )
        lbl.pack(pady=(0,16))

        # Botón OK
        ttk.Button(self.splash, text="OK", command=self._enter_app).pack(pady=(0,10))

    def _enter_app(self):
        # Destruir splash y construir interfaz real
        try:
            self.splash.destroy()
        except Exception:
            pass

        # Cargar modelo/umbral/cámara ahora
        self.model = keras.models.load_model(MODEL_FP)
        try_load_threshold()
        self.cap = setup_camera(CAM_INDEX, USE_DIRECTSHOW)

        # UI principal
        self._build_ui()

        self.running = True
        self._tick()

    # ---------- UI principal ----------
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=6); top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Puerto COM:").pack(side=tk.LEFT)
        self.comb_ports = ttk.Combobox(top, width=16, state="readonly",
                                       postcommand=self._populate_ports)
        self.comb_ports.pack(side=tk.LEFT, padx=4)

        self.btn_connect = ttk.Button(top, text="Conectar", command=self.on_connect)
        self.btn_connect.pack(side=tk.LEFT, padx=2)

        self.btn_disconnect = ttk.Button(top, text="Desconectar", command=self.on_disconnect, state=tk.DISABLED)
        self.btn_disconnect.pack(side=tk.LEFT, padx=2)

        self.btn_toggle = ttk.Button(top, text="Iniciar (1)", command=self.toggle_conveyor, state=tk.DISABLED)
        self.btn_toggle.pack(side=tk.LEFT, padx=8)

        # Turno
        ttk.Label(top, text="Turno:").pack(side=tk.LEFT, padx=(8,2))
        self.combo_shift = ttk.Combobox(
            top, width=10, state="readonly",
            values=["Mañana", "Tarde"], textvariable=self.shift_var
        )
        self.combo_shift.pack(side=tk.LEFT)

        # Finalizar lote
        self.btn_finish = ttk.Button(top, text="Finalizar lote", command=self.on_finish_lot)
        self.btn_finish.pack(side=tk.LEFT, padx=8)

        # Lote y Umbral a la derecha
        self.lbl_lot = ttk.Label(top, text=self._lot_text())
        self.lbl_lot.pack(side=tk.RIGHT, padx=(0,12))

        self.lbl_status = ttk.Label(top, text=f"Umbral={PRED_THRESHOLD:.2f} | Sin puerto")
        self.lbl_status.pack(side=tk.RIGHT)

        # ----- Barra de contadores + SCORE -----
        counters = ttk.Frame(self.root, padding=(6,0)); counters.pack(side=tk.TOP, fill=tk.X)

        # ----- Panels de imagen -----
        mid = ttk.Frame(self.root, padding=6); mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.panel_frame = ttk.Label(mid); self.panel_frame.pack(side=tk.LEFT, padx=4, pady=4)
        self.panel_roi   = ttk.Label(mid); self.panel_roi.pack(side=tk.LEFT, padx=4, pady=4)
        self.panel_bin   = ttk.Label(mid); self.panel_bin.pack(side=tk.LEFT, padx=4, pady=4)

        footer = ttk.Frame(self.root, padding=6); footer.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(footer, text="[ / ] umbral   V overlay   Q salir").pack(side=tk.LEFT)

    # ---- helpers UI ----
    def _lot_text(self):
        return f"| Lote: {self.lot_no} | Turno: {self.shift_var.get()}"

    def _update_lot_label(self):
        self.lbl_lot.config(text=self._lot_text())

    # ---- Arduino ----
    def _populate_ports(self):
        ports = self.arduino.list_ports()
        current = self.comb_ports.get()
        self.comb_ports["values"] = ports
        if current not in ports:
            self.comb_ports.set("")

    def on_connect(self):
        port = self.comb_ports.get()
        if not port:
            messagebox.showwarning("Arduino", "Selecciona un puerto COM.")
            return
        try:
            self.arduino.connect(port)
            self.arduino_connected = True
            self.btn_toggle.config(state=tk.NORMAL)
            self.btn_connect.config(state=tk.DISABLED)
            self.btn_disconnect.config(state=tk.DISABLED if not self.arduino_connected else tk.NORMAL)
            self.lbl_status.config(text=f"Umbral={PRED_THRESHOLD:.2f} | Conectado a {port}")
        except Exception as e:
            messagebox.showerror("Arduino", f"No se pudo conectar a {port}:\n{e}")

    def on_disconnect(self):
        self.arduino.close()
        self.arduino_connected = False
        self.conveyor_running = False
        self.btn_toggle.config(text="Iniciar (1)", state=tk.DISABLED)
        self.btn_connect.config(state=tk.NORMAL)
        self.btn_disconnect.config(state=tk.DISABLED)
        self.lbl_status.config(text=f"Umbral={PRED_THRESHOLD:.2f} | Sin puerto")

    def toggle_conveyor(self):
        if not self.arduino_connected:
            messagebox.showwarning("Arduino", "Conéctate primero.")
            return
        if self.conveyor_running:
            if self.arduino.send('0'):
                self.conveyor_running = False
                self.btn_toggle.config(text="Iniciar (1)")
            else:
                messagebox.showerror("Arduino", "Error enviando '0'.")
        else:
            if self.arduino.send('1'):
                self.conveyor_running = True
                self.btn_toggle.config(text="Detener (0)")
            else:
                messagebox.showerror("Arduino", "Error enviando '1'.")

    # ---- Teclado ----
    def on_key(self, event):
        global PRED_THRESHOLD
        ch = event.keysym
        if ch in ('q', 'Q'):
            self._stop()
        elif ch in ('v', 'V'):
            self.draw = not self.draw
        elif ch == 'bracketleft':    # [
            PRED_THRESHOLD = max(0.01, PRED_THRESHOLD - 0.02)
        elif ch == 'bracketright':   # ]
            PRED_THRESHOLD = min(0.99, PRED_THRESHOLD + 0.02)
        self.lbl_status.config(text=f"Umbral={PRED_THRESHOLD:.2f} | " + ("Conectado" if self.arduino_connected else "Sin puerto"))

    # ---- Botón "Finalizar lote": crear Excel único y resetear contadores ----
    def on_finish_lot(self):
        turno = self.shift_var.get()                 # "Mañana" o "Tarde"
        lote  = int(self.lot_no)
        buenos, malos = int(self.good_total), int(self.bad_total)

        df = pd.DataFrame([{
            "numero_lote": lote,
            "Buenos": buenos,
            "Malos": malos,
            "Turno": turno
        }])

        fecha = datetime.now().strftime("%d%m%Y")
        safe_turno = "Manana" if turno.lower().startswith("ma") else "Tarde"
        fname = f"Lote{lote}_{safe_turno}_{fecha}.xlsx"
        save_dir = os.path.join(BASE_DIR, "reports")
        os.makedirs(save_dir, exist_ok=True)
        fp = os.path.join(save_dir, fname)

        df.to_excel(fp, index=False)
        messagebox.showinfo("Exportado", f"Lote {lote} exportado:\n{fp}")

        # Incrementa lote y reinicia contadores (NO reinicia lote salvo al cerrar programa)
        self.lot_no += 1
        self.good_total = 0
        self.bad_total  = 0
        self._update_lot_label()


    # ---- Loop principal ----
    def _tick(self):
        if not getattr(self, "running", False): 
            return
        ok, frame = self.cap.read()
        if ok:
            now = time.time()
            dt = now - self.t_prev
            if dt > 0: self.fps = 0.9*self.fps + 0.1*(1.0/dt)
            self.t_prev = now

            x1,y1,x2,y2 = self.x1, self.y1, self.x2, self.y2
            roi = frame[y1:y2, x1:x2].copy()
            meas, bin_img = process_roi(roi)

            if meas is not None:
                if not self.event_active:
                    prob_bad = predict_bad_prob(self.model, roi)
                    self.last_prob = prob_bad

                    verdict = "BAD" if prob_bad >= PRED_THRESHOLD else "GOOD"
                    if verdict == "BAD":
                        self.bad_total += 1
                        if self.arduino_connected:
                            self.arduino.send('0')
                            self.conveyor_running = False
                            self.btn_toggle.config(text="Iniciar (1)")
                    else:
                        self.good_total += 1
                    self.event_active = True
                    if self.draw:
                        cv2.putText(frame, f"{verdict} p_bad={prob_bad:.3f} fps={self.fps:4.1f}",
                                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                    (0,0,255) if verdict=="BAD" else (0,255,0), 2)
                self.missing_cnt = 0
                if self.draw:
                    x,y,w,h = meas["bbox"]
                    cv2.rectangle(roi, (x,y), (x+w,y+h), (0,255,255), 2)
            else:
                self.missing_cnt += 1
                if self.missing_cnt >= MISSING_TO_RESET:
                    self.event_active = False
                    self.missing_cnt = 0

            if self.draw:
                cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)

                score_txt = "-" if self.last_prob is None else f"{self.last_prob:.3f}"
    # Deja el contador donde estaba y antepone SCORE a la izquierda
                overlay_text = f"SCORE:{score_txt}   OK:{self.good_total} NG:{self.bad_total}"
                cv2.putText(
                    frame,
                    overlay_text,
                    (frame.shape[1] - 520, 30),   # un poco más a la izquierda para que quepa “SCORE”
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2
                )

            self._show_img(self.panel_frame, frame, 480)
            self._show_img(self.panel_roi, roi, 480)
            bin_vis = cv2.cvtColor(bin_img, cv2.COLOR_GRAY2BGR) if self.show_bin else np.zeros_like(roi)
            self._show_img(self.panel_bin, bin_vis, 480)

        self._after_id = self.root.after(1, self._tick)

    def _show_img(self, widget, img_bgr, max_w):
        h, w = img_bgr.shape[:2]
        scale = min(1.0, max_w / float(w))
        if scale != 1.0:
            img_bgr = cv2.resize(img_bgr, (int(w*scale), int(h*scale)))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(img_rgb)
        tk_img = ImageTk.PhotoImage(im)
        widget.configure(image=tk_img)
        widget.image = tk_img

    def _stop(self):
        self.running = False
        try:
            if self._after_id: self.root.after_cancel(self._after_id)
        except Exception:
            pass
        try:
            if self.cap: self.cap.release()
        except Exception:
            pass
        try:
            if self.arduino: self.arduino.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        self.root.destroy()

# ------------------ main ------------------
def main():
    root = tk.Tk()
    try:
        root.call("tk", "scaling", 1.25)  # HiDPI
    except Exception:
        pass
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    app = InferenceApp(root)
    root.protocol("WM_DELETE_WINDOW", getattr(app, "_stop", lambda: None))
    root.mainloop()

if __name__ == "__main__":
    main()
