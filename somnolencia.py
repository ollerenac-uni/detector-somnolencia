#!/usr/bin/env python3
"""Detector de somnolencia: si cierras los ojos demasiado tiempo, te avisa.

Correr en Windows:  .venv\\Scripts\\python somnolencia.py
Correr en Linux:    .venv/bin/python somnolencia.py
Salir:              tecla q o Esc sobre la ventana de video.

Pasos: imagen de la cámara -> MediaPipe ubica 478 puntos en la cara
       -> se mide qué tan abiertos están los ojos
       -> se cuenta cuánto tiempo llevan cerrados
       -> si pasan del límite, suena la alerta.
"""

import argparse
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# Modelo de MediaPipe que ubica los puntos de la cara.
MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"

ALERT_WORD = "despierta"
LANGUAGE = "es"  # idioma de la voz

# Números de los puntos de cada ojo según MediaPipe:
# (esquina, esquina, párpado de arriba, párpado de abajo).
EYES = [(33, 133, 159, 145), (362, 263, 386, 374)]

# Durante la calibración se mide la apertura normal de tus ojos.
# Después, "cerrado" significa menos de esta fracción de esa apertura.
# En una prueba real, ojos abiertos midieron 0,24 a 0,30 y un parpadeo
# bajó a 0,10-0,15; con 0,6 el límite queda entre los dos grupos.
CLOSED_FRACTION = 0.6
CALIBRATION_SECONDS = 2.0
REPEAT_ALERT_SECONDS = 2.0  # cada cuánto repite la alerta mientras sigues con los ojos cerrados


def eye_opening(lm, width, height):
    """Devuelve qué tan abiertos están los ojos: alto del ojo dividido por su ancho.

    Con los ojos abiertos da cerca de 0,3; cerrados, cerca de 0,1.
    Al dividir por el ancho, el resultado no cambia si te acercas o te alejas.
    """
    def dist(a, b):
        return math.dist((lm[a].x * width, lm[a].y * height),
                         (lm[b].x * width, lm[b].y * height))

    ratios = [dist(up, down) / dist(c1, c2) for c1, c2, up, down in EYES]
    return sum(ratios) / len(ratios)


class Watcher:
    """Decide el estado a partir de la apertura de los ojos y del tiempo.

    Estados: "sin rostro", "calibrando", "despierto", "ojos cerrados", "alerta".
    """

    def __init__(self, limit, threshold=None):
        self.limit = limit            # segundos con ojos cerrados antes de alertar
        self.threshold = threshold    # apertura por debajo de la cual el ojo está cerrado
        self.samples = []
        self.calibration_start = None
        self.closed_since = None
        self.blinks = 0

    def closed_time(self, now):
        return 0.0 if self.closed_since is None else now - self.closed_since

    def update(self, opening, now):
        """Recibe la apertura (o None si no hay cara) y devuelve el estado."""
        if opening is None:
            self.closed_since = None
            return "sin rostro"

        if self.threshold is None:
            # Calibración: se junta la apertura normal durante unos segundos.
            if self.calibration_start is None:
                self.calibration_start = now
            self.samples.append(opening)
            if now - self.calibration_start < CALIBRATION_SECONDS:
                return "calibrando"
            self.threshold = CLOSED_FRACTION * statistics.median(self.samples)

        if opening >= self.threshold:
            # Ojos abiertos. Si estuvieron cerrados poco tiempo, fue un parpadeo.
            if self.closed_since is not None and now - self.closed_since < self.limit:
                self.blinks += 1
            self.closed_since = None
            return "despierto"

        if self.closed_since is None:
            self.closed_since = now
        if now - self.closed_since >= self.limit:
            return "alerta"
        return "ojos cerrados"


# Windows: usa la voz que ya trae el sistema, eligiendo una en español si existe.
_POWERSHELL_SPEAK = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$v = $s.GetInstalledVoices() | Where-Object "
    "{{ $_.Enabled -and $_.VoiceInfo.Culture.Name -like '{lang}*' }} "
    "| Select-Object -First 1; "
    "if ($v) {{ $s.SelectVoice($v.VoiceInfo.Name) }}; "
    "$s.Speak('{word}')"
)


class Speaker:
    """Dice palabras con la voz del sistema, sin detener el video."""

    def __init__(self, language=LANGUAGE, enabled=True):
        self.language = language
        self.program = None
        self.running = None
        if not enabled:
            return
        if sys.platform == "win32":
            name = "powershell"
        elif sys.platform == "darwin":
            name = "say"
        else:
            name = "spd-say"
        self.program = shutil.which(name)
        if not self.program:
            print(f"No se encontró '{name}': la alerta se mostrará sin voz.")

    def _command(self, word):
        if sys.platform == "win32":
            # Un apóstrofo dentro del texto cortaría el comando: se duplica.
            safe = word.replace("'", "''")
            script = _POWERSHELL_SPEAK.format(lang=self.language, word=safe)
            return [self.program, "-NoProfile", "-Command", script]
        if sys.platform == "darwin":
            return [self.program, word]
        return [self.program, "-w", "-l", self.language, word]

    def say(self, word):
        print(f"-> {word}", flush=True)
        if not self.program:
            return
        if self.running is not None and self.running.poll() is None:
            return  # todavía está hablando: no se encima
        self.running = subprocess.Popen(
            self._command(word),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # En Windows evita que parpadee una ventana negra.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


# Brillo medio (0 a 255) por debajo del cual la imagen se considera negra.
DARK_LEVEL = 8

DARK_HELP = """
La imagen de la cámara sale negra. Revisa, en este orden:
  1. Que ningún otro programa esté usando la cámara. Cierra los otros
     experimentos, Zoom, Meet, Teams y la app Cámara de Windows.
  2. La tapa o el interruptor de privacidad de la cámara.
  3. Si tu computadora tiene dos cámaras, prueba la otra agregando
     --camera 1 al comando (por ejemplo: correr --camera 1).
"""


def _gives_image(cap):
    """Lee unas pocas imágenes y dice si alguna no es negra.

    Las primeras imágenes de una cámara suelen salir oscuras mientras
    ajusta la luz, por eso se le da hasta un segundo.
    """
    for _ in range(25):
        ok, frame = cap.read()
        if ok and frame.mean() > DARK_LEVEL:
            return True
    return False


def open_camera(index, method="auto"):
    """Abre la cámara probando los métodos de cada sistema.

    En Windows hay dos métodos (DirectShow y Media Foundation). Con
    algunas cámaras uno de los dos entrega una imagen negra, así que se
    prueba el primero y, si sale negro o no abre, se pasa al segundo.
    Solo un programa puede usar la cámara a la vez.
    """
    if sys.platform == "win32":
        backends = {"dshow": [cv2.CAP_DSHOW], "msmf": [cv2.CAP_MSMF]}.get(
            method, [cv2.CAP_DSHOW, cv2.CAP_MSMF])
    elif sys.platform.startswith("linux"):
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    opened_dark = None
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # por si otra app dejó el foco fijo
        if _gives_image(cap):
            return cap
        # Abrió pero se ve negro: se suelta para poder probar el otro método.
        cap.release()
        if opened_dark is None:
            opened_dark = backend

    if opened_dark is None:
        return cv2.VideoCapture()  # ningún método abrió la cámara
    # Todos se ven negros. Puede ser un cuarto oscuro: se sigue, con aviso.
    print(DARK_HELP, flush=True)
    cap = cv2.VideoCapture(index, opened_dark)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


# Los textos en pantalla van sin tildes porque OpenCV no las dibuja.
SCREEN_TEXT = {
    "sin rostro": ("Sin rostro", (160, 160, 160)),
    "calibrando": ("Calibrando: mira la camara", (0, 200, 255)),
    "despierto": ("Despierto", (0, 200, 0)),
    "ojos cerrados": ("Ojos cerrados", (0, 200, 255)),
    "alerta": ("ALERTA", (0, 0, 255)),
}


def draw(frame, lm, state, watcher, opening, now):
    h, w = frame.shape[:2]
    text, color = SCREEN_TEXT[state]
    if lm is not None:
        for c1, c2, up, down in EYES:
            pts = {i: (int(lm[i].x * w), int(lm[i].y * h)) for i in (c1, c2, up, down)}
            cv2.line(frame, pts[c1], pts[c2], (255, 200, 0), 1)
            cv2.line(frame, pts[up], pts[down], color, 2)
            for p in pts.values():
                cv2.circle(frame, p, 3, (0, 0, 255), -1)
    if state == "ojos cerrados":
        text = f"{text} {watcher.closed_time(now):.1f} s"
    if state == "alerta":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 16)
    cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    info = f"Parpadeos: {watcher.blinks}"
    if opening is not None:
        info += f"   Apertura: {opening:.2f}"
    if watcher.threshold is not None:
        info += f"   Limite: {watcher.threshold:.2f}"
    cv2.putText(frame, info, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", type=int, default=0,
                    help="número de cámara (0 es la principal)")
    ap.add_argument("--metodo", choices=["auto", "dshow", "msmf"], default="auto",
                    help="método de captura en Windows; probar_camara.bat dice cuál conviene")
    ap.add_argument("--segundos", type=float, default=1.5,
                    help="segundos con los ojos cerrados antes de la alerta")
    ap.add_argument("--umbral", type=float, default=None,
                    help="apertura fija para considerar el ojo cerrado (sin calibrar)")
    ap.add_argument("--no-window", action="store_true",
                    help="correr sin la ventana de video")
    ap.add_argument("--mute", action="store_true",
                    help="mostrar la alerta sin voz")
    ap.add_argument("--seconds", type=float, default=0,
                    help="detenerse solo después de estos segundos (0 = no detenerse)")
    args = ap.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"Falta el archivo del modelo: {MODEL_PATH}")

    cap = open_camera(args.camera, args.metodo)
    if not cap.isOpened():
        raise SystemExit(
            f"No se pudo abrir la cámara {args.camera}. Solo un programa puede usarla a la vez: "
            "cierra los otros experimentos, Zoom, Meet o Teams y vuelve a intentar."
        )

    options = vision.FaceLandmarkerOptions(
        # El modelo se lee aquí y se entrega ya cargado. Si se diera solo la
        # ruta, en Windows falla cuando la carpeta tiene tildes o ñ.
        base_options=BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    speaker = Speaker(enabled=not args.mute)
    watcher = Watcher(args.segundos, args.umbral)
    start = time.monotonic()
    last_alert = None
    last_state = None
    frames = 0
    stamp = -1

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("La cámara dejó de enviar imágenes.")
                break
            frames += 1
            now = time.monotonic()

            frame = cv2.flip(frame, 1)  # como un espejo, se siente más natural
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # MediaPipe exige que cada imagen tenga un tiempo mayor que la
            # anterior. En Windows el reloj avanza a saltos y dos imágenes
            # seguidas pueden marcar lo mismo, así que se suma al menos 1.
            stamp = max(stamp + 1, int((now - start) * 1000))
            result = landmarker.detect_for_video(image, stamp)

            lm = result.face_landmarks[0] if result.face_landmarks else None
            opening = None
            if lm is not None:
                opening = eye_opening(lm, frame.shape[1], frame.shape[0])
            state = watcher.update(opening, now)

            if state != last_state:
                print(f"[{now - start:5.1f} s] {state}", flush=True)
                last_state = state
            if state == "alerta":
                # Avisa al entrar en alerta y lo repite mientras sigan cerrados.
                if last_alert is None or now - last_alert >= REPEAT_ALERT_SECONDS:
                    speaker.say(ALERT_WORD)
                    last_alert = now
            else:
                last_alert = None

            if not args.no_window:
                if frame.mean() <= DARK_LEVEL:
                    # Sin tildes: OpenCV no las dibuja.
                    cv2.putText(frame, "Imagen negra: otra app usa la camara?", (12, frame.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                draw(frame, lm, state, watcher, opening, now)
                cv2.imshow("Detector de somnolencia (q para salir)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if args.seconds and now - start >= args.seconds:
                break

    elapsed = time.monotonic() - start
    cap.release()
    cv2.destroyAllWindows()
    print(f"{frames} imágenes en {elapsed:.1f} s ({frames / max(elapsed, 1e-6):.1f} por segundo), "
          f"{watcher.blinks} parpadeos")


if __name__ == "__main__":
    main()
