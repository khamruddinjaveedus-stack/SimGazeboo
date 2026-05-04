"""Sim Golazo — Production Demo (single window, full architecture).

One PyQt5 window with three live panels:
  * Gesture Recognition  — webcam feed + MediaPipe 21-point hand skeleton
                           + trained MobileNetV2 CNN classifier
  * Voice Command Console — Google STT + fuzzy vocab matching + listening LED
  * 3D Simulation         — embedded pyqtgraph-OpenGL view of a soccer field
                           driven by PyBullet physics (DIRECT mode, no popup)

Architecture mirrors the Phase 2 report:
  Webcam ─→ Gesture (CNN + MediaPipe)  ┐
                                       ├─→ Fusion ─→ Decision ─→ Controller ─→ Simulation
  Mic    ─→ Voice (Google STT + fuzzy) ┘                                              │
                                                                                       │
                                       GUI subscribes to all stages   ←────────────────┘

Voice commands: shoot, pass, defend, run, left, right, up, down, track, stop
Gestures (CNN classes): closed_fist→DEFEND, open_palm→PASS, point_left,
  point_right, thumb_up→SHOOT
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Quiet TensorFlow before importing
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from PyQt5 import QtCore, QtGui, QtWidgets

# Optional imports — degrade gracefully
try:
    import mediapipe as mp
    _HAS_MP = True
except ImportError:
    _HAS_MP = False

try:
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    _HAS_TF = True
except ImportError:
    _HAS_TF = False

try:
    import speech_recognition as sr
    _HAS_SR = True
except ImportError:
    _HAS_SR = False

try:
    import pybullet as p
    import pybullet_data
    _HAS_PB = True
except ImportError:
    _HAS_PB = False

try:
    import pyqtgraph.opengl as gl
    from pyqtgraph.Qt import QtGui as PgQtGui
    _HAS_PQG = True
except ImportError:
    _HAS_PQG = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

WINDOW_W, WINDOW_H = 1400, 900
WEBCAM_W, WEBCAM_H = 480, 360

GESTURE_TO_COMMAND = {
    # MediaPipe pre-trained gesture recognizer class names → game commands
    "Closed_Fist":  "DEFEND",
    "Open_Palm":    "PASS",
    "Pointing_Up":  "MOVE_UP",
    "Thumb_Up":     "SHOOT",
    "Thumb_Down":   "MOVE_DOWN",
    "Victory":      "RUN",
    "ILoveYou":     "TRACK",
    # Custom geometric overrides for sideways pointing
    "Point_Left":   "MOVE_LEFT",
    "Point_Right":  "MOVE_RIGHT",
}

VOICE_VOCAB = {
    "shoot": "SHOOT", "kick": "SHOOT", "score": "SHOOT",
    "pass": "PASS", "pass it": "PASS",
    "defend": "DEFEND", "defense": "DEFEND", "block": "DEFEND",
    "run": "RUN", "sprint": "RUN", "go": "RUN",
    "left": "MOVE_LEFT", "go left": "MOVE_LEFT", "move left": "MOVE_LEFT",
    "right": "MOVE_RIGHT", "go right": "MOVE_RIGHT", "move right": "MOVE_RIGHT",
    "up": "MOVE_UP", "forward": "MOVE_UP",
    "down": "MOVE_DOWN", "back": "MOVE_DOWN",
    "track": "TRACK", "follow": "TRACK",
    "stop": "STOP", "halt": "STOP",
}

# MediaPipe hand skeleton edges (21 landmarks)
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("simgolazo")


# ---------------------------------------------------------------------------
# Common types
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    command: str
    confidence: float
    source: str          # "gesture" | "voice"
    timestamp: float = field(default_factory=time.time)
    raw: str = ""


@dataclass
class FusedCommand:
    command: str
    confidence: float
    sources: list[str]
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Fusion module (same as Phase 2 architecture)
# ---------------------------------------------------------------------------

class FusionModule:
    """Confidence-weighted, temporal-window fusion."""
    WINDOW_S = 0.5
    AGREEMENT_BONUS = 0.05
    CONFLICT_PENALTY = 0.10
    COOLDOWN_S = 0.4

    def __init__(self) -> None:
        self._buffer: deque[Detection] = deque(maxlen=16)
        self._last_emit_t = 0.0
        self._last_cmd: Optional[str] = None

    def push(self, det: Optional[Detection]) -> None:
        if det is None:
            return
        self._buffer.append(det)

    def step(self) -> Optional[FusedCommand]:
        now = time.time()
        if now - self._last_emit_t < self.COOLDOWN_S:
            return None

        recent = [d for d in self._buffer if now - d.timestamp <= self.WINDOW_S]
        if not recent:
            return None

        scores: dict[str, float] = {}
        contribs: dict[str, set[str]] = {}
        for d in recent:
            scores[d.command] = scores.get(d.command, 0.0) + d.confidence
            contribs.setdefault(d.command, set()).add(d.source)

        cmd, score = max(scores.items(), key=lambda kv: kv[1])
        n = sum(1 for d in recent if d.command == cmd)
        conf = score / max(n, 1)
        srcs = contribs[cmd]

        if len(srcs) >= 2:
            conf = min(1.0, conf + self.AGREEMENT_BONUS)
        elif len({d.command for d in recent}) > 1:
            conf = max(0.0, conf - self.CONFLICT_PENALTY)

        if cmd == self._last_cmd and now - self._last_emit_t < 1.0:
            return None
        self._last_emit_t = now
        self._last_cmd = cmd

        return FusedCommand(command=cmd, confidence=conf,
                            sources=sorted(srcs), timestamp=now)


# ---------------------------------------------------------------------------
# Gesture worker — webcam + MediaPipe + CNN
# ---------------------------------------------------------------------------

class GestureWorker(QtCore.QThread):
    """Captures webcam frames, runs MediaPipe Gesture Recognizer (pretrained).

    Uses Google's tasks-vision GestureRecognizer model — a hand-landmark
    detector + a 7-class gesture classifier trained on a large dataset.
    Far more robust than a small custom CNN. Recognizes:
      Closed_Fist, Open_Palm, Pointing_Up, Thumb_Up, Thumb_Down, Victory, ILoveYou
    """
    frame_ready = QtCore.pyqtSignal(object)
    detection = QtCore.pyqtSignal(object)
    status = QtCore.pyqtSignal(str)

    VOTE_LEN = 5
    MIN_CONFIDENCE = 0.55       # recognizer is well-calibrated; 0.55 is solid

    MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                 "gesture_recognizer/gesture_recognizer/float16/1/"
                 "gesture_recognizer.task")
    MODEL_PATH = Path("models/gesture_recognizer.task")

    def __init__(self, model_path: Path = None) -> None:
        super().__init__()
        # model_path arg is kept for backwards compat but unused now
        self._stop = threading.Event()
        self._cap: Optional[cv2.VideoCapture] = None
        self._recognizer = None
        self._vote: deque[str] = deque(maxlen=self.VOTE_LEN)
        self._last_emit_t = 0.0
        self.last_label = "—"
        self.last_conf = 0.0
        self.last_landmarks: Optional[list[tuple[int, int]]] = None
        self.hand_norm_xy: Optional[tuple[float, float]] = None

    def stop(self) -> None:
        self._stop.set()

    def _ensure_model(self) -> bool:
        """Download MediaPipe gesture recognizer task file if missing."""
        if self.MODEL_PATH.exists():
            return True
        self.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            import urllib.request
            log.info("Downloading MediaPipe gesture model (~8 MB)…")
            self.status.emit("Downloading gesture model…")
            urllib.request.urlretrieve(self.MODEL_URL, str(self.MODEL_PATH))
            log.info("Saved to %s", self.MODEL_PATH)
            return True
        except Exception as e:
            log.error("Failed to download model: %s", e)
            self.status.emit(f"Model download failed: {e}")
            return False

    def run(self) -> None:
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            self.status.emit("Webcam unavailable")
            return
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM_W)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_H)

        if not _HAS_MP:
            self.status.emit("MediaPipe not installed")
            return

        if not self._ensure_model():
            self.status.emit("Gesture model unavailable")
            return

        # Build MediaPipe Tasks GestureRecognizer in VIDEO mode
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision as mp_vision
            base_opts = mp_tasks.BaseOptions(model_asset_path=str(self.MODEL_PATH))
            opts = mp_vision.GestureRecognizerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._recognizer = mp_vision.GestureRecognizer.create_from_options(opts)
            log.info("MediaPipe GestureRecognizer (pretrained) initialised")
            self.status.emit("Gesture recognizer ready (MediaPipe pretrained)")
        except Exception as e:
            log.error("Could not init recognizer: %s", e)
            self.status.emit(f"Recognizer init failed: {e}")
            return

        t0 = time.time()
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            frame = cv2.flip(frame, 1)
            ts_ms = int((time.time() - t0) * 1000)
            display = self._process(frame, ts_ms)
            self.frame_ready.emit(display)

        if self._cap is not None: self._cap.release()
        try:
            if self._recognizer is not None: self._recognizer.close()
        except Exception:
            pass

    def _process(self, frame: np.ndarray, ts_ms: int) -> np.ndarray:
        import mediapipe as _mp
        h, w = frame.shape[:2]
        display = frame.copy()

        # Build mediapipe Image (RGB)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self._recognizer.recognize_for_video(mp_image, ts_ms)
        except Exception as e:
            log.debug("recognize err: %s", e)
            return display

        pts = []
        if result.hand_landmarks:
            for lm in result.hand_landmarks[0]:
                pts.append((int(lm.x * w), int(lm.y * h)))
            self.last_landmarks = pts
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            self.hand_norm_xy = (cx / w, cy / h)
            self._hand_lost_emitted = False    # hand is back, reset flag
        else:
            self.last_landmarks = None
            self.hand_norm_xy = None
            # Clear vote buffer so stale detections don't fire when hand returns
            self._vote.clear()
            # Emit a STOP detection if we just lost the hand and were tracking
            if not getattr(self, "_hand_lost_emitted", False):
                self._hand_lost_emitted = True
                self.detection.emit(Detection(
                    command="STOP", confidence=0.9,
                    source="gesture_lost", raw="hand_out_of_frame",
                ))
            self.last_label = "—"
            self.last_conf = 0.0

        # Draw the futuristic skeleton overlay (same as before)
        self._draw_skeleton(display, pts)

        # Get gesture classification
        label = "—"
        conf = 0.0
        if result.gestures and result.gestures[0]:
            top = result.gestures[0][0]
            if top.category_name and top.category_name != "None":
                label = top.category_name
                conf = float(top.score)

        # ---- Geometric override: detect POINT_LEFT / POINT_RIGHT ----
        # MediaPipe's Pointing_Up only triggers for upward-pointing index.
        # We extend it: detect when the index finger is extended sideways and
        # the other fingers are curled (classic "pointing" hand shape).
        if pts and len(pts) == 21:
            # Helper: is a finger "extended"? Tip should be much farther from
            # the wrist than its MCP base joint.
            wrist = pts[0]
            def dist(a, b):
                return math.hypot(a[0] - b[0], a[1] - b[1])

            # Index finger: 5=MCP, 6=PIP, 8=TIP
            index_extended = (
                dist(pts[8], wrist) > dist(pts[5], wrist) * 1.4
            )
            # Other fingers — curled means TIP is roughly close to MCP.
            middle_curled = dist(pts[12], wrist) < dist(pts[9], wrist) * 1.3
            ring_curled   = dist(pts[16], wrist) < dist(pts[13], wrist) * 1.3
            pinky_curled  = dist(pts[20], wrist) < dist(pts[17], wrist) * 1.3
            others_curled = sum([middle_curled, ring_curled, pinky_curled]) >= 2

            # Direction of the index finger (from MCP=5 to tip=8)
            dx = pts[8][0] - pts[5][0]
            dy = pts[8][1] - pts[5][1]
            length = math.hypot(dx, dy)
            mostly_horizontal = length > 25 and abs(dx) > abs(dy) * 1.3

            if index_extended and others_curled and mostly_horizontal:
                if dx < 0:
                    label = "Point_Left"
                    conf = 0.88
                else:
                    label = "Point_Right"
                    conf = 0.88

        self.last_label = label
        self.last_conf = conf

        if pts and label != "—":
            xs, ys = zip(*pts)
            pad = 30
            x = max(0, min(xs) - pad)
            y = max(0, min(ys) - pad)
            bw = min(w, max(xs) + pad) - x
            bh = min(h, max(ys) + pad) - y
            self._draw_hud(display, x, y, bw, bh, label, conf, w)

            # Emit detections (with vote stabilisation)
            if conf >= self.MIN_CONFIDENCE:
                self._vote.append(label)
                if len(self._vote) == self.VOTE_LEN:
                    vals = list(self._vote)
                    majority = max(set(vals), key=vals.count)
                    if vals.count(majority) >= 4:
                        now = time.time()
                        if now - self._last_emit_t > 1.0:
                            cmd = GESTURE_TO_COMMAND.get(majority)
                            if cmd:
                                log.info("GESTURE %s -> %s (conf=%.2f)",
                                         majority, cmd, conf)
                                self.detection.emit(Detection(
                                    command=cmd, confidence=conf,
                                    source="gesture", raw=majority,
                                ))
                                self._last_emit_t = now

        return display

    @staticmethod
    def _draw_skeleton(display: np.ndarray, pts: list) -> None:
        if not pts: return
        CYAN_GLOW = (255, 255, 80)
        CYAN_BRIGHT = (255, 220, 50)
        MAGENTA = (180, 50, 240)
        for a, b in HAND_EDGES:
            cv2.line(display, pts[a], pts[b], CYAN_GLOW, 6, cv2.LINE_AA)
        for a, b in HAND_EDGES:
            cv2.line(display, pts[a], pts[b], CYAN_BRIGHT, 2, cv2.LINE_AA)
        for i, (px, py) in enumerate(pts):
            is_tip = i in (4, 8, 12, 16, 20)
            is_palm = i in (0, 5, 9, 13, 17)
            if is_tip:
                cv2.circle(display, (px, py), 9, MAGENTA, 1, cv2.LINE_AA)
                cv2.circle(display, (px, py), 5, MAGENTA, -1, cv2.LINE_AA)
                cv2.circle(display, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)
            elif is_palm:
                cv2.circle(display, (px, py), 6, CYAN_BRIGHT, -1, cv2.LINE_AA)
                cv2.circle(display, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(display, (px, py), 4, CYAN_BRIGHT, -1, cv2.LINE_AA)

    @staticmethod
    def _draw_hud(display: np.ndarray, x: int, y: int,
                  bw: int, bh: int, label: str, conf: float, w: int) -> None:
        CYAN = (255, 220, 50)
        DARK = (15, 15, 25)
        # Bracket-corner targeting reticle
        L = 18; t = 2
        cv2.line(display, (x, y), (x + L, y), CYAN, t, cv2.LINE_AA)
        cv2.line(display, (x, y), (x, y + L), CYAN, t, cv2.LINE_AA)
        cv2.line(display, (x + bw, y), (x + bw - L, y), CYAN, t, cv2.LINE_AA)
        cv2.line(display, (x + bw, y), (x + bw, y + L), CYAN, t, cv2.LINE_AA)
        cv2.line(display, (x, y + bh), (x + L, y + bh), CYAN, t, cv2.LINE_AA)
        cv2.line(display, (x, y + bh), (x, y + bh - L), CYAN, t, cv2.LINE_AA)
        cv2.line(display, (x + bw, y + bh), (x + bw - L, y + bh),
                 CYAN, t, cv2.LINE_AA)
        cv2.line(display, (x + bw, y + bh), (x + bw, y + bh - L),
                 CYAN, t, cv2.LINE_AA)
        # HUD panel — show ACTION first (big), gesture name underneath (small)
        action = GESTURE_TO_COMMAND.get(label, "—")
        if action and action != "—":
            pretty = action.replace("_", " ")     # e.g. "MOVE LEFT"
            sub_label = label.replace("_", " ").upper()    # e.g. "OPEN PALM"
        else:
            pretty = label.replace("_", " ").upper()
            sub_label = ""
        panel_h = 64
        panel_y = max(0, y - panel_h - 6)
        panel_x = x
        panel_w = max(bw, 240)
        overlay = display.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      DARK, -1)
        cv2.addWeighted(overlay, 0.78, display, 0.22, 0, display)
        cv2.rectangle(display, (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      CYAN, 1, cv2.LINE_AA)
        cv2.rectangle(display, (panel_x, panel_y),
                      (panel_x + 4, panel_y + panel_h),
                      CYAN, -1)
        # ACTION label (big, white)
        cv2.putText(display, pretty,
                    (panel_x + 14, panel_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    (255, 255, 255), 2, cv2.LINE_AA)
        # Gesture name (small, dim, underneath)
        if sub_label:
            cv2.putText(display, f"({sub_label})",
                        (panel_x + 14, panel_y + 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (140, 170, 200), 1, cv2.LINE_AA)
        # CONFIDENCE label
        cv2.putText(display, "CONFIDENCE",
                    (panel_x + 14, panel_y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (180, 200, 220), 1, cv2.LINE_AA)
        bar_x = panel_x + 14
        bar_y = panel_y + 56
        bar_w = panel_w - 70
        bar_h = 5
        cv2.rectangle(display, (bar_x, bar_y),
                      (bar_x + bar_w, bar_y + bar_h),
                      (40, 50, 70), -1)
        fill = int(bar_w * conf)
        cv2.rectangle(display, (bar_x, bar_y),
                      (bar_x + fill, bar_y + bar_h),
                      CYAN, -1)
        cv2.putText(display, f"{conf*100:5.1f}%",
                    (bar_x + bar_w + 6, bar_y + bar_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (255, 255, 255), 1, cv2.LINE_AA)
        # Timecode HUD
        tc = time.strftime("%H:%M:%S")
        cv2.putText(display, f"REC {tc}",
                    (w - 110, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    CYAN, 1, cv2.LINE_AA)



# ---------------------------------------------------------------------------
# Voice worker
# ---------------------------------------------------------------------------

class _RecognizerSilent(Exception):
    """Raised when Google STT returned no transcription."""

class VoiceWorker(QtCore.QThread):
    detection = QtCore.pyqtSignal(object)
    listening_changed = QtCore.pyqtSignal(bool)
    transcription = QtCore.pyqtSignal(str)
    matched = QtCore.pyqtSignal(str, float)

    def __init__(self) -> None:
        super().__init__()
        self._stop = threading.Event()
        self._rec = sr.Recognizer() if _HAS_SR else None
        self._mic = None

    def stop(self) -> None: self._stop.set()

    def run(self) -> None:
        if self._rec is None:
            return
        try:
            self._mic = sr.Microphone()
            with self._mic as src:
                self._rec.adjust_for_ambient_noise(src, duration=0.5)
            # Lower the energy threshold so quieter speech still triggers
            self._rec.energy_threshold = max(self._rec.energy_threshold, 200)
            self._rec.dynamic_energy_threshold = True
            self._rec.pause_threshold = 0.6
            log.info("VOICE: mic ready (energy_threshold=%.0f)",
                     self._rec.energy_threshold)
        except Exception as e:
            log.warning("Mic init failed: %s", e)
            return

        while not self._stop.is_set():
            try:
                self.listening_changed.emit(True)
                log.debug("VOICE: listening...")
                with self._mic as src:
                    audio = self._rec.listen(src, phrase_time_limit=3, timeout=4)
                self.listening_changed.emit(False)
                log.info("VOICE: captured audio, sending to Google STT...")
                try:
                    text = self._recognize_via_google_http(audio).lower().strip()
                except _RecognizerSilent:
                    log.info("VOICE: Google couldn't transcribe (unclear audio)")
                    continue
                except Exception as e:
                    log.warning("VOICE: STT error: %s", e)
                    continue
                log.info("VOICE: heard %r", text)
                self.transcription.emit(text)
                cmd, conf = self._match(text)
                if cmd is not None:
                    log.info("VOICE: matched %r -> %s (conf=%.2f)", text, cmd, conf)
                    self.matched.emit(cmd, conf)
                    self.detection.emit(Detection(
                        command=cmd, confidence=conf, source="voice", raw=text,
                    ))
                else:
                    log.info("VOICE: no match for %r", text)
            except sr.WaitTimeoutError:
                self.listening_changed.emit(False)
                continue
            except Exception as e:
                self.listening_changed.emit(False)
                log.debug("listen err: %s", e)
                time.sleep(0.3)

    @staticmethod
    def _recognize_via_google_http(audio_data) -> str:
        """Custom Google STT call that uses `soundfile` for FLAC encoding,
        bypassing the broken bundled flac-mac binary on Apple Silicon."""
        import io
        import json as _json
        import urllib.parse
        import urllib.request
        import soundfile as _sf
        import numpy as _np

        # Convert raw PCM (audio_data.frame_data) to FLAC bytes via soundfile
        sample_rate = audio_data.sample_rate
        sample_width = audio_data.sample_width  # bytes per sample
        # int16 = 2 bytes/sample, int32 = 4 etc. We typically have int16.
        if sample_width == 2:
            arr = _np.frombuffer(audio_data.frame_data, dtype=_np.int16)
        elif sample_width == 4:
            arr = _np.frombuffer(audio_data.frame_data, dtype=_np.int32)
        else:
            arr = _np.frombuffer(audio_data.frame_data, dtype=_np.uint8)
        flac_buf = io.BytesIO()
        _sf.write(flac_buf, arr, sample_rate, format="FLAC")
        flac_bytes = flac_buf.getvalue()

        # POST to Google's free recognition endpoint
        url = ("http://www.google.com/speech-api/v2/recognize?"
               + urllib.parse.urlencode({
                   "client": "chromium",
                   "lang": "en-US",
                   "key": "AIzaSyBOti4mM-6x9WDnZIjIeyEU21OpBXqWBgw",
               }))
        req = urllib.request.Request(
            url,
            data=flac_bytes,
            headers={"Content-Type": f"audio/x-flac; rate={sample_rate}"},
        )
        try:
            response = urllib.request.urlopen(req, timeout=8)
            response_text = response.read().decode("utf-8")
        except Exception as e:
            raise RuntimeError(f"Google STT HTTP error: {e}") from e

        # Response is one JSON object per line
        actual = None
        for line in response_text.split("\n"):
            if not line: continue
            try:
                obj = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if "result" in obj and obj["result"]:
                hyps = obj["result"][0].get("alternative", [])
                if hyps:
                    actual = hyps[0].get("transcript", "")
                    break
        if not actual:
            raise _RecognizerSilent()
        return actual

    @staticmethod
    def _match(text: str) -> tuple[Optional[str], float]:
        # 1) Exact substring match
        for phrase, cmd in VOICE_VOCAB.items():
            if phrase in text:
                return cmd, 0.95
        # 2) Fuzzy match against each phrase, accept >=70%
        try:
            from fuzzywuzzy import process, fuzz
            best = process.extractOne(text, list(VOICE_VOCAB.keys()),
                                      scorer=fuzz.partial_ratio)
            if best and best[1] >= 70:
                return VOICE_VOCAB[best[0]], best[1] / 100.0
        except Exception:
            pass
        # 3) Word-by-word check (handles "a shoot" or "okay shoot")
        words = text.split()
        for w in words:
            for phrase, cmd in VOICE_VOCAB.items():
                if phrase == w:
                    return cmd, 0.85
        return None, 0.0


# ---------------------------------------------------------------------------
# 3D simulation — PyBullet DIRECT + render via pyqtgraph OpenGL
# ---------------------------------------------------------------------------

@dataclass
class SimRobot:
    x: float
    y: float
    color: tuple
    label: str
    role: str = "midfielder"
    home_x: float = 0.0
    home_y: float = 0.0
    body_id: int = -1


class Simulation:
    """Headless PyBullet physics + state for blue/red robots and a ball."""
    FIELD_L = 10.0   # length (x axis), -5..+5
    FIELD_W = 6.0    # width (y axis), -3..+3
    BALL_R = 0.11
    ROBOT_R = 0.20
    ROBOT_H = 0.5

    USER_SPEED = 2.6
    USER_ACCEL = 18.0

    # Opponents — much friendlier so the demo flows nicely.
    AI_SPEED = 0.9                    # was 1.4
    AI_KICK_RANGE = 0.32
    AI_KICK_FORCE = 4.0               # was 6.0
    AI_KICK_COOLDOWN = 4.0            # was 2.5
    AI_AIM_JITTER = 1.6               # wider miss range so they don't always score

    # Teammates — supportive but stay out of user's way.
    TEAM_SPEED = 1.0                  # was 1.7
    TEAM_KICK_RANGE = 0.30
    TEAM_KICK_FORCE = 5.0             # was 7.0
    TEAM_KICK_COOLDOWN = 3.5          # was 2.0
    TEAM_CHASE_RADIUS = 1.8           # smaller — they stay back unless ball is REALLY close

    # Collision-avoidance "personal space" between any two robots.
    PERSONAL_SPACE = 0.55             # ~2.5x robot radius

    # Anti-corner-camping: if the ball stays near a wall too long, nudge it.
    CORNER_RESCUE_AFTER_S = 1.5

    def __init__(self) -> None:
        self.client = -1
        self.ball_id = -1
        self.user = SimRobot(-2.5, 0.0, (0.2, 0.5, 1.0), "P1",
                             role="attacker", home_x=-2.5, home_y=0.0)
        self.teammates = [
            SimRobot(-3.5, -1.4, (0.2, 0.5, 1.0), "P2",
                     role="midfielder", home_x=-3.5, home_y=-1.4),
            SimRobot(-3.5,  1.4, (0.2, 0.5, 1.0), "P3",
                     role="midfielder", home_x=-3.5, home_y=1.4),
        ]
        self.opponents = [
            SimRobot(2.5, -1.0, (0.95, 0.3, 0.3), "O1",
                     role="midfielder", home_x=2.5, home_y=-1.0),
            SimRobot(3.0,  1.0, (0.95, 0.3, 0.3), "O2",
                     role="defender",   home_x=3.0, home_y=1.0),
            SimRobot(4.2,  0.0, (0.95, 0.3, 0.3), "O3",
                     role="defender",   home_x=4.2, home_y=0.0),
        ]
        # User velocity state
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.user_vx = 0.0
        self.user_vy = 0.0
        self.motion_timer = 0.0   # how long the current movement should continue
        self.tracking_mode = False
        self.hand_norm_xy: Optional[tuple[float, float]] = None
        # Cooldowns
        self._kick_timer: dict[int, float] = {}
        # Anti-corner-camping
        self._corner_timer = 0.0
        # Score
        self.score_us = 0
        self.score_them = 0
        self.last_action = "idle"

    # ----- lifecycle -----

    def start(self) -> bool:
        if not _HAS_PB:
            return False
        self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1 / 60)
        # Floor
        p.loadURDF("plane.urdf")
        # Walls
        for x in (-self.FIELD_L / 2, self.FIELD_L / 2):
            self._make_wall([x, 0, 0.25],
                            [0.05, self.FIELD_W / 2, 0.25])
        for y in (-self.FIELD_W / 2, self.FIELD_W / 2):
            self._make_wall([0, y, 0.25],
                            [self.FIELD_L / 2, 0.05, 0.25])
        # Ball
        bc = p.createCollisionShape(p.GEOM_SPHERE, radius=self.BALL_R)
        bv = p.createVisualShape(p.GEOM_SPHERE, radius=self.BALL_R,
                                 rgbaColor=[1, 1, 1, 1])
        self.ball_id = p.createMultiBody(0.45, bc, bv, [0, 0, self.BALL_R])
        # Robots
        for r in [self.user] + self.teammates + self.opponents:
            r.body_id = self._make_robot(r)
        return True

    def stop(self) -> None:
        if _HAS_PB and self.client >= 0:
            p.disconnect(self.client)

    def _make_wall(self, pos, half):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                  rgbaColor=[0.7, 0.7, 0.7, 1])
        return p.createMultiBody(0, col, vis, pos)

    def _make_robot(self, r: SimRobot) -> int:
        col = p.createCollisionShape(p.GEOM_CYLINDER,
                                     radius=self.ROBOT_R, height=self.ROBOT_H)
        vis = p.createVisualShape(p.GEOM_CYLINDER,
                                  radius=self.ROBOT_R, length=self.ROBOT_H,
                                  rgbaColor=[*r.color, 1])
        return p.createMultiBody(2.0, col, vis, [r.x, r.y, self.ROBOT_H / 2])

    # ----- per-tick -----

    def step(self, dt: float) -> None:
        if not _HAS_PB or self.client < 0:
            return
        # Sync robot positions from cached state into the engine
        self._sync_user(dt)
        self._sync_ai(dt, self.opponents, self._opponent_target,
                      self.AI_SPEED, self.AI_KICK_RANGE,
                      self.AI_KICK_FORCE, self.AI_KICK_COOLDOWN,
                      attack_left=True, aim_jitter=self.AI_AIM_JITTER)
        self._sync_ai(dt, self.teammates, self._teammate_target,
                      self.TEAM_SPEED, self.TEAM_KICK_RANGE,
                      self.TEAM_KICK_FORCE, self.TEAM_KICK_COOLDOWN,
                      attack_left=False, aim_jitter=0.5)
        p.stepSimulation()

        # Read ball position to detect goals + corner camping
        bx, by, _ = self._ball_pos()
        if bx >= self.FIELD_L / 2 - 0.2 and abs(by) < 1.0:
            self.score_us += 1
            self._reset_ball()
        elif bx <= -self.FIELD_L / 2 + 0.2 and abs(by) < 1.0:
            self.score_them += 1
            self._reset_ball()
        else:
            # Anti-corner-camping: if ball lingers near a wall, nudge it inward
            near_wall = (
                abs(by) > self.FIELD_W / 2 - 0.6 or
                abs(bx) > self.FIELD_L / 2 - 0.8
            )
            ball_vel, _ = p.getBaseVelocity(self.ball_id)
            ball_speed = math.hypot(ball_vel[0], ball_vel[1])
            if near_wall and ball_speed < 0.4:
                self._corner_timer += dt
                if self._corner_timer > self.CORNER_RESCUE_AFTER_S:
                    # Gentle nudge toward centre
                    self._kick_ball((0, 0), 3.0)
                    self._corner_timer = 0.0
            else:
                self._corner_timer = 0.0

    def _ball_pos(self) -> tuple[float, float, float]:
        pos, _ = p.getBasePositionAndOrientation(self.ball_id)
        return pos

    def _reset_ball(self) -> None:
        p.resetBasePositionAndOrientation(self.ball_id,
                                          [0, 0, self.BALL_R], [0, 0, 0, 1])
        p.resetBaseVelocity(self.ball_id, [0, 0, 0], [0, 0, 0])

    # ----- user control -----

    def _sync_user(self, dt: float) -> None:
        u = self.user
        if self.tracking_mode and self.hand_norm_xy is not None:
            # Map normalized hand pos to field coords
            hx, hy = self.hand_norm_xy
            tx = (hx - 0.5) * self.FIELD_L * 0.9
            ty = (hy - 0.5) * self.FIELD_W * 0.9    # camera-up = field-up here
            dx = tx - u.x; dy = ty - u.y
            dist = math.hypot(dx, dy) or 1.0
            speed = self.USER_SPEED if dist > 0.2 else 0.0
            self.target_vx = dx / dist * speed
            self.target_vy = dy / dist * speed
        elif self.motion_timer > 0:
            # Keep moving while timer is active
            self.motion_timer -= dt
            if self.motion_timer <= 0:
                # Timer expired — stop the player
                self.target_vx = 0.0
                self.target_vy = 0.0
                self.motion_timer = 0.0
        else:
            # Idle — drift gently toward ball, but stop ~1.0m short
            # so the player doesn't overshoot or auto-kick.
            bx, by, _ = self._ball_pos()
            ball_dx = bx - u.x
            ball_dy = by - u.y
            ball_dist = math.hypot(ball_dx, ball_dy) or 1.0
            if ball_dist > 1.0:
                drift_speed = 0.6   # very slow drift
                self.target_vx = ball_dx / ball_dist * drift_speed
                self.target_vy = ball_dy / ball_dist * drift_speed
            else:
                # Within 1.0m of ball — stop and wait for command
                self.target_vx = 0.0
                self.target_vy = 0.0

        # Smooth approach to target velocity
        def approach(c, t):
            d = t - c
            step = self.USER_ACCEL * dt
            if abs(d) <= step: return t
            return c + math.copysign(step, d)

        self.user_vx = approach(self.user_vx, self.target_vx)
        self.user_vy = approach(self.user_vy, self.target_vy)

        # Apply velocity
        p.resetBaseVelocity(u.body_id,
                            [self.user_vx, self.user_vy, 0], [0, 0, 0])
        # Read back actual position
        pos, _ = p.getBasePositionAndOrientation(u.body_id)
        u.x, u.y = pos[0], pos[1]

        # ---- Hard clamp to field bounds ----
        # If physics let the player go past the wall, snap back inside.
        margin = 0.35    # robot radius + a little
        clamped = False
        if u.x < -self.FIELD_L / 2 + margin:
            u.x = -self.FIELD_L / 2 + margin; clamped = True
        elif u.x > self.FIELD_L / 2 - margin:
            u.x = self.FIELD_L / 2 - margin; clamped = True
        if u.y < -self.FIELD_W / 2 + margin:
            u.y = -self.FIELD_W / 2 + margin; clamped = True
        elif u.y > self.FIELD_W / 2 - margin:
            u.y = self.FIELD_W / 2 - margin; clamped = True
        if clamped:
            p.resetBasePositionAndOrientation(
                u.body_id, [u.x, u.y, self.ROBOT_H / 2], [0, 0, 0, 1])
            # Also kill motion that was pushing it out
            self.target_vx = 0.0
            self.target_vy = 0.0
            self.user_vx = 0.0
            self.user_vy = 0.0
            self.motion_timer = 0.0

    # ----- AI -----

    def _opponent_target(self, opp: SimRobot,
                         bx: float, by: float) -> tuple[float, float]:
        # Only ONE opponent (the closest midfielder) actively chases — others stay back.
        # Defenders hold position near their own goal area.
        if opp.role == "defender":
            # Stay between the ball and own (right) goal, but only on their side
            own_goal_x = self.FIELD_L / 2 - 0.5
            tx = own_goal_x + (bx - own_goal_x) * 0.4
            ty = by * 0.4
            # Clamp to right half so defenders don't venture into user's territory
            tx = max(1.0, tx)
            return tx, ty
        if opp.role == "midfielder":
            d = math.hypot(bx - opp.x, by - opp.y)
            # Only chase if ball is in their half and close
            if bx > 0 and d < 2.0:
                return bx, by
            return opp.home_x, opp.home_y
        # attacker (rare in our setup now)
        if bx > -1.0:
            return bx, by
        return opp.home_x, opp.home_y

    def _teammate_target(self, tm: SimRobot,
                         bx: float, by: float) -> tuple[float, float]:
        # Teammates SUPPORT the user — they hold positions in the central field,
        # never near walls, never chase corner balls.
        wall_margin = 0.9
        ball_near_wall = (
            abs(by) > self.FIELD_W / 2 - wall_margin or
            abs(bx) > self.FIELD_L / 2 - wall_margin
        )
        d_to_ball = math.hypot(bx - tm.x, by - tm.y)
        # Only chase if: ball is NOT near a wall, ball is in your team's offensive half,
        # this is the closest teammate, and ball is close.
        if (not ball_near_wall
                and bx > -2.0
                and d_to_ball < self.TEAM_CHASE_RADIUS
                and tm is self._closest_teammate_to_ball(bx, by)):
            return bx, by

        # Otherwise: hold a SAFE central support position.
        # X position: stay slightly ahead of the ball in attacking direction,
        #             but always inside the central 70% of the field length.
        target_x = bx + 1.2
        target_x = max(-2.5, min(2.5, target_x))
        # Y position: a fixed lane (using home_y) clamped to central 60% of width.
        target_y = tm.home_y * 0.6
        target_y = max(-1.5, min(1.5, target_y))
        return target_x, target_y

    def _closest_teammate_to_ball(self, bx: float, by: float) -> SimRobot:
        return min(self.teammates,
                   key=lambda t: math.hypot(t.x - bx, t.y - by))

    def _sync_ai(self, dt: float, robots: list[SimRobot],
                 target_fn, speed: float, kick_range: float,
                 kick_force: float, cooldown: float,
                 attack_left: bool, aim_jitter: float = 1.6) -> None:
        bx, by, _ = self._ball_pos()
        # All robots, for collision avoidance
        all_robots = (
            [self.user] + self.teammates + self.opponents
        )
        for r in robots:
            tx, ty = target_fn(r, bx, by)
            dx = tx - r.x
            dy = ty - r.y
            dist = math.hypot(dx, dy) or 1.0
            vx = dx / dist
            vy = dy / dist

            # ---- Collision avoidance: repel from any robot that's too close ----
            for other in all_robots:
                if other is r:
                    continue
                ox = other.x - r.x
                oy = other.y - r.y
                od = math.hypot(ox, oy)
                if 0.01 < od < self.PERSONAL_SPACE:
                    # Push directly away, scaled by how close they are
                    push = (self.PERSONAL_SPACE - od) / self.PERSONAL_SPACE
                    vx -= ox / od * push * 1.4
                    vy -= oy / od * push * 1.4

            # Re-normalize
            mag = math.hypot(vx, vy) or 1.0
            spd = speed if dist > 0.05 else 0.0
            vx = vx / mag * spd
            vy = vy / mag * spd
            p.resetBaseVelocity(r.body_id, [vx, vy, 0], [0, 0, 0])
            pos, _ = p.getBasePositionAndOrientation(r.body_id)
            r.x, r.y = pos[0], pos[1]

            # Kick if close to ball
            ball_d = math.hypot(bx - r.x, by - r.y)
            timer = self._kick_timer.get(r.body_id, 0.0) - dt
            self._kick_timer[r.body_id] = timer
            if ball_d <= kick_range and timer <= 0:
                # Aim with random jitter, capped so the ball stays on the pitch
                jitter = (np.random.random() - 0.5) * aim_jitter
                if attack_left:
                    goal = (-self.FIELD_L / 2 + 0.2, jitter)
                else:
                    goal = (self.FIELD_L / 2 - 0.2, jitter)
                self._kick_ball(goal, kick_force)
                self._kick_timer[r.body_id] = cooldown

    def _kick_ball(self, target: tuple[float, float], force: float) -> None:
        bx, by, bz = self._ball_pos()
        dx = target[0] - bx; dy = target[1] - by
        n = math.hypot(dx, dy) or 1.0
        impulse = [dx / n * force, dy / n * force, force * 0.15]
        p.applyExternalForce(self.ball_id, -1, impulse, [bx, by, bz],
                             p.WORLD_FRAME)

    # ----- public command API -----

    BURST_DURATION = 0.8   # seconds — how long a single movement command keeps moving

    def execute(self, command: str) -> None:
        self.last_action = command
        u = self.user
        bx, by, _ = self._ball_pos()
        if command == "SHOOT":
            self._move_user_toward_ball()
            self._kick_ball((self.FIELD_L / 2 - 0.2, 0), 12.0)
            self.target_vx = self.target_vy = 0
            self.motion_timer = 0
        elif command == "PASS":
            self._move_user_toward_ball()
            tm = min(self.teammates,
                     key=lambda t: math.hypot(t.x - u.x, t.y - u.y))
            self._kick_ball((tm.x, tm.y), 7.0)
            self.target_vx = self.target_vy = 0
            self.motion_timer = 0
        elif command == "DEFEND":
            tx = -self.FIELD_L / 2 + (bx + self.FIELD_L / 2) * 0.4
            ty = by * 0.5
            self._teleport_user(tx, ty)
            self.target_vx = self.target_vy = 0
            self.motion_timer = 0
        elif command == "RUN":
            # Slightly longer burst for "run"
            self.tracking_mode = False
            self.target_vx = self.USER_SPEED
            self.target_vy = 0
            self.motion_timer = self.BURST_DURATION * 1.5
        elif command == "MOVE_LEFT":
            self.tracking_mode = False
            self.target_vx = -self.USER_SPEED
            self.target_vy = 0
            self.motion_timer = self.BURST_DURATION
        elif command == "MOVE_RIGHT":
            self.tracking_mode = False
            self.target_vx = self.USER_SPEED
            self.target_vy = 0
            self.motion_timer = self.BURST_DURATION
        elif command == "MOVE_UP":
            self.tracking_mode = False
            self.target_vx = 0
            self.target_vy = self.USER_SPEED
            self.motion_timer = self.BURST_DURATION
        elif command == "MOVE_DOWN":
            self.tracking_mode = False
            self.target_vx = 0
            self.target_vy = -self.USER_SPEED
            self.motion_timer = self.BURST_DURATION
        elif command == "TRACK":
            self.tracking_mode = True
            self.motion_timer = 0
        elif command == "STOP":
            self.tracking_mode = False
            self.target_vx = self.target_vy = 0
            self.motion_timer = 0
            p.resetBaseVelocity(self.ball_id, [0, 0, 0], [0, 0, 0])

    def _move_user_toward_ball(self) -> None:
        """Move ~30% of the distance toward the ball (max 0.4m), not onto it.
        The player visibly approaches but the ball is still kicked from a distance,
        which looks more natural in the demo."""
        u = self.user
        bx, by, _ = self._ball_pos()
        dx = bx - u.x; dy = by - u.y
        dist = math.hypot(dx, dy)
        if dist > 0.5:
            step = min(0.4, dist * 0.30)   # 30% of distance, capped at 0.4m
            self._teleport_user(u.x + dx / dist * step,
                                u.y + dy / dist * step)

    def _teleport_user(self, x: float, y: float) -> None:
        u = self.user
        u.x, u.y = x, y
        p.resetBasePositionAndOrientation(
            u.body_id, [x, y, self.ROBOT_H / 2], [0, 0, 0, 1])

    # ----- snapshot for renderer -----

    def snapshot(self) -> dict:
        bx, by, bz = self._ball_pos()
        return {
            "ball": (bx, by, bz),
            "user": (self.user.x, self.user.y, self.user.color, self.user.label),
            "teammates": [(t.x, t.y, t.color, t.label) for t in self.teammates],
            "opponents": [(o.x, o.y, o.color, o.label) for o in self.opponents],
            "field_l": self.FIELD_L, "field_w": self.FIELD_W,
            "score_us": self.score_us, "score_them": self.score_them,
            "action": self.last_action,
        }


# ---------------------------------------------------------------------------
# 3D field renderer — pyqtgraph GLViewWidget
# ---------------------------------------------------------------------------

class Field3DView(QtWidgets.QWidget):
    """Wraps a pyqtgraph GLViewWidget that renders the soccer scene."""

    def __init__(self) -> None:
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if not _HAS_PQG:
            placeholder = QtWidgets.QLabel(
                "pyqtgraph + PyOpenGL not installed.\n"
                "Run:  pip install pyqtgraph PyOpenGL")
            placeholder.setAlignment(QtCore.Qt.AlignCenter)
            placeholder.setStyleSheet(
                "color:#ccc; background:#222; padding:20px;")
            layout.addWidget(placeholder)
            self.view = None
            return
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor((20, 35, 25))
        self.view.opts["distance"] = 9
        self.view.opts["elevation"] = 50
        self.view.opts["azimuth"] = -90
        layout.addWidget(self.view)

        self._items: list = []
        self._init_field()
        self._robot_meshes: dict[str, gl.GLMeshItem] = {}
        self._ball_mesh: Optional[gl.GLMeshItem] = None

    def _init_field(self) -> None:
        if self.view is None: return
        # Pitch — flat green rectangle
        L, W = 10.0, 6.0
        verts = np.array([
            [-L/2, -W/2, 0], [L/2, -W/2, 0],
            [L/2,  W/2, 0], [-L/2,  W/2, 0],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        pitch = gl.GLMeshItem(vertexes=verts, faces=faces,
                              color=(0.10, 0.45, 0.20, 1.0),
                              smooth=False, drawEdges=False)
        self.view.addItem(pitch)
        self._items.append(pitch)

        # White lines — boundary + halfway + center circle
        self._add_line([-L/2, -W/2, 0.01], [L/2, -W/2, 0.01])
        self._add_line([-L/2,  W/2, 0.01], [L/2,  W/2, 0.01])
        self._add_line([-L/2, -W/2, 0.01], [-L/2,  W/2, 0.01])
        self._add_line([ L/2, -W/2, 0.01], [ L/2,  W/2, 0.01])
        self._add_line([0, -W/2, 0.01], [0, W/2, 0.01])
        # Center circle
        N = 32
        for i in range(N):
            a0 = i * 2 * math.pi / N
            a1 = (i + 1) * 2 * math.pi / N
            r = 0.9
            self._add_line([math.cos(a0) * r, math.sin(a0) * r, 0.01],
                           [math.cos(a1) * r, math.sin(a1) * r, 0.01])
        # Goals — two coloured posts
        for x_sign in (-1, 1):
            for y in (-1, 1):
                self._add_post([x_sign * L/2, y, 0],
                               [x_sign * L/2, y, 0.6])

    def _add_line(self, a, b) -> None:
        pts = np.array([a, b])
        item = gl.GLLinePlotItem(pos=pts, color=(1, 1, 1, 1), width=2)
        self.view.addItem(item)
        self._items.append(item)

    def _add_post(self, a, b) -> None:
        pts = np.array([a, b])
        item = gl.GLLinePlotItem(pos=pts, color=(1, 0.85, 0.2, 1), width=4)
        self.view.addItem(item)
        self._items.append(item)

    @staticmethod
    def _cyl_mesh_data(radius: float, height: float, segments: int = 18):
        verts = []
        faces = []
        for i in range(segments):
            a = i * 2 * math.pi / segments
            verts.append([radius * math.cos(a), radius * math.sin(a), 0])
            verts.append([radius * math.cos(a), radius * math.sin(a), height])
        for i in range(segments):
            j = (i + 1) % segments
            verts_i = i * 2
            verts_j = j * 2
            faces.append([verts_i, verts_j, verts_i + 1])
            faces.append([verts_j, verts_j + 1, verts_i + 1])
        # Top and bottom caps
        center_bot = len(verts); verts.append([0, 0, 0])
        center_top = len(verts); verts.append([0, 0, height])
        for i in range(segments):
            j = (i + 1) % segments
            faces.append([center_bot, j * 2, i * 2])
            faces.append([center_top, i * 2 + 1, j * 2 + 1])
        return np.array(verts), np.array(faces)

    @staticmethod
    def _sphere_mesh_data(radius: float, n: int = 16):
        verts = []
        faces = []
        for i in range(n + 1):
            phi = math.pi * i / n
            for j in range(n):
                theta = 2 * math.pi * j / n
                verts.append([radius * math.sin(phi) * math.cos(theta),
                              radius * math.sin(phi) * math.sin(theta),
                              radius * math.cos(phi)])
        for i in range(n):
            for j in range(n):
                a = i * n + j
                b = i * n + (j + 1) % n
                c = (i + 1) * n + (j + 1) % n
                d = (i + 1) * n + j
                faces.append([a, b, c]); faces.append([a, c, d])
        return np.array(verts), np.array(faces)

    def update_scene(self, snap: dict) -> None:
        if self.view is None: return

        # Ball
        bx, by, bz = snap["ball"]
        if self._ball_mesh is None:
            v, f = self._sphere_mesh_data(0.11)
            self._ball_mesh = gl.GLMeshItem(vertexes=v, faces=f,
                                            color=(1, 1, 1, 1), smooth=True)
            self.view.addItem(self._ball_mesh)
        self._ball_mesh.resetTransform()
        self._ball_mesh.translate(bx, by, max(bz, 0.11))

        # Robots
        all_robots = [snap["user"]] + snap["teammates"] + snap["opponents"]
        for x, y, color, label in all_robots:
            mesh = self._robot_meshes.get(label)
            if mesh is None:
                v, f = self._cyl_mesh_data(0.20, 0.5)
                mesh = gl.GLMeshItem(vertexes=v, faces=f,
                                     color=(*color, 1.0), smooth=False)
                self.view.addItem(mesh)
                self._robot_meshes[label] = mesh
            mesh.resetTransform()
            mesh.translate(x, y, 0)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QtWidgets.QMainWindow):
    NAVY = "#1E2761"
    ORANGE = "#E37B40"

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Sim Golazo — AI-Integrated Robotic Soccer")
        self.resize(WINDOW_W, WINDOW_H)
        self.setStyleSheet("""
            QMainWindow { background: #1a1f2e; }
            QGroupBox {
                color: white; border: 1px solid #3a4258;
                border-radius: 6px; margin-top: 10px; padding-top: 10px;
                font-weight: bold;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLabel { color: #d8dde6; }
            QListWidget {
                background: #0f1320; color: #d8dde6;
                border: 1px solid #2a3142; font-family: Menlo, monospace;
            }
        """)

        self.fusion = FusionModule()
        self.simulation = Simulation()
        self.simulation.start()

        self._build_ui()

        # Workers
        model_path = Path("models/gesture_cnn.h5")
        self.gesture = GestureWorker(model_path)
        self.gesture.frame_ready.connect(self._on_frame)
        self.gesture.detection.connect(self._on_detection)
        self.gesture.status.connect(self._on_gesture_status)
        self.gesture.start()

        self.voice = VoiceWorker()
        self.voice.detection.connect(self._on_detection)
        self.voice.listening_changed.connect(self._on_listening)
        self.voice.transcription.connect(self._on_transcription)
        self.voice.matched.connect(self._on_voice_match)
        self.voice.start()

        # Main loop timers
        self.sim_timer = QtCore.QTimer(self)
        self.sim_timer.setInterval(int(1000 / 60))
        self.sim_timer.timeout.connect(self._tick)
        self.sim_timer.start()
        self._last_tick = time.time()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        # --- Header ---
        header = QtWidgets.QFrame()
        header.setStyleSheet(f"background: {self.NAVY}; border-radius: 4px;")
        hl = QtWidgets.QHBoxLayout(header)
        title = QtWidgets.QLabel("Sim Golazo  —  AI-Integrated Robotic Soccer")
        title.setStyleSheet("color: white; font-size: 18pt; font-weight: bold;")
        hl.addWidget(title)
        hl.addStretch(1)
        self.header_status = QtWidgets.QLabel("Initialising…")
        self.header_status.setStyleSheet("color: #c8d2ec; font-size: 11pt;")
        hl.addWidget(self.header_status)
        outer.addWidget(header)

        # --- Top row: gesture + voice ---
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(8)
        outer.addLayout(top, stretch=2)

        # Gesture panel
        g_group = QtWidgets.QGroupBox("Gesture Recognition")
        g_group.setMaximumHeight(450)
        gl_ = QtWidgets.QVBoxLayout(g_group)
        self.video_label = QtWidgets.QLabel()
        self.video_label.setFixedSize(WEBCAM_W, WEBCAM_H)
        self.video_label.setScaledContents(False)
        self.video_label.setAlignment(QtCore.Qt.AlignCenter)
        self.video_label.setStyleSheet(
            "background:#000; border:1px solid #333;")
        self.video_label.setText("Waiting for webcam…")
        gl_.addWidget(self.video_label, alignment=QtCore.Qt.AlignCenter)
        ginfo = QtWidgets.QHBoxLayout()
        self.gesture_label = QtWidgets.QLabel("Detected: —")
        self.gesture_label.setStyleSheet("font-size: 12pt;")
        self.gesture_conf = QtWidgets.QLabel("CNN conf: 0.00")
        self.gesture_conf.setStyleSheet("font-size: 11pt; color: #aaa;")
        ginfo.addWidget(self.gesture_label)
        ginfo.addStretch(1)
        ginfo.addWidget(self.gesture_conf)
        gl_.addLayout(ginfo)
        top.addWidget(g_group, stretch=1)

        # Voice panel
        v_group = QtWidgets.QGroupBox("Voice Command Console")
        v_group.setMaximumHeight(450)
        vl = QtWidgets.QVBoxLayout(v_group)

        led_row = QtWidgets.QHBoxLayout()
        self.led = QtWidgets.QLabel("●")
        self.led.setStyleSheet("color: #888; font-size: 18pt;")
        self.led_text = QtWidgets.QLabel("Idle")
        self.led_text.setStyleSheet("color: #888; font-size: 12pt;")
        led_row.addWidget(self.led)
        led_row.addWidget(self.led_text)
        led_row.addStretch(1)
        vl.addLayout(led_row)

        vl.addWidget(QtWidgets.QLabel("Latest transcription:"))
        self.transcription = QtWidgets.QLabel("(none yet)")
        self.transcription.setStyleSheet(
            "background:#0f1320; border:1px solid #333; padding:8px; "
            "color:#fff; font-style: italic;")
        self.transcription.setWordWrap(True)
        self.transcription.setMinimumHeight(40)
        vl.addWidget(self.transcription)

        vl.addWidget(QtWidgets.QLabel("Matched command:"))
        self.matched = QtWidgets.QLabel("—")
        self.matched.setStyleSheet(
            f"color: {self.ORANGE}; font-size: 22pt; font-weight: bold;")
        vl.addWidget(self.matched)

        vl.addWidget(QtWidgets.QLabel("Recent fused commands:"))
        self.command_log = QtWidgets.QListWidget()
        self.command_log.setMaximumHeight(170)
        vl.addWidget(self.command_log, stretch=1)

        top.addWidget(v_group, stretch=1)

        # --- Bottom row: 3D simulation ---
        s_group = QtWidgets.QGroupBox("3D Simulation")
        s_group.setMinimumHeight(400)
        sl = QtWidgets.QVBoxLayout(s_group)
        self.field_view = Field3DView()
        sl.addWidget(self.field_view, stretch=1)
        # Status bar under the field
        sb = QtWidgets.QHBoxLayout()
        self.score_label = QtWidgets.QLabel("Us 0  —  0 Them")
        self.score_label.setStyleSheet("font-size: 13pt; font-weight: bold;")
        self.action_label = QtWidgets.QLabel("Action: idle")
        self.action_label.setStyleSheet(
            f"color: {self.ORANGE}; font-size: 12pt;")
        self.fps_label = QtWidgets.QLabel("Sim FPS: —")
        sb.addWidget(self.score_label)
        sb.addStretch(1)
        sb.addWidget(self.action_label)
        sb.addStretch(1)
        sb.addWidget(self.fps_label)
        sl.addLayout(sb)
        outer.addWidget(s_group, stretch=5)

        # --- Status bar / hints ---
        self.statusBar().setStyleSheet("color: #888;")
        self.statusBar().showMessage(
            "Speak: shoot / pass / defend / run / left / right / "
            "track / stop  |  ESC = quit")

    # ----- worker callbacks -----

    @QtCore.pyqtSlot(object)
    def _on_frame(self, frame_bgr: np.ndarray) -> None:
        # Push hand-norm xy into sim for TRACK mode
        self.simulation.hand_norm_xy = self.gesture.hand_norm_xy
        # Update video label
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(img).scaled(
            self.video_label.size(), QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)
        # Show the ACTION (e.g. "SHOOT") with the underlying gesture name in parens
        gesture_name = self.gesture.last_label
        action = GESTURE_TO_COMMAND.get(gesture_name)
        if action:
            self.gesture_label.setText(
                f"Action: {action.replace('_', ' ')}  "
                f"(gesture: {gesture_name.replace('_', ' ')})"
            )
        else:
            self.gesture_label.setText(f"Detected: {gesture_name}")
        self.gesture_conf.setText(f"CNN conf: {self.gesture.last_conf:.2f}")

    @QtCore.pyqtSlot(object)
    def _on_detection(self, det: Detection) -> None:
        self.fusion.push(det)
        fused = self.fusion.step()
        if fused is not None:
            self._on_fused(fused)

    def _on_fused(self, fused: FusedCommand) -> None:
        self.simulation.execute(fused.command)
        ts = time.strftime("%H:%M:%S", time.localtime(fused.timestamp))
        srcs = "+".join(fused.sources)
        line = f"[{ts}]  {fused.command:<12s}  ({srcs}, {fused.confidence:.2f})"
        self.command_log.insertItem(0, line)
        if self.command_log.count() > 40:
            self.command_log.takeItem(self.command_log.count() - 1)
        log.info("FUSED %s conf=%.2f from=%s", fused.command,
                 fused.confidence, srcs)

    @QtCore.pyqtSlot(str)
    def _on_gesture_status(self, msg: str) -> None:
        self.header_status.setText(msg)

    @QtCore.pyqtSlot(bool)
    def _on_listening(self, listening: bool) -> None:
        if listening:
            self.led.setStyleSheet("color: #2ecc71; font-size: 18pt;")
            self.led_text.setText("Listening")
            self.led_text.setStyleSheet("color: #2ecc71; font-size: 12pt;")
        else:
            self.led.setStyleSheet("color: #888; font-size: 18pt;")
            self.led_text.setText("Idle")
            self.led_text.setStyleSheet("color: #888; font-size: 12pt;")

    @QtCore.pyqtSlot(str)
    def _on_transcription(self, text: str) -> None:
        self.transcription.setText(f'"{text}"')

    @QtCore.pyqtSlot(str, float)
    def _on_voice_match(self, cmd: str, conf: float) -> None:
        self.matched.setText(f"{cmd}  ({conf:.2f})")

    # ----- main tick -----

    def _tick(self) -> None:
        now = time.time()
        dt = now - self._last_tick
        self._last_tick = now
        # Step simulation
        self.simulation.step(dt)
        snap = self.simulation.snapshot()
        self.field_view.update_scene(snap)
        # Update labels
        self.score_label.setText(
            f"Us {snap['score_us']}  —  {snap['score_them']} Them")
        self.action_label.setText(f"Action: {snap['action']}")
        self.fps_label.setText(f"Sim FPS: {1/dt:5.1f}")

    # ----- shutdown -----

    def closeEvent(self, event) -> None:
        self.gesture.stop()
        self.voice.stop()
        self.gesture.wait(2000)
        self.voice.wait(2000)
        self.simulation.stop()
        super().closeEvent(event)

    def keyPressEvent(self, ev: QtGui.QKeyEvent) -> None:
        if ev.key() == QtCore.Qt.Key_Escape:
            self.close()
        # Keyboard fallback
        keymap = {
            QtCore.Qt.Key_Space: "SHOOT",
            QtCore.Qt.Key_P: "PASS",
            QtCore.Qt.Key_D: "DEFEND",
            QtCore.Qt.Key_R: "RUN",
            QtCore.Qt.Key_T: "TRACK",
            QtCore.Qt.Key_S: "STOP",
            QtCore.Qt.Key_Left: "MOVE_LEFT",
            QtCore.Qt.Key_Right: "MOVE_RIGHT",
            QtCore.Qt.Key_Up: "MOVE_UP",
            QtCore.Qt.Key_Down: "MOVE_DOWN",
        }
        cmd = keymap.get(ev.key())
        if cmd:
            self._on_detection(Detection(
                command=cmd, confidence=1.0, source="keyboard", raw=""))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
