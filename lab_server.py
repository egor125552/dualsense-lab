# -*- coding: utf-8 -*-
"""
DualSense Lab 3-in-1 (macOS CoreAudio + Windows WASAPI + USB HID)
Combines in a single clean app with exclusive tab switching (zero trigger/audio conflicts!):
  1. player - 4-Channel Haptic Music Player (up to 600% overdrive, Ultra Chair Slam & Sub-Synth modes)
  2. engine - Physics 4-Stroke Diesel Tractor & Petrol Engine Simulator (L2 clutch, R2 gas, Cross starter)
  3. knock  - Table-Knock Haptic Reactor (6 modes: Seismic, Ping-Pong, Mimic, Reactor Bomb, Ghost, Voice)
"""

import collections
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import sounddevice as sd
from scipy import signal

from dualsense_hid import (
    DualSenseHID,
    trig_feedback_zones,
    trig_off,
    trig_simple_feedback,
    trig_simple_vib,
    trig_vib_zones,
)

IS_MAC = platform.system() == "Darwin"
IS_WIN = platform.system() == "Windows"
HOST = "127.0.0.1"
PORT = 18988
SR = 48000
BLOCK = 512  # ~10.6 ms responsive block for all 3 modules


def resource_path(name: str) -> pathlib.Path:
    if hasattr(sys, "_MEIPASS"):
        return pathlib.Path(sys._MEIPASS) / name
    return pathlib.Path(__file__).resolve().parent / name


# --- Audio File Decoder (native macOS afconvert with zero external deps + ffmpeg fallback) ---

def decode_audio_to_stereo_48k(filename: str, raw_bytes: bytes) -> np.ndarray:
    suffix = pathlib.Path(filename).suffix.lower() or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
        tf.write(raw_bytes)
        in_path = tf.name
    out_wav = in_path + ".f32.wav"
    try:
        # 1. On macOS try native /usr/bin/afconvert first (supports MP3, M4A, AAC, WAV, FLAC, AIFF, CAF!)
        if IS_MAC and os.path.exists("/usr/bin/afconvert") and suffix not in (".ogg", ".opus", ".webm"):
            res = subprocess.run(
                ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEF32@48000", "-c", "2", in_path, out_wav],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            )
            if res.returncode == 0 and os.path.exists(out_wav):
                # Parse WAV data chunk cleanly
                data = pathlib.Path(out_wav).read_bytes()
                idx = data.find(b"data")
                if idx != -1 and idx + 8 < len(data):
                    size = int.from_bytes(data[idx + 4:idx + 8], "little")
                    pcm = data[idx + 8:idx + 8 + size]
                    arr = np.frombuffer(pcm, dtype=np.float32).reshape(-1, 2).copy()
                    if arr.size >= 16:
                        return _norm_stereo(arr)

        # 2. Fallback to ffmpeg (Windows or OGG/Opus/WebM on macOS)
        ff = shutil.which("ffmpeg")
        if not ff:
            for cand in (
                "/opt/homebrew/bin/ffmpeg",
                "/usr/local/bin/ffmpeg",
                r"C:\Users\Egor\.gemini\antigravity\scratch\music_studio\bin\ffmpeg.exe",
                r"C:\msys64\mingw64\bin\ffmpeg.exe",
            ):
                if os.path.exists(cand):
                    ff = cand
                    break
        if ff:
            res = subprocess.run(
                [ff, "-y", "-i", in_path, "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            )
            if res.returncode == 0 and len(res.stdout) >= 16:
                arr = np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2).copy()
                return _norm_stereo(arr)

        raise RuntimeError(
            "Не удалось декодировать файл. На macOS поддерживаются MP3, M4A, WAV, FLAC, AIFF (для OGG/WebM установите ffmpeg через brew)."
        )
    finally:
        for p in (in_path, out_wav):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except Exception:
                pass


def _norm_stereo(arr: np.ndarray) -> np.ndarray:
    pk = float(np.max(np.abs(arr))) if arr.size else 1.0
    if pk > 1e-4:
        arr = (arr / max(pk, 1.0)) * 0.92
    return np.ascontiguousarray(arr, dtype=np.float32)


# =====================================================================
# MODULE 1: 4-Channel Haptic Music Player
# =====================================================================

def make_haptic_variants(stereo_48k: np.ndarray) -> dict:
    x = np.ascontiguousarray(stereo_48k, dtype=np.float32)

    sos_raw = signal.butter(2, 18.0, btype="highpass", fs=SR, output="sos")
    h_raw = signal.sosfiltfilt(sos_raw, x, axis=0).astype(np.float32)

    sos_det = signal.butter(3, [25.0, 420.0], btype="bandpass", fs=SR, output="sos")
    h_det = np.tanh(signal.sosfiltfilt(sos_det, x, axis=0) * 1.45).astype(np.float32)

    sos_bass = signal.butter(4, [25.0, 160.0], btype="bandpass", fs=SR, output="sos")
    h_bass = np.tanh(signal.sosfiltfilt(sos_bass, x, axis=0) * 2.1).astype(np.float32)

    sos_slam = signal.butter(4, [32.0, 135.0], btype="bandpass", fs=SR, output="sos")
    h_slam_st = signal.sosfiltfilt(sos_slam, x, axis=0).astype(np.float32)
    b_pk, a_pk = signal.iirpeak(88.0, 1.2, fs=SR)
    h_peak = signal.filtfilt(b_pk, a_pk, h_slam_st, axis=0).astype(np.float32)
    h_slam_st = (h_slam_st + 1.2 * h_peak).astype(np.float32)
    mono = np.mean(h_slam_st, axis=1, keepdims=True)
    h_slam = (0.7 * mono + 0.3 * h_slam_st).astype(np.float32)
    rms = float(np.sqrt(np.mean(h_slam * h_slam) + 1e-12))
    if rms > 1e-4:
        h_slam = h_slam * min(10.0, 0.42 / rms)
    h_slam = np.clip(h_slam, -1.6, 1.6).astype(np.float32)

    env = np.abs(mono[:, 0])
    sos_env = signal.butter(1, 22.0, btype="lowpass", fs=SR, output="sos")
    env_s = signal.sosfiltfilt(sos_env, env).astype(np.float32)
    env_pk = float(np.max(env_s)) if env_s.size else 1.0
    if env_pk > 1e-4:
        en = np.clip(env_s / (env_pk * 0.65), 0.0, 1.0)
        gate = np.clip((en - 0.22) / 0.25, 0.0, 1.0)
        t = np.arange(len(en), dtype=np.float32) / SR
        sub = (0.75 * np.sin(2 * np.pi * 78.0 * t) + 0.25 * np.sin(2 * np.pi * 56.0 * t)).astype(np.float32)
        h_chair = np.clip(h_slam * 0.78 + (sub * (gate ** 1.3) * en * 0.85)[:, None], -1.8, 1.8).astype(np.float32)
    else:
        h_chair = h_slam

    return {"raw": h_raw, "detailed": h_det, "bass": h_bass, "ultra": h_slam, "chair_sub": h_chair}


class MusicPlayerModule:
    def __init__(self):
        self.lock = threading.RLock()
        self.track_name = ""
        self.audio = None
        self.hmap = {}
        self.total = 0
        self.pos = 0
        self.spk_pos = 0
        self.playing = False
        self.haptic_gain = 1.6
        self.audio_gain = 0.85
        self.balance = 0.0
        self.mode = "ultra"
        self.route = "both"
        self.loop = False
        self.test_buf = None
        self.test_pos = 0

    def load_file(self, filename: str, raw: bytes):
        arr = decode_audio_to_stereo_48k(filename, raw)
        hmap = make_haptic_variants(arr)
        with self.lock:
            self.playing = False
            self.track_name = filename
            self.audio = arr
            self.hmap = hmap
            self.total = int(arr.shape[0])
            self.pos = 0
            self.spk_pos = 0

    def trigger_test(self, kind: str):
        with self.lock:
            if kind == "chair_slam":
                dur = 1.65
                t = np.linspace(0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
                w = np.zeros_like(t)
                for st in (0.0, 0.50, 1.00):
                    m = (t >= st) & (t < st + 0.34)
                    lt = t[m] - st
                    w[m] = np.minimum(1.0, lt / 0.012) * np.exp(-lt * 4.5) * (0.72 * np.sin(2 * np.pi * 82 * lt) + 0.28 * np.sin(2 * np.pi * 58 * lt))
                s = np.clip(np.tanh(w * 2.6) * 1.12, -0.99, 0.99)
                self.test_buf = np.stack([s, s], axis=1)
            elif kind in ("left", "right"):
                dur = 0.55
                t = np.linspace(0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
                s = np.sin(np.pi * t / dur) * np.sin(2 * np.pi * 68 * t) * 0.95
                z = np.zeros_like(s)
                self.test_buf = np.stack([s, z] if kind == "left" else [z, s], axis=1)
            else:
                dur = 1.3
                t = np.linspace(0, dur, int(SR * dur), endpoint=False, dtype=np.float32)
                f = 34.0 + 130.0 * (t / dur)
                s = np.sin(np.pi * t / dur) * np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.95
                self.test_buf = np.stack([s, s], axis=1)
            self.test_pos = 0

    def render(self, n: int):
        hap = np.zeros((n, 2), dtype=np.float32)
        aud = np.zeros((n, 2), dtype=np.float32)
        with self.lock:
            if self.test_buf is not None:
                rem = len(self.test_buf) - self.test_pos
                if rem > 0:
                    k = min(rem, n)
                    hap[:k] = self.test_buf[self.test_pos:self.test_pos + k]
                    self.test_pos += k
                else:
                    self.test_buf = None
            elif self.playing and self.audio is not None and self.total > 0:
                p = self.pos
                rem = self.total - p
                if rem <= 0:
                    if self.loop:
                        p = 0
                        self.pos = 0
                        rem = self.total
                    else:
                        self.playing = False
                        return hap, aud
                k = min(n, rem)
                hsrc = self.hmap.get(self.mode, self.audio)[p:p + k]
                g = self.haptic_gain
                gl = g * (1.0 - max(0.0, self.balance))
                gr = g * (1.0 - max(0.0, -self.balance))
                if self.mode in ("ultra", "chair_sub"):
                    hap[:k, 0] = np.clip(np.tanh(hsrc[:, 0] * gl * 1.35) * 1.08, -0.99, 0.99)
                    hap[:k, 1] = np.clip(np.tanh(hsrc[:, 1] * gr * 1.35) * 1.08, -0.99, 0.99)
                else:
                    hap[:k, 0] = np.tanh(hsrc[:, 0] * gl)
                    hap[:k, 1] = np.tanh(hsrc[:, 1] * gr)
                aud[:k] = self.audio[p:p + k] * self.audio_gain
                self.pos = p + k
        return hap, aud

    def render_spk(self, n: int, has_ds: bool):
        aud = np.zeros((n, 2), dtype=np.float32)
        with self.lock:
            if not (self.playing and self.audio is not None and self.total > 0):
                return aud
            if has_ds:
                # Keep speaker cursor smoothly locked within +-2048 frames of DualSense cursor
                if abs(self.spk_pos - self.pos) > 2048:
                    self.spk_pos = self.pos
                p = self.spk_pos
            else:
                p = self.pos
            rem = self.total - p
            if rem <= 0:
                if self.loop:
                    p = 0
                    rem = self.total
                    if not has_ds:
                        self.pos = 0
                else:
                    if not has_ds:
                        self.playing = False
                    return aud
            k = min(n, rem)
            aud[:k] = self.audio[p:p + k] * self.audio_gain
            if has_ds:
                self.spk_pos = p + k
            else:
                self.pos = p + k
                self.spk_pos = p + k
        return aud

    def status(self):
        return {
            "trackName": self.track_name,
            "duration": round(self.total / SR, 2),
            "position": round(self.pos / SR, 2),
            "playing": self.playing,
            "hapticGain": round(self.haptic_gain, 2),
            "audioGain": round(self.audio_gain, 2),
            "balance": round(self.balance, 2),
            "mode": self.mode,
            "route": self.route,
            "loop": self.loop,
        }


# =====================================================================
# MODULE 2: Physics Diesel Tractor & Petrol Engine Simulator
# =====================================================================

ENGINE_PRESETS = {
    "mtz_diesel": {
        "title": "Трактор МТЗ «Беларус» (дизель, 4 цил.)",
        "is_diesel": True, "cylinders": 4, "firing": [0.0, 540.0, 180.0, 360.0],
        "cr": 18.0, "J": 1.35, "idle": 680.0, "catch": 185.0, "flare": 1480.0, "red": 2350.0,
        "st_rpm": 155.0, "st_tq": 215.0, "knock": 0.92, "knk_hz": 1750.0,
        "rattle": 0.85, "rat_hz": 245.0, "exh_cut": 410.0, "exh_res": 86.0,
        "max_spd": 38.0, "clutch_s": 0.88, "gas_s": 0.55,
    },
    "old_2cyl": {
        "title": "Старый дизель-трактор (2 цил., тяжёлый стук)",
        "is_diesel": True, "cylinders": 2, "firing": [0.0, 270.0],
        "cr": 19.5, "J": 1.75, "idle": 500.0, "catch": 155.0, "flare": 1220.0, "red": 1900.0,
        "st_rpm": 135.0, "st_tq": 235.0, "knock": 1.0, "knk_hz": 1380.0,
        "rattle": 1.0, "rat_hz": 195.0, "exh_cut": 340.0, "exh_res": 64.0,
        "max_spd": 28.0, "clutch_s": 0.95, "gas_s": 0.65,
    },
    "petrol_car": {
        "title": "Обычная бензиновая машина (4 цил.)",
        "is_diesel": False, "cylinders": 4, "firing": [0.0, 540.0, 180.0, 360.0],
        "cr": 10.2, "J": 0.55, "idle": 840.0, "catch": 240.0, "flare": 1850.0, "red": 6200.0,
        "st_rpm": 245.0, "st_tq": 140.0, "knock": 0.16, "knk_hz": 2400.0,
        "rattle": 0.18, "rat_hz": 380.0, "exh_cut": 620.0, "exh_res": 118.0,
        "max_spd": 185.0, "clutch_s": 0.55, "gas_s": 0.35,
    },
    "v8_muscle": {
        "title": "Бензиновый V8 (8 цил., рык)",
        "is_diesel": False, "cylinders": 8, "firing": [0.0, 90.0, 270.0, 180.0, 450.0, 360.0, 630.0, 540.0],
        "cr": 10.8, "J": 0.78, "idle": 660.0, "catch": 230.0, "flare": 1950.0, "red": 5800.0,
        "st_rpm": 220.0, "st_tq": 165.0, "knock": 0.28, "knk_hz": 1950.0,
        "rattle": 0.25, "rat_hz": 290.0, "exh_cut": 720.0, "exh_res": 92.0,
        "max_spd": 240.0, "clutch_s": 0.72, "gas_s": 0.45,
    },
}
PRESET_ORDER = ["mtz_diesel", "old_2cyl", "petrol_car", "v8_muscle"]
GEARS = ["R", "N", "1", "2", "3", "4"]
GEAR_RATIOS = {"R": 3.4, "N": 0.0, "1": 3.8, "2": 2.15, "3": 1.38, "4": 0.92}


def _peak(f0, q):
    b, a = signal.iirpeak(max(30.0, min(SR * 0.45, float(f0))), max(0.5, float(q)), fs=SR)
    return b.astype(np.float64), a.astype(np.float64)


class EngineSimModule:
    def __init__(self):
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(2026)
        self.preset_id = "mtz_diesel"
        self.knock_level = 0.92
        self.rattle_level = 0.85
        self.flywheel_scale = 1.0
        self.haptic_gain = 3.4
        self.audio_gain = 0.85
        self.chair_mode = True
        self.require_clutch = True
        self.clutch_stiffness = 0.88
        self.gas_stiffness = 0.55

        self.state = "off"
        self.key_in = False
        self.ignition_on = False
        self.starter_held = False
        self.web_clutch = 0.0
        self.web_throttle = 0.0
        self.clutch = 0.0
        self.throttle = 0.0
        self.gear_idx = 1
        self.speed = 0.0
        self.theta = 0.0
        self.omega = 0.0
        self.battery_v = 12.6
        self.glow_timer = 0.0
        self.crank_time = 0.0
        self.flare_timer = 0.0
        self.stall_timer = 0.0
        self.demo_active = False
        self.demo_t = 0.0
        self.events = []
        self.msg = "Двигатель заглушен. Нажми Крестик (или K), чтобы вставить ключ."

        self.pipe_len = 620
        self.pipe_buf = np.zeros(self.pipe_len, dtype=np.float64)
        self.b_body, self.a_body = signal.butter(2, [38.0, 210.0], btype="bandpass", fs=SR)
        self.zi_body = np.zeros(len(self.a_body) - 1)
        self.b_st, self.a_st = signal.butter(2, [145.0, 520.0], btype="bandpass", fs=SR)
        self.zi_st = np.zeros(len(self.a_st) - 1)
        self.b_hap_hp, self.a_hap_hp = signal.butter(2, 28.0, btype="highpass", fs=SR)
        self.zi_hap_hp = np.zeros(2)
        self.b_hap_lp, self.a_hap_lp = signal.butter(3, 145.0, btype="lowpass", fs=SR)
        self.zi_hap_lp = np.zeros(3)
        self.b_hap_pk, self.a_hap_pk = _peak(86.0, 1.35)
        self.zi_hap_pk = np.zeros(2)
        self.starter_phase = 0.0
        self.glow_phase = 0.0
        self.whine_phase = 0.0
        self.last_fire = [False] * 8
        self.hap_level = 0.0
        self.apply_preset("mtz_diesel")

    def apply_preset(self, pid: str):
        if pid not in ENGINE_PRESETS:
            return
        with self.lock:
            p = ENGINE_PRESETS[pid]
            self.preset_id = pid
            self.knock_level = p["knock"]
            self.rattle_level = p["rattle"]
            self.clutch_stiffness = p["clutch_s"]
            self.gas_stiffness = p["gas_s"]
            self.b_exh, self.a_exh = signal.butter(3, [44.0, p["exh_cut"]], btype="bandpass", fs=SR)
            self.zi_exh = np.zeros(len(self.a_exh) - 1)
            self.b_exh_pk, self.a_exh_pk = _peak(p["exh_res"], 2.3)
            self.zi_exh_pk = np.zeros(2)
            self.b_knk, self.a_knk = _peak(p["knk_hz"], 4.4)
            self.zi_knk = np.zeros(2)
            self.b_knk2, self.a_knk2 = _peak(p["knk_hz"] * 1.78, 5.8)
            self.zi_knk2 = np.zeros(2)
            self.b_rat, self.a_rat = _peak(p["rat_hz"], 3.0)
            self.zi_rat = np.zeros(2)
            self.b_rat2, self.a_rat2 = _peak(p["rat_hz"] * 3.85, 4.8)
            self.zi_rat2 = np.zeros(2)
            self.msg = f"Выбран мотор: {p['title']}"

    def _sfx(self, arr: np.ndarray):
        if len(self.events) < 12:
            self.events.append([arr.astype(np.float32), 0])

    def _sfx_key(self):
        t = np.linspace(0, 0.22, int(SR * 0.22), endpoint=False)
        s = np.zeros_like(t)
        for st, f1, f2, a in ((0.0, 1450, 2900, 0.55), (0.07, 920, 2100, 0.72), (0.14, 580, 1650, 0.85)):
            m = t >= st
            lt = t[m] - st
            s[m] += a * np.exp(-lt * 65.0) * (0.6 * np.sin(2 * np.pi * f1 * lt) + 0.4 * np.sin(2 * np.pi * f2 * lt))
        self._sfx(s * 0.85)

    def _sfx_solenoid(self):
        t = np.linspace(0, 0.14, int(SR * 0.14), endpoint=False)
        s = np.exp(-t * 36.0) * (0.65 * np.sin(2 * np.pi * 88 * t) + 0.35 * np.sin(2 * np.pi * 420 * t))
        self._sfx(np.clip(s * 1.15, -1, 1))

    def _sfx_fail(self):
        t = np.linspace(0, 0.35, int(SR * 0.35), endpoint=False)
        s = np.exp(-t * 9.5) * (0.75 * np.sin(2 * np.pi * 62 * t) + 0.35 * np.sin(2 * np.pi * 185 * t))
        self._sfx(np.clip(s * 1.2, -1, 1))
        self.omega = max(self.omega, 9.0)
        self.stall_timer = 0.55

    def press_key_starter(self, clutch_now: float):
        with self.lock:
            self.demo_active = False
            if not self.key_in:
                self.key_in = True
                self.ignition_on = True
                self.state = "key_on"
                self.glow_timer = 1.5 if ENGINE_PRESETS[self.preset_id]["is_diesel"] else 0.7
                self._sfx_key()
                self.msg = "Ключ вставлен! Зажми L2 (сцепление) и удерживай Крестик (или K) для стартера."
                return
            if self.state in ("key_on", "stalled", "stopping"):
                if self.require_clutch and clutch_now < 0.55:
                    self._sfx_fail()
                    self.msg = "Не выжато сцепление! Зажми левый курок L2 (или C) и жми Крестик!"
                    return
                self.state = "cranking"
                self.starter_held = True
                self.crank_time = 0.0
                self._sfx_solenoid()
                self.msg = "Стартер крутит… Держи Крестик до подхвата!"

    def release_starter(self):
        with self.lock:
            if self.starter_held:
                self.starter_held = False
                if self.state == "cranking":
                    rpm = self.omega * 60.0 / (2 * math.pi)
                    if rpm < ENGINE_PRESETS[self.preset_id]["catch"]:
                        self.state = "key_on"
                        self.msg = "Рано отпустил стартер — мотор не схватил."

    def turn_off(self):
        with self.lock:
            self.demo_active = False
            self.starter_held = False
            if self.state in ("running", "cranking", "key_on", "stalled"):
                self.ignition_on = False
                self._sfx_key()
                if self.omega > 4.0:
                    self.state = "stopping"
                    self.msg = "Глушим двигатель…"
                else:
                    self.key_in = False
                    self.state = "off"
                    self.msg = "Ключ вынут."

    def shift(self, delta: int):
        with self.lock:
            ni = max(0, min(len(GEARS) - 1, self.gear_idx + delta))
            if ni != self.gear_idx:
                if self.state == "running" and self.clutch < 0.45 and GEARS[ni] != "N":
                    self._sfx_fail()
                    self.msg = "Хруст коробки! Для передачи выжми сцепление L2!"
                    return
                self.gear_idx = ni
                self._sfx_key()
                self.msg = f"Передача: {GEARS[self.gear_idx]}"

    def start_demo(self):
        with self.lock:
            self.demo_active = True
            self.demo_t = 0.0
            self.gear_idx = 1
            self.speed = 0.0
            self.omega = 0.0
            self.theta = 0.0
            self.key_in = True
            self.ignition_on = True
            self.starter_held = False
            self.state = "key_on"
            self.glow_timer = 1.4
            self._sfx_key()
            self.msg = "Авто-сценарий: вставили ключ, греем свечи накала…"

    def _step_demo(self, dt: float):
        if not self.demo_active:
            return None, None
        t = self.demo_t
        self.demo_t += dt
        dc = 1.0 if 1.3 <= t <= 4.4 else 0.0
        dt_gas = 0.0
        if 1.45 <= t < 3.55 and self.state in ("key_on", "cranking"):
            if self.state == "key_on":
                self.state = "cranking"
                self.starter_held = True
                self.crank_time = 0.0
                self._sfx_solenoid()
                self.msg = "Авто-сценарий: крутим стартер…"
        elif t >= 3.55 and self.starter_held:
            self.starter_held = False
        if 6.8 <= t < 8.6:
            dt_gas = min(0.95, (t - 6.8) / 0.55)
        elif 9.3 <= t < 10.6:
            dt_gas = 0.72
        elif t >= 10.6 and self.state == "running":
            self.ignition_on = False
            self.state = "stopping"
            self._sfx_key()
            self.msg = "Авто-сценарий: потихонечку глушим двигатель…"
        elif t >= 15.0 and self.omega < 1.0:
            self.demo_active = False
            self.key_in = False
            self.state = "off"
            self.msg = "Готово! Попробуй завести сам: L2 + Крестик + R2."
        return dc, dt_gas

    def render(self, n: int, hid_l2: float, hid_r2: float):
        with self.lock:
            p = ENGINE_PRESETS[self.preset_id]
            dt_b = n / SR
            dc, dg = self._step_demo(dt_b)
            self.clutch = dc if dc is not None else max(hid_l2, self.web_clutch)
            self.throttle = dg if dg is not None else max(hid_r2, self.web_throttle)
            if self.glow_timer > 0:
                self.glow_timer = max(0.0, self.glow_timer - dt_b)
            if self.flare_timer > 0:
                self.flare_timer = max(0.0, self.flare_timer - dt_b)
            if self.stall_timer > 0:
                self.stall_timer = max(0.0, self.stall_timer - dt_b)

            sub = 8
            dt_s = dt_b / sub
            cyls = p["cylinders"]
            fires = [math.radians(a) for a in p["firing"]]
            four_pi = 4.0 * math.pi
            J = p["J"] * max(0.45, min(2.2, self.flywheel_scale))
            idle = p["idle"]
            red = p["red"]
            is_d = p["is_diesel"]

            th_h = np.empty(sub + 1)
            om_h = np.empty(sub + 1)
            tq_h = np.empty(sub)
            th_h[0] = self.theta
            om_h[0] = self.omega
            exh_imp = []

            gname = GEARS[self.gear_idx]
            gratio = GEAR_RATIOS[gname]
            engaged = (gname != "N") and (self.clutch < 0.72)
            bite = max(0.0, min(1.0, (0.72 - self.clutch) / 0.50)) if gname != "N" else 0.0

            for s in range(sub):
                rpm = self.omega * 60.0 / (2 * math.pi)
                t_gas = 0.0
                t_comp = 0.0
                for ci in range(cyls):
                    ang = (self.theta - fires[ci]) % four_pi
                    d_tdc = ang if ang < 2 * math.pi else ang - four_pi
                    cb = math.exp(-((d_tdc + 0.28) / 0.42) ** 2)
                    eb = math.exp(-((d_tdc - 0.34) / 0.48) ** 2)
                    t_comp += (p["cr"] / 12.0) * 18.0 * (eb - 1.25 * cb) / cyls * 4.0

                    delay = 0.14 if is_d else 0.06
                    if self.state == "cranking" and rpm > 90.0:
                        prob = min(0.92, 0.35 + self.crank_time * 0.38)
                        fuel_on = (self.crank_time > 0.55) and (self.rng.random() < prob)
                    elif self.state == "running":
                        fuel_on = True
                    else:
                        fuel_on = False

                    fired_now = (delay <= ang < delay + 0.45)
                    if fired_now and not self.last_fire[ci] and fuel_on:
                        self.last_fire[ci] = True
                        gov = max(0.0, min(1.0, (idle - rpm) / (idle * 0.45)))
                        if self.flare_timer > 0 and rpm < p["flare"] * (0.45 + 0.55 * (self.flare_timer / 1.8)):
                            gov = max(gov, 0.92)
                        rc = 1.0 if rpm < red else max(0.0, 1.0 - (rpm - red) / 220.0)
                        fa = min(1.65, (0.38 + 1.25 * self.throttle + 0.95 * gov)) * rc
                        exh_imp.append((s / sub, fa, ci))
                    elif not fired_now:
                        self.last_fire[ci] = False

                    if fuel_on:
                        gov = max(0.0, min(1.0, (idle - rpm) / (idle * 0.45)))
                        if self.flare_timer > 0 and rpm < p["flare"] * (0.45 + 0.55 * (self.flare_timer / 1.8)):
                            gov = max(gov, 0.92)
                        rc = 1.0 if rpm < red else max(0.0, 1.0 - (rpm - red) / 220.0)
                        fa = min(1.65, (0.38 + 1.25 * self.throttle + 0.95 * gov)) * rc
                        bs = math.exp(-((ang - (0.34 if is_d else 0.40)) / (0.36 if is_d else 0.52)) ** 2)
                        t_gas += fa * bs * (340.0 / cyls) * 4.0

                    if self.state in ("stopping", "cranking") and not fuel_on and abs(self.omega) > 2.2:
                        if 0.05 <= ang < 0.48 and not self.last_fire[ci]:
                            self.last_fire[ci] = True
                            exh_imp.append((s / sub, min(1.0, abs(self.omega) / 28.0) * (p["cr"] / 18.0) * 0.72, -1 - ci))

                t_st = 0.0
                if self.state == "cranking":
                    self.crank_time += dt_s
                    wf = p["st_rpm"] * 1.45 * 2 * math.pi / 60.0
                    t_st = max(0.0, p["st_tq"] * (1.0 - self.omega / max(1.0, wf)))
                    self.battery_v = max(8.9, 11.4 - 1.6 * (t_st / max(1.0, p["st_tq"])))
                    if self.crank_time > 1.25 and rpm >= p["catch"]:
                        self.state = "running"
                        self.flare_timer = 1.8
                        self.starter_held = False
                        self.msg = "Двигатель подхватил и завёлся!"
                else:
                    self.battery_v = min(14.1 if self.state == "running" else 12.6, self.battery_v + dt_s * 2.5)

                t_fr = 10.0 + (0.48 if self.state == "stopping" else 0.145) * self.omega + 0.00028 * self.omega * self.omega
                t_ld = 0.0
                if engaged:
                    tspd = (rpm / max(1.0, red)) * (p["max_spd"] / max(0.5, gratio * 0.65))
                    ds = tspd - self.speed
                    t_ld = bite * (18.0 * gratio * 0.25 + max(0.0, ds) * 2.2)
                    self.speed += bite * ds * dt_s * 1.35
                else:
                    self.speed = max(0.0, self.speed - dt_s * 3.8)

                if self.state in ("off", "key_on"):
                    t_gas = 0.0
                    t_comp *= 0.85

                t_net = t_gas + t_st + t_comp - t_fr - t_ld
                if self.state == "off" and abs(self.omega) < 0.8:
                    self.omega *= 0.82
                else:
                    self.omega = max(-12.0, min((red + 450) * 2 * math.pi / 60.0, self.omega + (t_net / J) * dt_s))

                if self.state == "running" and engaged and self.omega * 60.0 / (2 * math.pi) < idle * 0.32 and self.flare_timer <= 0:
                    self.state = "stalled"
                    self._sfx_fail()
                    self.msg = "Заглох под нагрузкой! Выжми L2 и жми Крестик."
                if self.state == "stopping" and abs(self.omega) < 0.35:
                    self.omega = 0.0
                    if not self.demo_active:
                        self.state = "off"
                        self.key_in = False
                        self.msg = "Двигатель заглох."

                self.theta = (self.theta + self.omega * dt_s) % four_pi
                th_h[s + 1] = self.theta
                om_h[s + 1] = self.omega
                tq_h[s] = t_gas + t_comp

            xs = np.linspace(0.0, sub, n, endpoint=False)
            grid = np.arange(sub + 1, dtype=np.float64)
            om48 = np.interp(xs, grid, om_h)
            rpm48 = np.abs(om48) * 60.0 / (2 * math.pi)
            tq48 = np.interp(np.linspace(0.0, sub - 1, n), np.arange(sub), tq_h)
            th48 = np.interp(xs, grid, np.unwrap(th_h))
            tl = np.arange(n, dtype=np.float64) / SR

            exh_exc = np.zeros(n)
            knk_exc = np.zeros(n)
            rat_exc = np.zeros(n)
            hap_p = np.zeros(n)
            plen = min(n, 420)
            pt = np.linspace(0.0, 1.0, plen)
            psh = (np.sin(np.pi * pt) ** 0.75) * np.exp(-pt * 2.1)

            for frac, stg, ci in exh_imp:
                idx = int(min(n - 1, max(0, frac * n)))
                ic = ci < 0
                cn = abs(ci)
                ei = min(n, idx + plen)
                sl = ei - idx
                exh_exc[idx:ei] += stg * (0.86 + 0.24 * (cn % 2)) * psh[:sl] * (0.7 if ic else 1.0)
                if not ic:
                    ke = min(n, idx + 110)
                    ke_v = np.exp(-np.linspace(0, 1, ke - idx) * 4.5)
                    knk_exc[idx:ke] += stg * (0.82 + 0.36 * self.rng.random()) * self.knock_level * ke_v * 0.48
                    rat_exc[idx:ke] += stg * self.rattle_level * (0.75 + 0.55 * self.rng.random()) * ke_v * 0.52
                hap_p[idx:ei] += stg * (0.9 + 0.2 * (1 if cn % 2 == 0 else -1)) * psh[:sl] * (0.75 if ic else 1.0)

            gn = self.rng.standard_normal(n)
            famp = np.clip((rpm48 / max(1.0, red)) * (0.18 + 0.42 * self.throttle), 0.0, 0.65)
            br = (0.34 * np.sin(th48 * (cyls * 0.5)) + 0.20 * np.sin(th48 * cyls + 0.6) + 0.14 * np.sin(th48 * (cyls * 1.5) + 1.2)) * np.clip(rpm48 / 320.0, 0, 1)
            ein = exh_exc * 1.45 + br * (0.48 + 0.40 * self.throttle) + gn * famp * 0.32
            ebp, self.zi_exh = signal.lfilter(self.b_exh, self.a_exh, ein, zi=self.zi_exh)
            epk, self.zi_exh_pk = signal.lfilter(self.b_exh_pk, self.a_exh_pk, ein, zi=self.zi_exh_pk)
            blo, self.zi_body = signal.lfilter(self.b_body, self.a_body, ein * 1.55, zi=self.zi_body)
            edry = blo * 1.25 + ebp * 0.85 + epk * 1.35

            # Safe pipe delay when n <= pipe_len
            cat = np.concatenate([self.pipe_buf, edry])
            pdel = cat[:n]
            self.pipe_buf = cat[-self.pipe_len:].copy()
            exh_s = np.tanh((edry + 0.38 * pdel) * 1.65) * 0.90

            ksrc = knk_exc * 2.85 + gn * np.clip(knk_exc, 0, 1) * 0.55
            k1, self.zi_knk = signal.lfilter(self.b_knk, self.a_knk, ksrc, zi=self.zi_knk)
            k2, self.zi_knk2 = signal.lfilter(self.b_knk2, self.a_knk2, ksrc * 0.8, zi=self.zi_knk2)
            knk_s = np.tanh((k1 * 1.15 + k2 * 0.48) * (1.45 if is_d else 0.35)) * (0.68 if is_d else 0.16)

            lug = np.clip(1.65 - rpm48 / max(1.0, idle * 2.3), 0.38, 1.65)
            rin = rat_exc * 2.45 * lug + gn * (np.abs(tq48) * 0.0032 + 0.024 * np.clip(rpm48 / 500.0, 0, 1)) * self.rattle_level
            r1, self.zi_rat = signal.lfilter(self.b_rat, self.a_rat, rin, zi=self.zi_rat)
            r2, self.zi_rat2 = signal.lfilter(self.b_rat2, self.a_rat2, rin, zi=self.zi_rat2)
            rat_s = np.tanh((r1 * 1.05 + r2 * 0.55) * 1.65) * 0.62

            st_s = np.zeros(n)
            if self.state == "cranking":
                sf = 128.0 + rpm48 * 1.05
                sp = self.starter_phase + 2 * math.pi * np.cumsum(sf) / SR
                self.starter_phase = float(sp[-1] % (2 * math.pi))
                saw = ((sp / math.pi) % 2.0) - 1.0
                cc = 0.55 + 0.45 * np.abs(np.cos(th48 * (cyls * 0.5)))
                stf, self.zi_st = signal.lfilter(self.b_st, self.a_st, (saw * 0.65 + gn * 0.72) * cc, zi=self.zi_st)
                st_s = np.tanh(stf * 2.1) * 0.58

            gl_s = np.zeros(n)
            if self.glow_timer > 0 and self.state == "key_on":
                gp = self.glow_phase + 2 * math.pi * (100.0 if is_d else 240.0) * tl
                self.glow_phase = float(gp[-1] % (2 * math.pi))
                gl_s = 0.04 * np.sin(gp) * min(1.0, self.glow_timer * 2.0)

            sfx_s = np.zeros(n)
            alive = []
            for b, o in self.events:
                rm = len(b) - o
                if rm > 0:
                    tk = min(rm, n)
                    sfx_s[:tk] += b[o:o + tk]
                    if o + tk < len(b):
                        alive.append([b, o + tk])
            self.events = alive

            am = np.tanh((exh_s * 0.88 + knk_s * 0.85 + rat_s * 0.78 + st_s + gl_s + sfx_s) * 1.15) * 0.92
            aud = np.stack([
                np.clip((am + rat_s * 0.09) * self.audio_gain, -0.98, 0.98),
                np.clip((am - rat_s * 0.09) * self.audio_gain, -0.98, 0.98),
            ], axis=1).astype(np.float32)

            hraw = (tq48 / 95.0) * 0.72 + hap_p * 12.0 + sfx_s * 1.35 + st_s * 0.65
            hhp, self.zi_hap_hp = signal.lfilter(self.b_hap_hp, self.a_hap_hp, hraw, zi=self.zi_hap_hp)
            hlp, self.zi_hap_lp = signal.lfilter(self.b_hap_lp, self.a_hap_lp, hhp, zi=self.zi_hap_lp)
            hpk, self.zi_hap_pk = signal.lfilter(self.b_hap_pk, self.a_hap_pk, hlp, zi=self.zi_hap_pk)
            hbody = hlp * 0.95 + hpk * 1.35 + rat_s * 0.18
            drv = self.haptic_gain * 1.35
            hl = np.clip(np.tanh(hbody * drv) * 1.09, -0.99, 0.99)
            if self.chair_mode:
                hr = hl
            else:
                rk = np.sin(th48)
                hl = np.clip(np.tanh((hbody * (0.65 + 0.35 * rk) + sfx_s * 1.2) * drv) * 1.09, -0.99, 0.99)
                hr = np.clip(np.tanh((hbody * (0.65 - 0.35 * rk) + sfx_s * 1.2) * drv) * 1.09, -0.99, 0.99)
            hap = np.stack([hl, hr], axis=1).astype(np.float32)
            self.hap_level = float(np.sqrt(np.mean(hl * hl) + 1e-12))
            return hap, aud

    def compute_hid_output(self):
        st = self.state
        rpm = self.omega * 60.0 / (2 * math.pi)
        p = ENGINE_PRESETS[self.preset_id]
        vib_hz = max(12, min(85, int(rpm / 60.0 * p["cylinders"] * 0.5)))
        cranking = st == "cranking"
        stalled = st == "stalled" and self.stall_timer > 0

        ls = self.clutch_stiffness
        if ls <= 0.02:
            tl = trig_off()
        elif cranking or stalled:
            a = max(2, min(8, int(round(ls * 8))))
            tl = trig_vib_zones([0, max(1, a - 2), a, a, a, max(1, a - 1), 1, 1, 1, 0], 16 if stalled else 22)
        else:
            b = max(1, min(7, int(round(ls * 6))))
            z = [0, max(1, b - 1), b, b, b, min(8, b + 2), min(8, b + 1), max(1, b - 1), max(1, b - 2), max(1, b - 2)]
            tl = trig_vib_zones(z, vib_hz) if (self.hap_level > 0.45 and st == "running") else trig_feedback_zones(z)

        rs = self.gas_stiffness
        if rs <= 0.02:
            tr = trig_off()
        elif cranking:
            a = max(2, min(7, int(round(rs * 7))))
            tr = trig_vib_zones([0, 1] + [a] * 8, 20)
        else:
            z = [0] + [max(1, min(8, int(round((0.45 + 0.55 * (i / 9.0)) * rs * 8.0)))) for i in range(1, 10)]
            tr = trig_vib_zones(z, vib_hz) if (self.hap_level > 0.60 and st == "running") else trig_feedback_zones(z)

        if st == "off":
            rgb = (20, 40, 120)
        elif st == "key_on":
            rgb = (255, 140, 0)
        elif st == "cranking":
            rgb = (255, 220, 40)
        elif st == "running":
            r = min(1.0, rpm / max(1.0, p["red"]))
            rgb = (int(30 + 225 * r), int(230 - 150 * r), 30)
        elif st == "stalled":
            rgb = (255, 20, 20)
        else:
            rgb = (150, 70, 20)
        return tl, tr, rgb

    def status(self):
        return {
            "presetId": self.preset_id,
            "state": self.state,
            "rpm": round(max(0.0, self.omega * 60.0 / (2 * math.pi))),
            "gear": GEARS[self.gear_idx],
            "speedKmh": round(self.speed, 1),
            "clutch": round(self.clutch, 3),
            "throttle": round(self.throttle, 3),
            "batteryV": round(self.battery_v, 1),
            "knockLevel": round(self.knock_level, 2),
            "rattleLevel": round(self.rattle_level, 2),
            "flywheelScale": round(self.flywheel_scale, 2),
            "hapticGain": round(self.haptic_gain, 2),
            "audioGain": round(self.audio_gain, 2),
            "chairMode": self.chair_mode,
            "requireClutch": self.require_clutch,
            "clutchStiffness": round(self.clutch_stiffness, 2),
            "gasStiffness": round(self.gas_stiffness, 2),
            "message": self.msg,
        }


# =====================================================================
# MODULE 3: Table-Knock Haptic Reactor (6 modes)
# =====================================================================

KNOCK_MODES = ["seismic", "pingpong", "mimic", "reactor", "ghost", "voice"]


def _gen_hit(strength: float, pan: float = 0.0, pitch: float = 1.0, long_b: bool = False):
    s = max(0.15, min(1.0, float(strength)))
    dur = (0.55 if long_b else 0.30) + 0.22 * s
    t = np.arange(int(SR * dur), dtype=np.float32) / SR
    f = (46.0 if not long_b else 36.0) * pitch + ((120.0 if not long_b else 105.0) - (46.0 if not long_b else 36.0)) * pitch * np.exp(-t * (14.0 if not long_b else 6.0))
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1.0, t / 0.005) * np.exp(-t * (6.2 if not long_b else 3.1))
    body = 0.78 * np.sin(ph) + 0.22 * np.sin(2.0 * ph + 0.4)
    clk = np.exp(-t * 95.0) * np.sin(2.0 * np.pi * 240.0 * pitch * t) * 0.45
    mh = (body * env + clk * 0.4) * (0.55 + 0.65 * s)
    ma = (body * env * 0.72 + clk * 0.65) * (0.45 + 0.55 * s)
    gl = 1.0 - max(0.0, pan) * 0.85
    gr = 1.0 - max(0.0, -pan) * 0.85
    return np.stack([mh * gl, mh * gr], axis=1).astype(np.float32), np.stack([ma * gl, ma * gr], axis=1).astype(np.float32)


def _gen_boom():
    dur = 1.7
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng()
    f = 34.0 + 82.0 * np.exp(-t * 3.8) + 12.0 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 1.5)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1.0, t / 0.008) * np.exp(-t * 1.75)
    ns = rng.standard_normal(n).astype(np.float32)
    sos = signal.butter(3, [32.0, 140.0], btype="bandpass", fs=SR, output="sos")
    sn = signal.sosfilt(sos, ns).astype(np.float32) * 3.2
    hm = (np.sin(ph) * 0.85 + sn * 0.55) * env * 1.45
    am = np.tanh((np.sin(ph) * 0.65 + sn * 0.25) * env * 1.35) * 0.90
    return np.stack([hm, hm], axis=1).astype(np.float32), np.stack([am, am], axis=1).astype(np.float32)


def _gen_ghost(strength: float, pan: float):
    t = np.arange(int(SR * 0.28), dtype=np.float32) / SR
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 14.0)
    mh = env * (0.78 * np.sin(2 * np.pi * 68 * t) + 0.28 * np.sin(2 * np.pi * 136 * t)) * (0.75 + 0.45 * strength)
    ma = env * (0.55 * np.sin(2 * np.pi * 68 * t) + 0.45 * np.sin(2 * np.pi * 195 * t) * np.exp(-t * 12)) * 0.85
    gl = 1.0 - max(0.0, pan) * 0.88
    gr = 1.0 - max(0.0, -pan) * 0.88
    return np.stack([mh * gl, mh * gr], axis=1).astype(np.float32), np.stack([ma * gl, ma * gr], axis=1).astype(np.float32)


class KnockReactorModule:
    def __init__(self):
        self.lock = threading.RLock()
        self.mode = "seismic"
        self.sensor = "hybrid"
        self.sensitivity = 0.58
        self.haptic_gain = 4.2
        self.audio_gain = 0.45
        self.blank_ms = 230
        self.chair_sync = True
        self.listening = True

        self.hap_voices = []
        self.aud_voices = []
        self.scheduled = []
        self.last_out_t = 0.0
        self.out_rms = 0.0
        self.mic_level = 0.0
        self.imu_level = 0.0
        self.last_knock_t = 0.0
        self.knock_count = 0
        self.charge = 0
        self.charge_decay = 0.0
        self.mimic_pat = []
        self.ghost_buf = []
        self.flash_until = 0.0
        self.flash_rgb = (255, 90, 20)
        self.trig_until = 0.0
        self.trig_hz = 30
        self.msg = "Постучи по столу или по джойстику!"
        self._mic_prev = 0.0
        self._v_ring = np.zeros((BLOCK, 2), dtype=np.float32)
        self._v_pos = 0
        self._v_phase = 0.0

    def _enqueue(self, h, a):
        with self.lock:
            if len(self.hap_voices) > 14:
                self.hap_voices.pop(0)
            if len(self.aud_voices) > 14:
                self.aud_voices.pop(0)
            self.hap_voices.append([h, 0])
            self.aud_voices.append([a, 0])
            self.last_out_t = max(self.last_out_t, time.monotonic() + len(h) / SR)

    def _blanked(self, now: float) -> bool:
        return self.out_rms > 0.08 or now < (self.last_out_t + self.blank_ms / 1000.0)

    def on_imu(self, jerk: float, now: float):
        self.imu_level = max(jerk, self.imu_level * 0.85)
        if not self.listening or self.sensor not in ("hybrid", "imu") or self.mode == "voice":
            return
        if self._blanked(now):
            return
        thr = 0.55 * ((1.0 - self.sensitivity) ** 1.35) + 0.045
        if jerk >= thr and (now - self.last_knock_t) > 0.11:
            self.trigger(min(1.0, (jerk - thr) / max(0.08, thr * 2.2) + 0.35), "IMU")

    def on_mic(self, mono: np.ndarray, is_ds_mic: bool):
        now = time.monotonic()
        pk = float(np.max(np.abs(mono)))
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        self.mic_level = max(pk, self.mic_level * 0.78)
        if not self.listening or self.sensor not in ("hybrid", "mic"):
            self._mic_prev = rms
            return
        if self.mode == "voice":
            gate = 0.18 * (1.05 - self.sensitivity) + (0.22 if is_ds_mic and self.out_rms > 0.5 else 0.0)
            if rms > gate:
                amp = min(1.0, (rms - gate) / max(0.05, 0.32 - gate * 0.5))
                t = np.arange(BLOCK, dtype=np.float32) / SR
                ph = self._v_phase + 2 * np.pi * (68.0 + 35.0 * amp) * t
                self._v_phase = float(ph[-1] % (2 * np.pi))
                w = (0.75 * np.sin(ph) + 0.25 * np.sin(2 * ph)) * amp * 1.15
                with self.lock:
                    self._v_ring = np.stack([w, w], axis=1).astype(np.float32)
                    self._v_pos = BLOCK
            self._mic_prev = rms
            return
        if self._blanked(now):
            self._mic_prev = rms
            return
        thr = 0.42 * ((1.0 - self.sensitivity) ** 1.65) + 0.025
        if pk >= thr and (pk - self._mic_prev * 1.6) > thr * 0.45 and (now - self.last_knock_t) > 0.11:
            self.trigger(min(1.0, (pk - thr) / max(0.08, 0.55 - thr * 0.5) + 0.35), "микрофон")
        self._mic_prev = rms * 0.65 + self._mic_prev * 0.35

    def trigger(self, strength: float, src: str = "кнопка"):
        now = time.monotonic()
        s = max(0.2, min(1.0, float(strength)))
        with self.lock:
            self.last_knock_t = now
            self.knock_count += 1
            m = self.mode
            if m == "seismic":
                pan = 0.0 if self.chair_sync else (0.25 if self.knock_count % 2 == 0 else -0.25)
                h, a = _gen_hit(s, pan, 1.08 - 0.25 * s, s > 0.72)
                self._enqueue(h, a)
                self.flash_rgb = (255, int(190 * (1 - s)), 20)
                self.flash_until = now + 0.28
                self.trig_hz = int(22 + 30 * s)
                self.trig_until = now + 0.22
                self.msg = f"БАБАХ ({src}, {int(s*100)}%)!"
            elif m == "pingpong":
                pans = [-0.65, 0.65, -0.65, 0.65, 0.0] if self.chair_sync else [-0.95, 0.95, -0.95, 0.95, 0.0]
                for i in range(5):
                    dec = s * (0.84 ** i)
                    pt = 1.15 - 0.11 * i
                    if i == 0:
                        self._enqueue(*_gen_hit(dec, pans[0], pt))
                    else:
                        self.scheduled.append((now + i * 0.175, "hit", dec, pans[i], pt))
                self.flash_rgb = (40, 220, 255)
                self.flash_until = now + 0.75
                self.trig_until = now + 0.30
                self.msg = "Эхо-перекат: 5 ударов лево-право!"
            elif m == "mimic":
                self.mimic_pat.append((now, s))
                self.mimic_pat = self.mimic_pat[-16:]
                h, a = _gen_hit(0.22, 0.0, 1.55)
                self._enqueue(h * 0.45, a * 0.35)
                self.flash_rgb = (80, 255, 130)
                self.flash_until = now + 0.12
                self.msg = f"Ритм ({len(self.mimic_pat)} стук.) — пауза 0.9с и джойстик повторит!"
            elif m == "reactor":
                self.charge += 1
                self.charge_decay = now + 4.5
                if self.charge < 5:
                    lv = self.charge / 5.0
                    self._enqueue(*_gen_hit(0.45 + 0.55 * lv, 0.0, 0.82 + 0.45 * lv))
                    self.flash_rgb = (int(60 + 195 * lv), int(210 * (1 - lv)), int(255 * (1 - lv)))
                    self.flash_until = now + 0.4
                    self.trig_hz = int(18 + 38 * lv)
                    self.trig_until = now + 0.25
                    self.msg = f"Заряд реактора: {self.charge} / 5!"
                else:
                    self.charge = 0
                    self._enqueue(*_gen_boom())
                    self.flash_rgb = (255, 20, 10)
                    self.flash_until = now + 1.5
                    self.trig_hz = 48
                    self.trig_until = now + 1.25
                    self.msg = "ДЕТОНАЦИЯ РЕАКТОРА!! БУМ!!"
            elif m == "ghost":
                self.ghost_buf.append((now, s))
                self.ghost_buf = self.ghost_buf[-10:]
                self.flash_rgb = (120, 50, 220)
                self.flash_until = now + 0.12
                self.msg = f"Стук {len(self.ghost_buf)}… жди ответа изнутри стола!"

    def tick(self):
        now = time.monotonic()
        with self.lock:
            ready = [x for x in self.scheduled if x[0] <= now]
            if ready:
                self.scheduled = [x for x in self.scheduled if x[0] > now]
                for _, k, s, pan, pt in ready:
                    self._enqueue(*(_gen_ghost(s, pan) if k == "ghost" else _gen_hit(s, pan, pt, s > 0.8)))
                    self.flash_until = max(self.flash_until, now + 0.16)
                    self.trig_until = max(self.trig_until, now + 0.14)
            if self.mode == "mimic" and self.mimic_pat and now - self.mimic_pat[-1][0] >= 0.88:
                pat = list(self.mimic_pat)
                self.mimic_pat.clear()
                t0 = pat[0][0]
                for i, (kt, ks) in enumerate(pat):
                    pan = 0.0 if self.chair_sync else (-0.8 if i % 2 == 0 else 0.8)
                    self.scheduled.append((now + 0.15 + (kt - t0), "hit", min(1.0, ks * 1.15), pan, 1.0))
                self.msg = f"Повторяю твой ритм ({len(pat)} ударов)!"
            if self.mode == "ghost" and self.ghost_buf and now - self.ghost_buf[-1][0] >= 0.95:
                cnt = len(self.ghost_buf)
                self.ghost_buf.clear()
                for i in range(cnt):
                    self.scheduled.append((now + 0.25 + i * 0.42, "ghost", 0.95, -0.85 if i % 2 == 0 else 0.85, 1.0))
                self.msg = f"Из стола стучат в ответ: {cnt} раза…"
            if self.charge > 0 and now > self.charge_decay:
                self.charge = 0
                self.msg = "Реактор остыл (0 / 5)."

    def render_hap(self, n: int):
        h = np.zeros((n, 2), dtype=np.float32)
        with self.lock:
            alive = []
            for hb, o in self.hap_voices:
                rm = len(hb) - o
                if rm > 0:
                    k = min(rm, n)
                    h[:k] += hb[o:o + k]
                    if o + k < len(hb):
                        alive.append([hb, o + k])
            self.hap_voices = alive
            if self.mode == "voice" and self._v_pos > 0:
                k = min(n, self._v_pos)
                h[:k] += self._v_ring[:k]
                self._v_pos = 0
        out = np.clip(np.tanh(h * self.haptic_gain * 1.15) * 1.09, -0.99, 0.99)
        self.out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        return out

    def render_aud(self, n: int):
        a = np.zeros((n, 2), dtype=np.float32)
        with self.lock:
            alive = []
            for ab, o in self.aud_voices:
                rm = len(ab) - o
                if rm > 0:
                    k = min(rm, n)
                    a[:k] += ab[o:o + k]
                    if o + k < len(ab):
                        alive.append([ab, o + k])
            self.aud_voices = alive
        return np.clip(a * self.audio_gain, -0.95, 0.95) if self.audio_gain > 0.01 else np.zeros((n, 2), dtype=np.float32)

    def compute_hid_output(self):
        now = time.monotonic()
        if now < self.flash_until:
            rgb = self.flash_rgb
        elif self.mode == "reactor" and self.charge > 0:
            lv = self.charge / 5.0
            rgb = (int(60 + 195 * lv), int(180 * (1 - lv)), int(220 * (1 - lv)))
        else:
            rgb = (30, 180, 255)
        if now < self.trig_until:
            t = trig_simple_vib(7, self.trig_hz)
            return t, t, rgb
        if self.mode == "reactor" and self.charge > 0:
            t = trig_simple_feedback(min(8, self.charge * 2))
            return t, t, rgb
        return trig_off(), trig_off(), rgb

    def status(self):
        return {
            "mode": self.mode, "sensor": self.sensor, "sensitivity": round(self.sensitivity, 2),
            "hapticGain": round(self.haptic_gain, 2), "audioGain": round(self.audio_gain, 2),
            "blankMs": int(self.blank_ms), "chairSync": self.chair_sync, "listening": self.listening,
            "micLevel": round(min(1.0, self.mic_level), 3), "imuLevel": round(min(1.0, self.imu_level), 3),
            "knockCount": self.knock_count, "charge": self.charge, "message": self.msg,
        }


# =====================================================================
# UNIFIED 3-IN-1 LAB SERVER
# =====================================================================

class DualSenseLabApp:
    def __init__(self):
        self.active_tab = "player"  # "player" | "engine" | "knock"
        self.player = MusicPlayerModule()
        self.engine = EngineSimModule()
        self.knock = KnockReactorModule()

        self.ds_idx = None
        self.ds_name = "Не найден"
        self.spk_idx = None
        self.spk_name = "Не найдены"
        self.mic_idx = None
        self.mic_sr = 44100
        self.mic_name = "Не выбран"
        self.mic_is_ds = False
        self.available_mics = []

        self.ds_stream = None
        self.spk_stream = None
        self.mic_stream = None
        self._eng_fifo = collections.deque(maxlen=4)
        self._eng_left = np.zeros((0, 2), dtype=np.float32)
        self._aud_lock = threading.Lock()
        self._stop = False
        self.http_server = None

        self.hid = DualSenseHID(on_button=self._on_btn, on_imu_jerk=self._on_imu)
        self.rescan_devices()
        self._ctrl_th = threading.Thread(target=self._ctrl_loop, daemon=True)
        self._ctrl_th.start()

    def set_tab(self, tab: str):
        if tab not in ("player", "engine", "knock"):
            return
        if tab != self.active_tab:
            # Quietly pause other modules so they NEVER clash!
            if self.active_tab == "player":
                self.player.playing = False
            elif self.active_tab == "engine":
                self.engine.turn_off()
            with self._aud_lock:
                self._eng_fifo.clear()
                self._eng_left = np.zeros((0, 2), dtype=np.float32)
            self.player.spk_pos = self.player.pos
            self.active_tab = tab
            self.hid.reset_triggers()

    def _on_imu(self, jerk: float, now: float):
        if self.active_tab == "knock":
            self.knock.on_imu(jerk, now)

    def _on_btn(self, btn: str):
        if self.active_tab == "engine":
            if btn == "cross":
                self.engine.press_key_starter(self.hid.l2)
            elif btn == "triangle":
                self.engine.turn_off()
            elif btn == "circle":
                self.engine.start_demo()
            elif btn == "square":
                i = PRESET_ORDER.index(self.engine.preset_id)
                self.engine.apply_preset(PRESET_ORDER[(i + 1) % len(PRESET_ORDER)])
            elif btn == "l1":
                self.engine.shift(-1)
            elif btn == "r1":
                self.engine.shift(1)
        elif self.active_tab == "knock":
            if btn == "cross":
                i = KNOCK_MODES.index(self.knock.mode)
                self.knock.mode = KNOCK_MODES[(i + 1) % len(KNOCK_MODES)]
                self.knock.msg = f"Режим: {self.knock.mode}"
            elif btn == "circle":
                self.knock.trigger(0.95, "DualSense")
            elif btn == "triangle":
                self.knock.listening = not self.knock.listening
            elif btn == "l1":
                self.knock.sensitivity = max(0.05, round(self.knock.sensitivity - 0.08, 2))
            elif btn == "r1":
                self.knock.sensitivity = min(1.0, round(self.knock.sensitivity + 0.08, 2))
        elif self.active_tab == "player":
            if btn == "cross":
                self.player.playing = not self.player.playing
            elif btn == "circle":
                self.player.trigger_test("chair_slam")

    def _ctrl_loop(self):
        while not self._stop:
            if self.active_tab == "engine":
                if not self.hid.cross and self.engine.starter_held and not self.engine.demo_active:
                    self.engine.release_starter()
                tl, tr, rgb = self.engine.compute_hid_output()
                self.hid.set_output(tl, tr, rgb)
            elif self.active_tab == "knock":
                self.knock.tick()
                tl, tr, rgb = self.knock.compute_hid_output()
                self.hid.set_output(tl, tr, rgb)
            else:
                self.hid.set_output(trig_off(), trig_off(), (40, 140, 255))
            time.sleep(0.025)

    def _stop_streams(self):
        for s in (self.mic_stream, self.ds_stream, self.spk_stream):
            if s is not None:
                try:
                    s.stop()
                    s.close()
                except Exception:
                    pass
        self.mic_stream = self.ds_stream = self.spk_stream = None

    def rescan_devices(self, preferred_mic_idx=None):
        self._stop_streams()
        self.ds_idx = self.spk_idx = self.mic_idx = None
        self.ds_name = "Не найден"
        self.spk_name = "Не найдены"
        self.mic_name = "Не выбран"
        self.available_mics = []

        devs = sd.query_devices()
        pref_apis = ("Core Audio",) if IS_MAC else ("Windows WASAPI", "Windows DirectSound", "MME")

        for ha_pref in pref_apis:
            for i, d in enumerate(devs):
                ha = sd.query_hostapis(d["hostapi"])["name"]
                if ha != ha_pref:
                    continue
                nm = d["name"]
                is_ds = ("DualSense" in nm) or ("Wireless Controller" in nm)
                if self.ds_idx is None and d["max_output_channels"] >= 4 and is_ds:
                    self.ds_idx = i
                    self.ds_name = f"{nm} ({ha})"
                if self.spk_idx is None and d["max_output_channels"] >= 2 and not is_ds and "Mapper" not in nm and "Первичный" not in nm:
                    self.spk_idx = i
                    self.spk_name = f"{nm} ({ha})"
                if d["max_input_channels"] > 0 and "Mapper" not in nm and "Первичный" not in nm:
                    self.available_mics.append({
                        "idx": i, "name": nm, "sr": int(d["default_samplerate"]), "isDs": is_ds
                    })
            if self.ds_idx is not None and self.spk_idx is not None:
                break

        chosen = None
        if preferred_mic_idx is not None:
            chosen = next((m for m in self.available_mics if m["idx"] == preferred_mic_idx), None)
        if chosen is None and self.available_mics:
            non_ds = [m for m in self.available_mics if not m["isDs"]]
            chosen = non_ds[0] if non_ds else self.available_mics[0]
        if chosen:
            self.mic_idx = chosen["idx"]
            self.mic_sr = chosen["sr"]
            self.mic_name = chosen["name"]
            self.mic_is_ds = chosen["isDs"]

        self._start_streams()

    def _start_streams(self):
        if self.ds_idx is not None:
            def ds_cb(outdata, frames, ti, st):
                outdata.fill(0)
                tab = self.active_tab
                if tab == "player":
                    hap, aud = self.player.render(frames)
                    outdata[:, 2:4] = hap
                    if self.player.route == "dualsense_all":
                        outdata[:, 0:2] = aud
                elif tab == "engine":
                    hap, aud = self.engine.render(frames, self.hid.l2, self.hid.r2)
                    outdata[:, 2:4] = hap
                    with self._aud_lock:
                        self._eng_fifo.append(aud)
                elif tab == "knock":
                    outdata[:, 2:4] = self.knock.render_hap(frames)

            try:
                self.ds_stream = sd.OutputStream(
                    device=self.ds_idx, samplerate=SR, channels=4, blocksize=BLOCK, dtype="float32", callback=ds_cb
                )
                self.ds_stream.start()
            except Exception as e:
                self.ds_name = f"Ошибка DualSense аудио: {e}"
                self.ds_stream = None

        if self.spk_idx is not None:
            def spk_cb(outdata, frames, ti, st):
                outdata.fill(0)
                tab = self.active_tab
                if tab == "knock":
                    outdata[:, :] = self.knock.render_aud(frames)
                    return
                if tab == "player":
                    if self.player.route != "both":
                        return
                    outdata[:, :] = self.player.render_spk(frames, has_ds=(self.ds_stream is not None))
                    return
                if tab == "engine":
                    if self.ds_stream is not None:
                        filled = 0
                        with self._aud_lock:
                            while filled < frames:
                                if len(self._eng_left) == 0:
                                    if not self._eng_fifo:
                                        break
                                    self._eng_left = self._eng_fifo.popleft()
                                take = min(frames - filled, len(self._eng_left))
                                outdata[filled:filled + take, :] = self._eng_left[:take, :]
                                self._eng_left = self._eng_left[take:]
                                filled += take
                    else:
                        _, aud = self.engine.render(frames, self.hid.l2, self.hid.r2)
                        outdata[:, :] = aud

            try:
                self.spk_stream = sd.OutputStream(
                    device=self.spk_idx, samplerate=SR, channels=2, blocksize=BLOCK, dtype="float32", callback=spk_cb
                )
                self.spk_stream.start()
            except Exception:
                self.spk_stream = None

        if self.mic_idx is not None:
            def mic_cb(indata, frames, ti, st):
                if self.active_tab != "knock":
                    return
                mono = indata[:, 0].astype(np.float32) if indata.ndim > 1 else indata.astype(np.float32)
                self.knock.on_mic(mono, self.mic_is_ds)

            try:
                self.mic_stream = sd.InputStream(
                    device=self.mic_idx, samplerate=self.mic_sr, channels=1, blocksize=512, dtype="float32", callback=mic_cb
                )
                self.mic_stream.start()
            except Exception as e:
                self.mic_name = f"Нет доступа к микрофону ({e})"
                self.mic_stream = None

    def get_status(self):
        return {
            "ok": True,
            "platform": platform.system(),
            "tab": self.active_tab,
            "dualsenseConnected": self.ds_idx is not None,
            "dualsenseName": self.ds_name,
            "speakerName": self.spk_name,
            "hidConnected": self.hid.connected,
            "hidError": self.hid.error,
            "micName": self.mic_name,
            "micIdx": self.mic_idx,
            "mics": self.available_mics,
            "player": self.player.status(),
            "engine": self.engine.status(),
            "knock": self.knock.status(),
        }

    def shutdown(self):
        self._stop = True
        self._stop_streams()
        self.hid.close()


APP = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = urllib.parse.urlparse(self.path).path
        if p in ("/", "/index.html"):
            html = resource_path("index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return
        if p == "/api/status":
            self._json(APP.get_status())
            return
        self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        p = urllib.parse.urlparse(self.path).path
        ln = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(ln) if ln > 0 else b"{}"
        if p == "/api/player/upload":
            try:
                fn = urllib.parse.unquote(self.headers.get("X-Filename", "audio.mp3"))
                APP.set_tab("player")
                APP.player.load_file(fn, raw)
                APP.player.playing = True
                self._json(APP.get_status())
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 500)
            return

        try:
            d = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            d = {}

        try:
            if p == "/api/tab":
                APP.set_tab(str(d.get("tab", "player")))
            elif p == "/api/rescan":
                APP.hid.connect()
                APP.rescan_devices(d.get("mic_idx"))
            elif p == "/api/quit":
                self._json({"ok": True})
                threading.Thread(target=lambda: (time.sleep(0.25), APP.shutdown(), os._exit(0)), daemon=True).start()
                return
            elif p == "/api/player":
                pl = APP.player
                if "playing" in d: pl.playing = bool(d["playing"])
                if "stop" in d: pl.playing = False; pl.pos = 0; pl.spk_pos = 0
                if "seek" in d:
                    pos_f = int(max(0.0, min(pl.total / SR, float(d["seek"]))) * SR)
                    pl.pos = pos_f
                    pl.spk_pos = pos_f
                if "haptic_gain" in d: pl.haptic_gain = max(0.0, min(6.0, float(d["haptic_gain"])))
                if "audio_gain" in d: pl.audio_gain = max(0.0, min(1.0, float(d["audio_gain"])))
                if "balance" in d: pl.balance = max(-1.0, min(1.0, float(d["balance"])))
                if "mode" in d: pl.mode = str(d["mode"])
                if "route" in d: pl.route = str(d["route"])
                if "loop" in d: pl.loop = bool(d["loop"])
                if "test" in d: pl.trigger_test(str(d["test"]))
            elif p == "/api/engine":
                en = APP.engine
                if "preset_id" in d: en.apply_preset(str(d["preset_id"]))
                if "knock_level" in d: en.knock_level = max(0.0, min(1.5, float(d["knock_level"])))
                if "rattle_level" in d: en.rattle_level = max(0.0, min(1.5, float(d["rattle_level"])))
                if "flywheel_scale" in d: en.flywheel_scale = max(0.5, min(2.0, float(d["flywheel_scale"])))
                if "haptic_gain" in d: en.haptic_gain = max(0.0, min(6.0, float(d["haptic_gain"])))
                if "audio_gain" in d: en.audio_gain = max(0.0, min(1.0, float(d["audio_gain"])))
                if "chair_mode" in d: en.chair_mode = bool(d["chair_mode"])
                if "require_clutch" in d: en.require_clutch = bool(d["require_clutch"])
                if "clutch_stiffness" in d: en.clutch_stiffness = max(0.0, min(1.0, float(d["clutch_stiffness"])))
                if "gas_stiffness" in d: en.gas_stiffness = max(0.0, min(1.0, float(d["gas_stiffness"])))
                if "web_clutch" in d: en.web_clutch = max(0.0, min(1.0, float(d["web_clutch"])))
                if "web_throttle" in d: en.web_throttle = max(0.0, min(1.0, float(d["web_throttle"])))
                act = d.get("action")
                if act == "key_down": en.press_key_starter(max(APP.hid.l2, en.web_clutch))
                elif act == "key_up": en.release_starter()
                elif act == "stop": en.turn_off()
                elif act == "demo": en.start_demo()
                elif act == "gear_up": en.shift(1)
                elif act == "gear_down": en.shift(-1)
            elif p == "/api/knock":
                kn = APP.knock
                if "mode" in d and d["mode"] in KNOCK_MODES: kn.mode = d["mode"]
                if "sensor" in d: kn.sensor = str(d["sensor"])
                if "sensitivity" in d: kn.sensitivity = max(0.05, min(1.0, float(d["sensitivity"])))
                if "haptic_gain" in d: kn.haptic_gain = max(0.2, min(6.0, float(d["haptic_gain"])))
                if "audio_gain" in d: kn.audio_gain = max(0.0, min(1.0, float(d["audio_gain"])))
                if "blank_ms" in d: kn.blank_ms = max(80, min(600, int(d["blank_ms"])))
                if "chair_sync" in d: kn.chair_sync = bool(d["chair_sync"])
                if "listening" in d: kn.listening = bool(d["listening"])
                if "mic_idx" in d: APP.rescan_devices(int(d["mic_idx"]))
                if d.get("action") == "test": kn.trigger(0.95, "кнопка")
            self._json(APP.get_status())
        except Exception as e:
            self._json({"ok": False, "error": str(e)}, 500)


def run_self_test():
    from dualsense_hid import HID_AVAILABLE
    html = resource_path("index.html")
    assert html.exists() and html.stat().st_size > 1000, f"index.html missing at {html}"
    # Offline DSP verification (no live hardware opened!)
    pl = MusicPlayerModule()
    t = np.linspace(0, 0.25, int(SR * 0.25), endpoint=False, dtype=np.float32)
    dummy = np.stack([np.sin(2 * np.pi * 80 * t), np.sin(2 * np.pi * 80 * t)], axis=1)
    pl.audio = dummy
    pl.hmap = make_haptic_variants(dummy)
    pl.total = len(dummy)
    pl.playing = True
    h1, a1 = pl.render(BLOCK)
    s1 = pl.render_spk(BLOCK, has_ds=True)
    assert h1.shape == (BLOCK, 2) and a1.shape == (BLOCK, 2) and s1.shape == (BLOCK, 2)

    en = EngineSimModule()
    en.start_demo()
    for _ in range(5):
        h2, a2 = en.render(BLOCK, 0.0, 0.0)
        assert h2.shape == (BLOCK, 2) and a2.shape == (BLOCK, 2)
    tl, tr, rgb = en.compute_hid_output()
    assert len(tl) == 11 and len(tr) == 11 and len(rgb) == 3

    kn = KnockReactorModule()
    kn.trigger(0.9, "self-test")
    kn.tick()
    h3 = kn.render_hap(BLOCK)
    a3 = kn.render_aud(BLOCK)
    assert h3.shape == (BLOCK, 2) and a3.shape == (BLOCK, 2)
    print(f"SELF_TEST_OK | HID_AVAILABLE={HID_AVAILABLE} | platform={platform.system()}", flush=True)


def main():
    if "--self-test" in sys.argv:
        run_self_test()
        return

    global APP
    url = f"http://{HOST}:{PORT}/"
    try:
        srv = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError:
        # Already running: just bring the browser tab up cleanly
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        return

    APP = DualSenseLabApp()
    APP.http_server = srv
    print(f"[DualSense Lab] {url} | DS={APP.ds_name} | HID={APP.hid.connected}", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        APP.shutdown()


if __name__ == "__main__":
    main()
