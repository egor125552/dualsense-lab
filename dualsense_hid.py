# -*- coding: utf-8 -*-
"""
Cross-platform (macOS + Windows) Sony DualSense USB HID driver:
- Reads analog L2/R2, buttons, and 6-axis IMU accelerometer (for knock detection)
- Writes USB Output Report 0x02 ONLY for adaptive triggers (L2/R2) & RGB lightbar
  (leaves rumble-emulation bits 0/1 = 0 so 4ch CoreAudio / WASAPI HD haptics work undisturbed!)
"""

import atexit
import struct
import threading
import time
import numpy as np

try:
    import hid
    HID_AVAILABLE = True
except Exception:
    hid = None
    HID_AVAILABLE = False

VENDOR_ID = 0x054C
PRODUCT_ID = 0x0CE6


def trig_off():
    b = bytearray(11)
    b[0] = 0x05
    return b


def trig_feedback_zones(strengths_0_to_8):
    b = bytearray(11)
    b[0] = 0x21
    active = 0
    bits = 0
    for i in range(10):
        s = int(max(0, min(8, strengths_0_to_8[i])))
        if s > 0:
            active |= (1 << i)
            bits |= ((s - 1) << (3 * i))
    b[1] = active & 0xFF
    b[2] = (active >> 8) & 0xFF
    b[3] = bits & 0xFF
    b[4] = (bits >> 8) & 0xFF
    b[5] = (bits >> 16) & 0xFF
    b[6] = (bits >> 24) & 0xFF
    return b


def trig_vib_zones(strengths_0_to_8, freq_hz: int):
    b = bytearray(11)
    b[0] = 0x26
    active = 0
    bits = 0
    for i in range(10):
        s = int(max(0, min(8, strengths_0_to_8[i])))
        if s > 0:
            active |= (1 << i)
            bits |= ((s - 1) << (3 * i))
    b[1] = active & 0xFF
    b[2] = (active >> 8) & 0xFF
    b[3] = bits & 0xFF
    b[4] = (bits >> 8) & 0xFF
    b[5] = (bits >> 16) & 0xFF
    b[6] = (bits >> 24) & 0xFF
    b[9] = int(max(4, min(220, freq_hz)))
    return b


def trig_simple_feedback(strength_0_to_8: int):
    if strength_0_to_8 <= 0:
        return trig_off()
    return trig_feedback_zones([0] + [strength_0_to_8] * 9)


def trig_simple_vib(strength_0_to_8: int, freq_hz: int):
    if strength_0_to_8 <= 0:
        return trig_off()
    return trig_vib_zones([0] + [strength_0_to_8] * 9, freq_hz)


class DualSenseHID:
    def __init__(self, on_button=None, on_imu_jerk=None):
        self.lock = threading.RLock()
        self.dev = None
        self.connected = False
        self.error = ""
        self._stop = False
        self.on_button = on_button
        self.on_imu_jerk = on_imu_jerk

        self.l2 = 0.0
        self.r2 = 0.0
        self.cross = False
        self.circle = False
        self.square = False
        self.triangle = False
        self.l1 = False
        self.r1 = False
        self._prev = {}
        self._accel_lp = None
        self.last_jerk = 0.0

        self.left_block = trig_off()
        self.right_block = trig_off()
        self.led_rgb = (30, 140, 255)
        self._last_write = 0.0

        atexit.register(self.close)
        self.connect()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def connect(self) -> bool:
        with self.lock:
            if not HID_AVAILABLE:
                self.connected = False
                self.error = "hidapi недоступен"
                return False
            self._close_dev()
            try:
                devs = hid.enumerate(VENDOR_ID, PRODUCT_ID)
                if not devs:
                    self.connected = False
                    self.error = "DualSense не найден по USB"
                    return False
                # Prefer interface 3 (USB HID gamepad), fallback to first matching device (macOS often reports -1)
                devs_sorted = sorted(devs, key=lambda d: 0 if d.get("interface_number") == 3 else 1)
                last_err = ""
                for d in devs_sorted:
                    try:
                        dev = hid.device()
                        dev.open_path(d["path"])
                        dev.set_nonblocking(1)
                        self.dev = dev
                        self.connected = True
                        self.error = ""
                        return True
                    except Exception as e:
                        last_err = str(e)
                self.connected = False
                self.error = last_err or "Не удалось открыть USB HID"
                return False
            except Exception as e:
                self.connected = False
                self.error = str(e)
                return False

    def _close_dev(self):
        if self.dev is not None:
            try:
                rep = bytearray(48)
                rep[0] = 0x02
                rep[1] = 0x0F
                rep[2] = 0x04
                rep[11:22] = trig_off()
                rep[22:33] = trig_off()
                rep[45], rep[46], rep[47] = 0, 100, 255
                self.dev.write(rep)
            except Exception:
                pass
            try:
                self.dev.close()
            except Exception:
                pass
            self.dev = None

    def close(self):
        self._stop = True
        with self.lock:
            self._close_dev()
            self.connected = False

    def set_output(self, left_block, right_block, rgb):
        with self.lock:
            self.left_block = left_block
            self.right_block = right_block
            self.led_rgb = rgb

    def reset_triggers(self):
        self.set_output(trig_off(), trig_off(), (30, 140, 255))

    def _parse(self, data: bytes, now: float):
        if not data or len(data) < 28 or data[0] != 0x01:
            return
        self.l2 = data[5] / 255.0
        self.r2 = data[6] / 255.0
        b0, b1 = data[8], data[9]
        btns = {
            "square": bool(b0 & 0x10),
            "cross": bool(b0 & 0x20),
            "circle": bool(b0 & 0x40),
            "triangle": bool(b0 & 0x80),
            "l1": bool(b1 & 0x01),
            "r1": bool(b1 & 0x02),
        }
        self.square = btns["square"]
        self.cross = btns["cross"]
        self.circle = btns["circle"]
        self.triangle = btns["triangle"]
        self.l1 = btns["l1"]
        self.r1 = btns["r1"]

        if self._prev and self.on_button:
            for k, v in btns.items():
                if v and not self._prev.get(k, False):
                    try:
                        self.on_button(k)
                    except Exception:
                        pass
        self._prev = btns

        # 3-axis accelerometer (int16 LE at byte 22..27; 1g ≈ 8192)
        ax, ay, az = struct.unpack_from("<hhh", data, 22)
        vec = np.array([ax, ay, az], dtype=np.float32) / 8192.0
        if self._accel_lp is None:
            self._accel_lp = vec.copy()
        else:
            jerk = float(np.linalg.norm(vec - self._accel_lp))
            self._accel_lp = self._accel_lp * 0.85 + vec * 0.15
            self.last_jerk = jerk
            if self.on_imu_jerk:
                try:
                    self.on_imu_jerk(jerk, now)
                except Exception:
                    pass

    def _loop(self):
        last_reconn = 0.0
        while not self._stop:
            now = time.monotonic()
            if not self.connected:
                if now - last_reconn > 2.2:
                    last_reconn = now
                    self.connect()
                time.sleep(0.08)
                continue
            try:
                with self.lock:
                    if self.dev is None:
                        continue
                    pkt = None
                    for _ in range(10):
                        p = self.dev.read(64)
                        if not p:
                            break
                        pkt = bytes(p)
                    if pkt:
                        self._parse(pkt, now)
                    if now - self._last_write >= 0.03:
                        rep = bytearray(48)
                        rep[0] = 0x02
                        rep[1] = 0x0C  # triggers only, keep 4ch CoreAudio/WASAPI HD haptics active!
                        rep[2] = 0x04  # lightbar
                        rep[11:22] = self.right_block
                        rep[22:33] = self.left_block
                        rep[45], rep[46], rep[47] = self.led_rgb
                        self.dev.write(rep)
                        self._last_write = now
            except Exception as e:
                with self.lock:
                    self.error = str(e)
                    self.connected = False
                    self.dev = None
            time.sleep(0.008)
