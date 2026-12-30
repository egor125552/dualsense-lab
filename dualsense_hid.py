# -*- coding: utf-8 -*-
"""
Hardened cross-platform (macOS + Windows) Sony DualSense USB HID driver:
- Supports DualSense (0x0CE6) and DualSense Edge (0x0DF2)
- Detects Bluetooth vs USB cleanly (never crashes on unplug!)
- Never writes to a dead HID handle during disconnect cleanup
- Uses change-driven writes with gentle heartbeat (avoids IOKit spam)
- Leaves rumble-emulation bits (0/1) = 0 so 4ch CoreAudio/WASAPI HD haptics work undisturbed
"""

import atexit
import platform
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

IS_MAC = platform.system() == "Darwin"
VENDOR_ID = 0x054C
PRODUCT_IDS = (0x0CE6, 0x0DF2)  # DualSense & DualSense Edge


def trig_off():
    b = bytearray(11)
    b[0] = 0x05
    return bytes(b)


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
    return bytes(b)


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
    return bytes(b)


def trig_simple_feedback(strength_0_to_8: int):
    if strength_0_to_8 <= 0:
        return trig_off()
    return trig_feedback_zones([0] + [strength_0_to_8] * 9)


def trig_simple_vib(strength_0_to_8: int, freq_hz: int):
    if strength_0_to_8 <= 0:
        return trig_off()
    return trig_vib_zones([0] + [strength_0_to_8] * 9, freq_hz)


def _is_bluetooth_entry(d: dict) -> bool:
    bus = d.get("bus_type")
    if bus == 2:  # HID_API_BUS_BLUETOOTH
        return True
    p = d.get("path", b"")
    if isinstance(p, bytes):
        ps = p.decode("utf-8", "ignore").lower()
    else:
        ps = str(p).lower()
    return ("bluetooth" in ps) or ("bth" in ps)


class DualSenseHID:
    def __init__(self, on_button=None, on_imu_jerk=None, on_disconnect=None):
        self.lock = threading.RLock()
        self.dev = None
        self.connected = False
        self.bluetooth_only = False
        self.error = ""
        self.product_name = ""
        self._stop = False
        self.on_button = on_button
        self.on_imu_jerk = on_imu_jerk
        self.on_disconnect = on_disconnect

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
        self.rumble_enable = True  # True = Direct USB HID motors (0..255); False = 4ch Audio Haptics
        self.motor_left = 0
        self.motor_right = 0
        self._need_release_audio = False
        self._last_sent = None
        self._last_write = 0.0

        atexit.register(self.close)
        self.connect()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def connect(self) -> bool:
        with self.lock:
            if not HID_AVAILABLE:
                self.connected = False
                self.bluetooth_only = False
                self.error = "Модуль hidapi недоступен"
                return False
            self._close_dev(send_reset=False)
            try:
                all_devs = []
                for pid in PRODUCT_IDS:
                    try:
                        all_devs.extend(hid.enumerate(VENDOR_ID, pid) or [])
                    except Exception:
                        pass

                if not all_devs:
                    self.connected = False
                    self.bluetooth_only = False
                    self.error = "DualSense не подключён по USB"
                    return False

                usb_devs = [d for d in all_devs if not _is_bluetooth_entry(d)]
                if not usb_devs:
                    self.connected = False
                    self.bluetooth_only = True
                    self.error = "DualSense подключён по Bluetooth — подключите по USB-кабелю для вибрации и курков"
                    return False

                self.bluetooth_only = False
                # Prefer interface 3 (standard USB HID gamepad on Windows) or usage 0x05 (macOS Gamepad)
                def _rank(d):
                    if d.get("interface_number") == 3:
                        return 0
                    if d.get("usage_page") == 1 and d.get("usage") == 5:
                        return 1
                    return 2

                usb_devs.sort(key=_rank)
                last_err = ""
                for d in usb_devs:
                    try:
                        dev = hid.device()
                        dev.open_path(d["path"])
                        dev.set_nonblocking(1)
                        self.dev = dev
                        self.connected = True
                        self.product_name = d.get("product_string") or "DualSense"
                        self.error = ""
                        self._last_sent = None
                        return True
                    except Exception as e:
                        last_err = str(e)

                self.connected = False
                if IS_MAC and ("open failed" in last_err.lower() or "privilege" in last_err.lower()):
                    self.error = (
                        "macOS заблокировала USB HID — разрешите DualSense Lab в «Системные настройки → "
                        "Конфиденциальность и безопасность → Мониторинг ввода» (4-канальная вибрация всё равно работает!)"
                    )
                else:
                    self.error = last_err or "Не удалось открыть USB HID"
                return False
            except Exception as e:
                self.connected = False
                self.error = str(e)
                return False

    def _close_dev(self, send_reset: bool = True):
        dev = self.dev
        self.dev = None
        if dev is not None:
            if send_reset:
                try:
                    rep = bytearray(48)
                    rep[0] = 0x02
                    # Release rumble cleanly without latching bit 0x02 so USB audio haptics stay unlocked!
                    rep[1] = 0x0D  # 0x01 (zero motors) | 0x04 (R2) | 0x08 (L2)
                    rep[2] = 0x04
                    rep[3] = 0
                    rep[4] = 0
                    rep[11:22] = trig_off()
                    rep[22:33] = trig_off()
                    rep[45], rep[46], rep[47] = 0, 100, 255
                    dev.write(bytes(rep))
                except Exception:
                    pass
            try:
                dev.close()
            except Exception:
                pass
        self.l2 = 0.0
        self.r2 = 0.0
        self.cross = self.circle = self.square = self.triangle = self.l1 = self.r1 = False
        self._prev = {}
        self._accel_lp = None

    def close(self):
        self._stop = True
        with self.lock:
            was_conn = self.connected
            self.connected = False
            self._close_dev(send_reset=was_conn)

    def set_rumble_mode(self, enable_hid_rumble: bool):
        with self.lock:
            new_val = bool(enable_hid_rumble)
            if self.rumble_enable and not new_val:
                # Hand actuator ownership back to 4ch USB Audio haptics cleanly!
                self._need_release_audio = True
            self.rumble_enable = new_val
            if not new_val:
                self.motor_left = 0
                self.motor_right = 0
            self._last_sent = None

    def set_output(self, left_block, right_block, rgb, motor_left: int = 0, motor_right: int = 0):
        with self.lock:
            self.left_block = bytes(left_block)
            self.right_block = bytes(right_block)
            self.led_rgb = (int(rgb[0]) & 0xFF, int(rgb[1]) & 0xFF, int(rgb[2]) & 0xFF)
            if self.rumble_enable:
                self.motor_left = max(0, min(255, int(motor_left)))
                self.motor_right = max(0, min(255, int(motor_right)))
            else:
                self.motor_left = 0
                self.motor_right = 0

    def reset_triggers(self):
        self.set_output(trig_off(), trig_off(), (30, 140, 255), 0, 0)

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
                if now - last_reconn > 2.0:
                    last_reconn = now
                    self.connect()
                time.sleep(0.08)
                continue
            disconnected = False
            try:
                with self.lock:
                    if self.dev is None:
                        self.connected = False
                        continue
                    pkt = None
                    for _ in range(8):
                        p = self.dev.read(64)
                        if not p:
                            break
                        pkt = bytes(p)
                    if pkt:
                        self._parse(pkt, now)

                    cur_state = (self.left_block, self.right_block, self.led_rgb, self.rumble_enable, self.motor_left, self.motor_right)
                    min_dt = 0.018 if (self.rumble_enable and (self.motor_left > 0 or self.motor_right > 0)) else 0.032
                    need_write = (
                        self._need_release_audio
                        or (cur_state != self._last_sent and (now - self._last_write) >= min_dt)
                        or ((now - self._last_write) >= 0.35)
                    )
                    if need_write:
                        rep = bytearray(48)
                        rep[0] = 0x02
                        if self._need_release_audio:
                            # Release legacy rumble back to 4ch USB audio haptics (bit 0x01 only, bit 0x02 = 0!)
                            rep[1] = 0x0D
                            rep[3] = 0
                            rep[4] = 0
                            self._need_release_audio = False
                        elif self.rumble_enable:
                            # Full hardware DualSense USB HID rumble + adaptive triggers!
                            rep[1] = 0x0F  # 0x01 | 0x02 (rumble) | 0x04 (R2) | 0x08 (L2)
                            rep[3] = self.motor_right  # sharp high-freq motor (0..255)
                            rep[4] = self.motor_left   # heavy low-freq motor (0..255)
                            rep[39] = 0x04             # COMPATIBLE_VIBRATION2 (enhanced PS5 motor punch!)
                        else:
                            # Triggers + lightbar ONLY — keeps 4ch CoreAudio/WASAPI HD haptics active!
                            rep[1] = 0x0C
                        rep[2] = 0x04  # lightbar
                        rep[11:22] = self.right_block
                        rep[22:33] = self.left_block
                        rep[45], rep[46], rep[47] = self.led_rgb
                        written = self.dev.write(bytes(rep))
                        if written < 0:
                            raise OSError("DualSense отключён от USB")
                        self._last_sent = cur_state
                        self._last_write = now
            except Exception as e:
                disconnected = True
                with self.lock:
                    self.error = f"DualSense отключён ({e})"
                    self.connected = False
                    self._close_dev(send_reset=False)
            if disconnected and self.on_disconnect:
                try:
                    self.on_disconnect()
                except Exception:
                    pass
            time.sleep(0.01)
