# -*- coding: utf-8 -*-
"""
DualSense Lab v2.0.0 — Crash-Proof Supervisor, Auto-Updater & Web UI Server (pure stdlib).
- Never loads PortAudio or hidapi in the main process (UI NEVER crashes on USB unplug!)
- Automatic macOS USB DualSense hot-plug / hot-unplug detection via `ioreg`
- Automatic GitHub Releases updater (checks on launch, verifies new .app via --self-test,
  strips quarantine via xattr -cr, replaces bundle cleanly, and relaunches!)
"""

import json
import os
import pathlib
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_VERSION = "2.1.0"
GITHUB_REPO = "egor125552/dualsense-lab"
IS_MAC = platform.system() == "Darwin"
HOST = "127.0.0.1"
UI_PORT = 18988
WORKER_PORT = 18989


def resource_path(name: str) -> pathlib.Path:
    if hasattr(sys, "_MEIPASS"):
        return pathlib.Path(sys._MEIPASS) / name
    return pathlib.Path(__file__).resolve().parent / name


def _log_file_path() -> pathlib.Path:
    if IS_MAC:
        p = pathlib.Path.home() / "Library" / "Logs" / "DualSenseLab.log"
    else:
        p = pathlib.Path(tempfile.gettempdir()) / "DualSenseLab.log"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return p


def _parse_ver(v: str):
    parts = []
    for chunk in str(v or "").lstrip("vV").split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def _current_macos_app_bundle():
    """Returns Path to running .app bundle if frozen inside macOS .app, else None."""
    if not IS_MAC or not getattr(sys, "frozen", False):
        return None
    p = pathlib.Path(sys.executable).resolve()
    for parent in p.parents:
        if parent.suffix == ".app":
            return parent
    return None


def detect_macos_dualsense_usb() -> bool:
    if not IS_MAC or not os.path.exists("/usr/sbin/ioreg"):
        return False
    try:
        res = subprocess.run(
            ["/usr/sbin/ioreg", "-p", "IOUSB", "-w0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
        )
        out = res.stdout.decode("utf-8", "ignore").lower()
        return ("dualsense" in out) or ("wireless controller" in out)
    except Exception:
        return False


class WorkerSupervisor:
    def __init__(self):
        self.lock = threading.RLock()
        self.proc = None
        self.stop_flag = False
        self.restarting = False
        self.restart_count = 0
        self.last_status = None
        self.logs = []
        self.log_path = _log_file_path()

        # Auto-updater state
        self.auto_update = True
        self.update_available = False
        self.latest_version = APP_VERSION
        self.update_download_url = ""
        self.update_notes = ""
        self.update_status = f"Версия {APP_VERSION} (проверка обновлений…)"
        self.updating_now = False

        # Preserved user state across worker restarts
        self.desired_tab = "player"
        self.desired_vibe_mode = None
        self.player_prefs = {}
        self.engine_prefs = {}
        self.knock_prefs = {}
        self.last_track_name = ""
        self.last_track_path = ""
        self.last_track_pos_frames = 0
        self.last_track_playing = False
        self._last_usb_present = detect_macos_dualsense_usb() if IS_MAC else None

        self._log(f"DualSense Lab v{APP_VERSION} Supervisor started (platform={platform.system()}, arch={platform.machine()}, pid={os.getpid()})")
        self._spawn_worker_locked()
        self._mon_th = threading.Thread(target=self._monitor_loop, daemon=True)
        self._mon_th.start()
        threading.Thread(target=self._startup_update_check, daemon=True).start()

    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 80:
                self.logs = self.logs[-80:]
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    # --- Auto-Updater ---

    def _startup_update_check(self):
        time.sleep(2.2)
        if self.stop_flag:
            return
        self.check_for_update(auto_install=self.auto_update)

    def check_for_update(self, auto_install: bool = False):
        try:
            url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
            req = urllib.request.Request(url, headers={"User-Agent": f"DualSenseLab/{APP_VERSION}"})
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tag = str(data.get("tag_name") or "").strip()
            latest = tag.lstrip("vV") or APP_VERSION
            self.latest_version = latest
            self.update_notes = str(data.get("body") or "").strip()

            arch = "arm64" if ("arm" in platform.machine().lower() or "aarch64" in platform.machine().lower()) else "x86_64"
            want = f"macos-{arch}.zip"
            dl_url = ""
            fallback_url = ""
            for a in data.get("assets") or []:
                nm = str(a.get("name") or "").lower()
                if want in nm:
                    dl_url = str(a.get("browser_download_url") or "")
                    break
                if "macos-x86_64.zip" in nm:
                    fallback_url = str(a.get("browser_download_url") or "")
            if not dl_url:
                dl_url = fallback_url
            self.update_download_url = dl_url

            if _parse_ver(latest) > _parse_ver(APP_VERSION) and dl_url:
                self.update_available = True
                self.update_status = f"Найдено обновление v{latest}!"
                self._log(f"Доступно обновление v{latest}: {dl_url}")
                if auto_install and _current_macos_app_bundle() is not None:
                    self.install_update_async()
            else:
                self.update_available = False
                self.update_status = f"Установлена актуальная версия v{APP_VERSION}"
        except Exception as e:
            self.update_status = f"Версия v{APP_VERSION} (не удалось проверить обновления: {e})"
            self._log(f"Проверка обновлений: {e}")

    def install_update_async(self):
        with self.lock:
            if self.updating_now:
                return
            self.updating_now = True
        threading.Thread(target=self._do_install_update, daemon=True).start()

    def _do_install_update(self):
        try:
            if not self.update_download_url:
                self.check_for_update(auto_install=False)
            if not self.update_download_url:
                self.update_status = "Нет подходящего файла обновления на GitHub."
                return
            app_bundle = _current_macos_app_bundle()
            if app_bundle is None:
                self.update_status = f"Обновление v{self.latest_version} доступно по ссылке: {self.update_download_url}"
                return

            self.update_status = f"Скачиваю обновление v{self.latest_version}…"
            self._log(f"Скачиваю {self.update_download_url}")
            tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="dualsense_upd_"))
            zip_path = tmp_dir / "update.zip"
            req = urllib.request.Request(self.update_download_url, headers={"User-Agent": f"DualSenseLab/{APP_VERSION}"})
            with urllib.request.urlopen(req, timeout=60.0) as resp, open(zip_path, "wb") as out:
                shutil.copyfileobj(resp, out)

            self.update_status = "Распаковываю и проверяю обновление…"
            ext_dir = tmp_dir / "extracted"
            ext_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(["/usr/bin/ditto", "-x", "-k", str(zip_path), str(ext_dir)], check=True)
            new_app = ext_dir / "DualSense Lab.app"
            if not new_app.exists():
                raise RuntimeError("В архиве не найден DualSense Lab.app")

            subprocess.run(["/usr/bin/xattr", "-cr", str(new_app)], check=False)
            # Verify the new binary actually runs cleanly before replacing the installed app!
            new_bin = new_app / "Contents" / "MacOS" / "DualSense Lab"
            chk = subprocess.run([str(new_bin), "--self-test"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20, check=False)
            if chk.returncode != 0 or b"SELF_TEST_OK" not in chk.stdout:
                raise RuntimeError("Новое обновление не прошло самотест — отменяю замену ради безопасности.")

            self.update_status = f"Устанавливаю v{self.latest_version} и перезапускаю программу…"
            self._log(f"Заменяю {app_bundle} на v{self.latest_version}")
            old_q = shlex.quote(str(app_bundle))
            new_q = shlex.quote(str(new_app))
            tmp_q = shlex.quote(str(tmp_dir))
            script = (
                f"sleep 1.0; "
                f"rm -rf {old_q}; "
                f"mv {new_q} {old_q}; "
                f"xattr -cr {old_q} 2>/dev/null || true; "
                f"rm -rf {tmp_q}; "
                f"open {old_q}"
            )
            subprocess.Popen(["/bin/sh", "-c", script], start_new_session=True)
            time.sleep(0.3)
            self.shutdown()
            os._exit(0)
        except Exception as e:
            self.update_status = f"Ошибка автообновления: {e}"
            self._log(f"Ошибка автообновления: {e}")
        finally:
            with self.lock:
                self.updating_now = False

    # --- Worker Process Lifecycle ---

    def _worker_cmd(self):
        if getattr(sys, "frozen", False):
            return [sys.executable, "--worker", "--worker-port", str(WORKER_PORT), "--parent-pid", str(os.getpid())]
        return [sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", "--worker-port", str(WORKER_PORT), "--parent-pid", str(os.getpid())]

    def _spawn_worker_locked(self):
        self.restarting = True
        cmd = self._worker_cmd()
        self._log(f"Запуск аудио-движка (worker, попытка #{self.restart_count + 1})…")
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            threading.Thread(target=self._drain_worker_output, args=(self.proc,), daemon=True).start()
        except Exception as e:
            self._log(f"Не удалось запустить worker: {e}")
            self.proc = None
            return

        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 4.5 and not self.stop_flag:
            if self.proc.poll() is not None:
                break
            try:
                st = self._raw_request("GET", "/api/status", timeout=0.4)
                if st and st.get("ok"):
                    self.last_status = st
                    ready = True
                    break
            except Exception:
                time.sleep(0.12)

        if ready:
            self._log("Аудио-движок готов.")
            self._restore_state_to_worker()
        else:
            self._log("Аудио-движок долго запускается или завершился — повторю автоматически.")
        self.restarting = False

    def _drain_worker_output(self, proc):
        try:
            if proc.stdout is None:
                return
            for line in proc.stdout:
                s = line.strip()
                if s:
                    self._log(f"[worker] {s}")
        except Exception:
            pass

    def _restore_state_to_worker(self):
        try:
            self._raw_request("POST", "/api/tab", {"tab": self.desired_tab}, timeout=1.0)
            if self.desired_vibe_mode:
                self._raw_request("POST", "/api/vibe_mode", {"vibe_mode": self.desired_vibe_mode}, timeout=1.5)
            if self.player_prefs:
                self._raw_request("POST", "/api/player", self.player_prefs, timeout=1.0)
            if self.engine_prefs:
                self._raw_request("POST", "/api/engine", self.engine_prefs, timeout=1.0)
            if self.knock_prefs:
                self._raw_request("POST", "/api/knock", self.knock_prefs, timeout=1.0)
            if self.last_track_path and os.path.exists(self.last_track_path):
                self._raw_request(
                    "POST",
                    "/internal/load_path",
                    {
                        "filename": self.last_track_name,
                        "filepath": self.last_track_path,
                        "pos_frames": self.last_track_pos_frames,
                        "autoplay": self.last_track_playing,
                    },
                    timeout=15.0,
                )
        except Exception as e:
            self._log(f"Восстановление состояния: {e}")

    def _stop_worker_locked(self):
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                self._raw_request("POST", "/internal/shutdown", {}, timeout=0.5)
            except Exception:
                pass
            try:
                proc.wait(timeout=0.8)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=0.6)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def restart_worker(self, reason: str):
        with self.lock:
            if self.stop_flag:
                return
            self._log(f"Перезапуск аудио-движка: {reason}")
            if self.last_status and isinstance(self.last_status.get("player"), dict):
                pl = self.last_status["player"]
                self.last_track_pos_frames = int(pl.get("posFrames", self.last_track_pos_frames))
                self.last_track_playing = bool(pl.get("playing", False))
            self.restart_count += 1
            self._stop_worker_locked()
            time.sleep(0.45)
            self._spawn_worker_locked()

    def _monitor_loop(self):
        last_usb_check = 0.0
        while not self.stop_flag:
            time.sleep(0.35)
            if self.restarting or self.stop_flag:
                continue

            need_respawn = False
            exit_code = None
            with self.lock:
                if self.proc is not None and self.proc.poll() is not None:
                    exit_code = self.proc.returncode
                    need_respawn = True
            if need_respawn:
                self.restart_worker(f"аудио-движок неожиданно завершился (код {exit_code}) — автовосстановление")
                continue

            now = time.monotonic()
            if IS_MAC and (now - last_usb_check) >= 1.5:
                last_usb_check = now
                present = detect_macos_dualsense_usb()
                if self._last_usb_present is not None and present != self._last_usb_present:
                    self._last_usb_present = present
                    msg = "DualSense подключён по USB" if present else "DualSense отключён от USB"
                    self.restart_worker(msg)
                else:
                    self._last_usb_present = present

    def _raw_request(self, method: str, path: str, payload=None, timeout: float = 2.0):
        url = f"http://{HOST}:{WORKER_PORT}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _enrich_status(self, st: dict) -> dict:
        out = dict(st)
        out["appVersion"] = APP_VERSION
        out["reconnecting"] = self.restarting
        out["restartCount"] = self.restart_count
        out["logPath"] = str(self.log_path)
        out["update"] = {
            "current": APP_VERSION,
            "latest": self.latest_version,
            "available": self.update_available,
            "updating": self.updating_now,
            "autoUpdate": self.auto_update,
            "status": self.update_status,
            "canSelfInstall": _current_macos_app_bundle() is not None,
        }
        with self.lock:
            out["logs"] = list(self.logs[-30:])
        return out

    def get_status(self) -> dict:
        if not self.restarting:
            try:
                st = self._raw_request("GET", "/api/status", timeout=0.9)
                if st and st.get("ok"):
                    self.last_status = st
                    pl = st.get("player") or {}
                    if "posFrames" in pl:
                        self.last_track_pos_frames = int(pl["posFrames"])
                    if "playing" in pl:
                        self.last_track_playing = bool(pl["playing"])
                    return self._enrich_status(st)
            except Exception:
                pass
        fallback = dict(self.last_status or {
            "ok": True,
            "platform": platform.system(),
            "tab": self.desired_tab,
            "dualsenseConnected": False,
            "dualsenseName": "Переподключение…",
            "dualsenseError": "",
            "volBoost": "",
            "hidConnected": False,
            "hidBluetoothOnly": False,
            "hidError": "",
            "speakerName": "Переподключение…",
            "micName": "",
            "micIdx": None,
            "mics": [],
            "diagDevices": [],
            "player": {"trackName": self.last_track_name, "duration": 0, "position": 0, "playing": False, "hapticGain": 3.2, "audioGain": 0.85, "balance": 0, "mode": "chair_sub", "fullPower": True, "triggerMode": "beat_bounce", "triggerStrength": 0.9, "route": "both", "loop": False},
            "engine": {"presetId": "mtz_diesel", "state": "off", "rpm": 0, "gear": "N", "speedKmh": 0, "clutch": 0, "throttle": 0, "batteryV": 12.6, "knockLevel": 0.92, "rattleLevel": 0.85, "flywheelScale": 1.0, "hapticGain": 4.6, "audioGain": 0.85, "chairMode": True, "fullPower": True, "requireClutch": False, "clutchStiffness": 0.88, "gasStiffness": 0.55, "message": "Переподключаю аудио-движок…"},
            "knock": {"mode": "seismic", "sensor": "hybrid", "sensitivity": 0.58, "hapticGain": 5.5, "audioGain": 0.45, "blankMs": 230, "chairSync": True, "fullPower": True, "listening": True, "micLevel": 0, "imuLevel": 0, "knockCount": 0, "charge": 0, "message": "Переподключаю аудио-движок…"},
        })
        fallback["reconnecting"] = True
        return self._enrich_status(fallback)

    def handle_post(self, path: str, d: dict) -> dict:
        if path == "/api/update/check":
            threading.Thread(target=self.check_for_update, kwargs={"auto_install": False}, daemon=True).start()
            return self.get_status()
        if path == "/api/update/install":
            self.install_update_async()
            return self.get_status()
        if path == "/api/update/config":
            if "auto_update" in d:
                self.auto_update = bool(d["auto_update"])
            return self.get_status()

        if path == "/api/tab":
            self.desired_tab = str(d.get("tab", self.desired_tab))
        elif path == "/api/vibe_mode":
            self.desired_vibe_mode = str(d.get("vibe_mode", "hid_rumble"))
        elif path == "/api/player":
            for k in ("haptic_gain", "audio_gain", "balance", "mode", "full_power", "trigger_mode", "trigger_strength", "route", "loop"):
                if k in d:
                    self.player_prefs[k] = d[k]
        elif path == "/api/engine":
            for k in ("preset_id", "knock_level", "rattle_level", "flywheel_scale", "haptic_gain", "audio_gain", "chair_mode", "full_power", "require_clutch", "clutch_stiffness", "gas_stiffness", "trigger_vib", "trigger_vib_strength"):
                if k in d:
                    self.engine_prefs[k] = d[k]
        elif path == "/api/knock":
            for k in ("mode", "sensor", "sensitivity", "haptic_gain", "audio_gain", "blank_ms", "chair_sync", "full_power", "listening"):
                if k in d:
                    self.knock_prefs[k] = d[k]
        elif path == "/api/rescan":
            threading.Thread(target=self.restart_worker, args=("ручное обновление устройств",), daemon=True).start()
            return self.get_status()

        try:
            st = self._raw_request("POST", path, d, timeout=3.0)
            if st and st.get("ok"):
                self.last_status = st
                return self._enrich_status(st)
            return st or {"ok": False, "error": "Пустой ответ аудио-движка"}
        except Exception as e:
            self._log(f"Ошибка команды {path}: {e}")
            return self.get_status()

    def handle_upload(self, filename: str, raw: bytes) -> dict:
        suffix = pathlib.Path(filename).suffix.lower() or ".mp3"
        old = self.last_track_path
        with tempfile.NamedTemporaryFile(delete=False, prefix="dualsense_track_", suffix=suffix) as tf:
            tf.write(raw)
            new_path = tf.name
        self.last_track_name = filename
        self.last_track_path = new_path
        self.last_track_pos_frames = 0
        self.last_track_playing = True
        self.desired_tab = "player"
        if old and old != new_path:
            try:
                os.unlink(old)
            except Exception:
                pass
        try:
            self._raw_request("POST", "/api/tab", {"tab": "player"}, timeout=2.0)
            st = self._raw_request(
                "POST",
                "/internal/load_path",
                {"filename": filename, "filepath": new_path, "pos_frames": 0, "autoplay": True},
                timeout=30.0,
            )
            if st and st.get("ok"):
                self.last_status = st
                return self._enrich_status(st)
            return st or {"ok": False, "error": "Не удалось загрузить трек"}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def shutdown(self):
        self.stop_flag = True
        with self.lock:
            self._stop_worker_locked()
        if self.last_track_path and os.path.exists(self.last_track_path):
            try:
                os.unlink(self.last_track_path)
            except Exception:
                pass


SUPERVISOR = None


class UIHandler(BaseHTTPRequestHandler):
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
            self._json(SUPERVISOR.get_status())
            return
        self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        p = urllib.parse.urlparse(self.path).path
        ln = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(ln) if ln > 0 else b"{}"
        if p == "/api/player/upload":
            fn = urllib.parse.unquote(self.headers.get("X-Filename", "audio.mp3"))
            res = SUPERVISOR.handle_upload(fn, raw)
            self._json(res, 200 if res.get("ok") else 500)
            return
        if p == "/api/quit":
            self._json({"ok": True})
            threading.Thread(target=lambda: (time.sleep(0.15), SUPERVISOR.shutdown(), os._exit(0)), daemon=True).start()
            return
        try:
            d = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            d = {}
        res = SUPERVISOR.handle_post(p, d)
        self._json(res, 200 if res.get("ok", True) else 500)


def run_self_test():
    html = resource_path("index.html")
    assert html.exists() and html.stat().st_size > 1000, f"index.html missing at {html}"
    import lab_worker
    info = lab_worker.run_offline_self_test()
    usb_ok = detect_macos_dualsense_usb() if IS_MAC else False
    print(
        f"SELF_TEST_OK | v={APP_VERSION} | HID_AVAILABLE={info['hidAvailable']} | "
        f"platform={info['platform']} | volBoost={info['volBoost']} | usb_check={usb_ok}",
        flush=True,
    )


def main():
    if "--self-test" in sys.argv:
        run_self_test()
        return

    if "--worker" in sys.argv:
        wport = WORKER_PORT
        ppid = 0
        for i, a in enumerate(sys.argv):
            if a == "--worker-port" and i + 1 < len(sys.argv):
                wport = int(sys.argv[i + 1])
            elif a == "--parent-pid" and i + 1 < len(sys.argv):
                ppid = int(sys.argv[i + 1])
        import lab_worker
        lab_worker.run_worker_main(port=wport, parent_pid=ppid)
        return

    global SUPERVISOR
    url = f"http://{HOST}:{UI_PORT}/"
    try:
        srv = ThreadingHTTPServer((HOST, UI_PORT), UIHandler)
    except OSError:
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        return

    SUPERVISOR = WorkerSupervisor()

    def _sig_handler(signum, frame):
        SUPERVISOR.shutdown()
        os._exit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig_handler)
        except Exception:
            pass

    print(f"[DualSense Lab v{APP_VERSION}] Supervisor ready at {url}", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SUPERVISOR.shutdown()


if __name__ == "__main__":
    main()
