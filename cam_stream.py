#!/usr/bin/env python3
"""Raspberry Pi Zero W (IMX519) motion-triggered recorder & optional MJPEG live view."""

import datetime
import html
import http.server
import io
import json
import os
import re
import shutil
import signal
import socketserver
import subprocess
import tempfile
import threading
import time
import urllib.parse

import numpy as np
from libcamera import controls
from picamera2 import Picamera2
from picamera2.encoders import H264Encoder, MJPEGEncoder
from picamera2.outputs import CircularOutput, FileOutput

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.environ.get("CAM_CONFIG", os.path.join(BASE_DIR, "cam_config.json"))
PORT = int(os.environ.get("CAM_PORT", "8080"))

LORES_W, LORES_H = 320, 240
MOTION_FPS = 15
PRE_SECONDS = 2
POST_SECONDS = 8
# Buffer slightly over 2s so skipping to the first keyframe still preserves ~2s pre-trigger.
CIRCULAR_FRAMES = 32

PRESETS = {
    "640x480":   {"label": "640x480 @ 15fps (Full FOV)",   "main": (640, 480),   "raw": (2328, 1748), "fps": 15},
    "1024x768":  {"label": "1024x768 @ 15fps (Full FOV)",  "main": (1024, 768),  "raw": (2328, 1748), "fps": 15},
    "1280x960":  {"label": "1280x960 @ 15fps (Full FOV)",  "main": (1280, 960),  "raw": (2328, 1748), "fps": 15},
    "1600x1200": {"label": "1600x1200 @ 10fps (Full FOV)", "main": (1600, 1200), "raw": (2328, 1748), "fps": 10},
    "2328x1748": {"label": "2328x1748 @ 10fps (Full FOV)", "main": (2328, 1748), "raw": (2328, 1748), "fps": 10},
    "1280x720":  {"label": "1280x720 @ 15fps (16:9 zoom)", "main": (1280, 720),  "raw": (1280, 720),  "fps": 15},
    "1920x1080": {"label": "1920x1080 @ 10fps (16:9)",     "main": (1920, 1080), "raw": (1920, 1080), "fps": 10},
}

DEFAULT_CONFIG = {
    "resolution": "1024x768",
    "af_locked": True,
    "lens_position": 0.5,
    "motion_enabled": True,
    "schedule_enabled": False,
    "start_time": "08:00",
    "stop_time": "20:00",
    "save_dir": os.path.join(BASE_DIR, "motion_clips"),
    "sensitivity": "medium",
    "max_clips": 500,
}

SENSITIVITY_MAP = {
    "high": 1.0,
    "medium": 2.5,
    "low": 5.0,
}

CLIP_RE = re.compile(r"^(\d{8}_\d{6})\.(mp4|jpg)$")


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception as exc:
            print(f"Warning: failed to load {CONFIG_PATH}: {exc}", flush=True)
    if cfg.get("resolution") not in PRESETS:
        cfg["resolution"] = DEFAULT_CONFIG["resolution"]
    if cfg.get("sensitivity") not in SENSITIVITY_MAP:
        cfg["sensitivity"] = DEFAULT_CONFIG["sensitivity"]
    if os.environ.get("CAM_SAVE_DIR"):
        cfg["save_dir"] = os.environ["CAM_SAVE_DIR"]
    return cfg


def save_config(cfg):
    parent = os.path.dirname(os.path.abspath(CONFIG_PATH))
    os.makedirs(parent, exist_ok=True)
    tmp_path = CONFIG_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp_path, CONFIG_PATH)


def valid_hhmm(val):
    if not isinstance(val, str) or not re.match(r"^\d{2}:\d{2}$", val):
        return False
    hh, mm = int(val[:2]), int(val[3:])
    return 0 <= hh <= 23 and 0 <= mm <= 59


def in_schedule(cfg, now=None):
    if not cfg.get("schedule_enabled"):
        return True
    now = now or datetime.datetime.now()
    cur = now.hour * 60 + now.minute
    s = cfg.get("start_time", "00:00")
    e = cfg.get("stop_time", "23:59")
    if not (valid_hhmm(s) and valid_hhmm(e)):
        return True
    start_m = int(s[:2]) * 60 + int(s[3:])
    stop_m = int(e[:2]) * 60 + int(e[3:])
    if start_m == stop_m:
        return True
    if start_m < stop_m:
        return start_m <= cur < stop_m
    return cur >= start_m or cur < stop_m


class StreamingOutput(io.BufferedIOBase):
    """Thread-safe buffer holding the latest encoded MJPEG frame."""

    def __init__(self):
        self.frame = None
        self.condition = threading.Condition()

    def clear(self):
        with self.condition:
            self.frame = None

    def write(self, buf):
        with self.condition:
            self.frame = bytes(buf)
            self.condition.notify_all()
        return len(buf)


class TimedCircularOutput(CircularOutput):
    """CircularOutput that preserves per-frame timestamps to compute true MP4 frame rate."""

    def __init__(self, buffersize):
        super().__init__(buffersize=buffersize)
        self.first_ts = None
        self.last_ts = None
        self.written_frames = 0

    def start(self):
        self.first_ts = None
        self.last_ts = None
        self.written_frames = 0
        super().start()

    def _record_ts(self, timestamp):
        self.written_frames += 1
        if timestamp is not None:
            if self.first_ts is None:
                self.first_ts = timestamp
            self.last_ts = timestamp

    def outputframe(self, frame, keyframe=True, timestamp=None):
        with self._lock:
            if self._buffersize == 0:
                return
            self._circular += [(frame, keyframe, timestamp)]
        if self._fileoutput is not None and self.recording and self.outputtofile:
            if self._firstframe:
                kf = False
                ts = None
                with self._lock:
                    for _ in range(len(self._circular)):
                        frame, kf, ts = self._circular.popleft()
                        if kf:
                            break
                if kf:
                    self._write(frame, ts)
                    self._record_ts(ts)
                    self._firstframe = False
            else:
                with self._lock:
                    frame, kf, ts = self._circular.popleft()
                self._write(frame, ts)
                self._record_ts(ts)

    def stop(self):
        if not self.recording or self._fileoutput is None:
            return
        with self._lock:
            while self._circular:
                frame, kf, ts = self._circular.popleft()
                if self._firstframe:
                    if kf:
                        self._write(frame, ts)
                        self._record_ts(ts)
                        self._firstframe = False
                else:
                    self._write(frame, ts)
                    self._record_ts(ts)
        self.recording = False
        self._firstframe = False
        self.close()


class CameraSupervisor:
    """Coordinates exclusive camera usage between optional Live View and Motion Detection."""

    def __init__(self):
        self.cfg_lock = threading.Lock()
        self.cfg = load_config()
        try:
            save_config(self.cfg)
        except Exception as exc:
            print(f"Warning: could not write initial config: {exc}", flush=True)

        self.cam_lock = threading.Lock()
        self.picam2 = None
        self.mjpeg_output = StreamingOutput()
        self.circular_output = None

        self.mode = "idle"  # "idle" | "live" | "motion"
        self.recording_clip = False
        self.last_error = ""
        self.last_motion_at = None

        self.live_requested = False
        self.live_clients = 0
        self.last_live_activity = 0.0
        self.manual_trigger = threading.Event()
        self.wakeup = threading.Event()
        self.stop_event = threading.Event()

        self._ensure_save_dir()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _ensure_save_dir(self):
        save_dir = self.get_cfg("save_dir")
        try:
            os.makedirs(save_dir, exist_ok=True)
            return True
        except Exception as exc:
            self.last_error = f"Save dir unavailable: {exc}"
            return False

    def get_cfg(self, key=None):
        with self.cfg_lock:
            if key is None:
                return dict(self.cfg)
            return self.cfg.get(key)

    def update_cfg(self, updates):
        with self.cfg_lock:
            self.cfg.update(updates)
            save_config(self.cfg)
            return dict(self.cfg)

    def _af_controls(self):
        cfg = self.get_cfg()
        if cfg["af_locked"]:
            return {
                "AfMode": controls.AfModeEnum.Manual,
                "LensPosition": float(cfg["lens_position"]),
            }
        return {"AfMode": controls.AfModeEnum.Continuous}

    def _desired_mode(self):
        with self.cfg_lock:
            live = self.live_requested or self.live_clients > 0
            if not live and self.last_live_activity > 0:
                if time.monotonic() - self.last_live_activity < 4.0:
                    live = True
            if live:
                return "live"
            if self.cfg["motion_enabled"] and in_schedule(self.cfg):
                return "motion"
            return "idle"

    def _motion_state_label(self):
        cfg = self.get_cfg()
        if self.mode == "live" or self.live_requested or self.live_clients > 0:
            return "Paused (Live View)" if cfg["motion_enabled"] else "Off (Live View)"
        if not cfg["motion_enabled"]:
            return "Stopped"
        if not in_schedule(cfg):
            return f"Outside Schedule ({cfg['start_time']}–{cfg['stop_time']})"
        if self.recording_clip:
            return "Recording Clip"
        return "Active"

    def set_live_view(self, enabled):
        with self.cfg_lock:
            self.live_requested = bool(enabled)
            if self.live_requested:
                self.last_live_activity = time.monotonic()
            else:
                self.last_live_activity = 0.0
        self.wakeup.set()

    def stream_client_enter(self):
        with self.cfg_lock:
            self.live_clients += 1
            self.live_requested = True
            self.last_live_activity = time.monotonic()
        self.wakeup.set()

    def stream_client_exit(self):
        with self.cfg_lock:
            self.live_clients = max(0, self.live_clients - 1)
            if self.live_requested and self.live_clients == 0:
                # Grace window handles resolution-switch img.src reload; after 4s without clients,
                # live_requested is auto-cleared in _run if no client reconnected.
                self.last_live_activity = time.monotonic()
            elif not self.live_requested:
                self.last_live_activity = 0.0
        self.wakeup.set()

    def set_resolution(self, res_id):
        if res_id not in PRESETS:
            raise ValueError(f"Unknown resolution: {res_id}")
        old = self.get_cfg("resolution")
        if old == res_id:
            return res_id
        self.update_cfg({"resolution": res_id})
        with self.cfg_lock:
            if self.live_requested or self.live_clients > 0:
                self.last_live_activity = time.monotonic()
        with self.cam_lock:
            if self.mode == "live" and self.picam2 is not None:
                self._stop_camera_locked()
                self._start_live_locked()
        self.wakeup.set()
        return res_id

    def set_focus(self, locked=None, lens_position=None, action=None):
        with self.cam_lock:
            cfg = self.get_cfg()
            cycle_ok = None

            if action == "cycle":
                if self.picam2 is None:
                    raise RuntimeError("Open Live View or enable Motion Detection to run autofocus")
                self.picam2.set_controls({"AfMode": controls.AfModeEnum.Auto})
                cycle_ok = bool(self.picam2.autofocus_cycle())
                md = self.picam2.capture_metadata()
                lp = float(md.get("LensPosition", cfg["lens_position"]))
                af_locked = cfg["af_locked"] if locked is None else bool(locked)
                cfg = self.update_cfg({"lens_position": round(lp, 2), "af_locked": af_locked})
                self.picam2.set_controls(self._af_controls())
            else:
                updates = {}
                if lens_position is not None:
                    lp = max(0.0, min(32.0, float(lens_position)))
                    updates["lens_position"] = round(lp, 2)
                    updates["af_locked"] = True if locked is None else bool(locked)
                elif locked is not None:
                    if locked:
                        if self.picam2 is not None:
                            md = self.picam2.capture_metadata()
                            updates["lens_position"] = round(
                                float(md.get("LensPosition", cfg["lens_position"])), 2
                            )
                        updates["af_locked"] = True
                    else:
                        updates["af_locked"] = False
                if updates:
                    cfg = self.update_cfg(updates)
                if self.picam2 is not None:
                    self.picam2.set_controls(self._af_controls())

            md = self.picam2.capture_metadata() if self.picam2 is not None else {}
            lp = float(cfg["lens_position"] if cfg["af_locked"] else md.get("LensPosition", cfg["lens_position"]))
            res = {
                "ok": True,
                "af_locked": cfg["af_locked"],
                "lens_position": round(lp, 2),
                "af_state": int(md.get("AfState", 0)),
                "focus_fom": int(md.get("FocusFoM", 0)),
            }
            if cycle_ok is not None:
                res["cycle_ok"] = cycle_ok
            return res

    def set_motion_config(self, updates):
        clean = {}
        if "motion_enabled" in updates:
            clean["motion_enabled"] = bool(updates["motion_enabled"])
            if clean["motion_enabled"]:
                # Starting motion closes live view if user toggled it on explicitly.
                with self.cfg_lock:
                    self.live_requested = False
                    self.last_live_activity = 0.0
        if "schedule_enabled" in updates:
            clean["schedule_enabled"] = bool(updates["schedule_enabled"])
        if "start_time" in updates:
            if not valid_hhmm(updates["start_time"]):
                raise ValueError("Invalid start_time (expected HH:MM)")
            clean["start_time"] = updates["start_time"]
        if "stop_time" in updates:
            if not valid_hhmm(updates["stop_time"]):
                raise ValueError("Invalid stop_time (expected HH:MM)")
            clean["stop_time"] = updates["stop_time"]
        if "save_dir" in updates:
            path = str(updates["save_dir"]).strip()
            if not path or not os.path.isabs(path):
                raise ValueError("save_dir must be an absolute path")
            os.makedirs(path, exist_ok=True)
            clean["save_dir"] = path
        if "sensitivity" in updates:
            s = str(updates["sensitivity"]).lower()
            if s not in SENSITIVITY_MAP:
                raise ValueError("Invalid sensitivity")
            clean["sensitivity"] = s

        cfg = self.update_cfg(clean)
        self.last_error = ""
        self.wakeup.set()
        return cfg

    def trigger_test_clip(self):
        if self.mode != "motion":
            raise RuntimeError("Motion detection must be active to capture a test clip")
        self.manual_trigger.set()
        self.wakeup.set()

    def get_status(self):
        cfg = self.get_cfg()
        disk_info = None
        try:
            st = shutil.disk_usage(cfg["save_dir"])
            disk_info = {
                "free_mb": round(st.free / (1024 * 1024)),
                "total_mb": round(st.total / (1024 * 1024)),
            }
        except Exception:
            pass
        return {
            "mode": self.mode,
            "live_active": self.mode == "live" or self.live_requested,
            "motion_state": self._motion_state_label(),
            "recording_clip": self.recording_clip,
            "last_error": self.last_error,
            "last_motion_at": self.last_motion_at,
            "resolution": cfg["resolution"],
            "presets": [{"id": k, "label": v["label"]} for k, v in PRESETS.items()],
            "af_locked": cfg["af_locked"],
            "lens_position": cfg["lens_position"],
            "motion_enabled": cfg["motion_enabled"],
            "schedule_enabled": cfg["schedule_enabled"],
            "start_time": cfg["start_time"],
            "stop_time": cfg["stop_time"],
            "save_dir": cfg["save_dir"],
            "sensitivity": cfg["sensitivity"],
            "disk": disk_info,
        }

    def list_clips(self):
        save_dir = self.get_cfg("save_dir")
        if not os.path.isdir(save_dir):
            return []
        entries = {}
        try:
            for name in os.listdir(save_dir):
                m = CLIP_RE.match(name)
                if not m:
                    continue
                stem, ext = m.group(1), m.group(2)
                item = entries.setdefault(stem, {"id": stem, "has_mp4": False, "has_jpg": False, "size_bytes": 0})
                full = os.path.join(save_dir, name)
                if ext == "mp4":
                    item["has_mp4"] = True
                    try:
                        item["size_bytes"] = os.path.getsize(full)
                    except OSError:
                        pass
                else:
                    item["has_jpg"] = True
        except OSError as exc:
            self.last_error = f"Cannot list save_dir: {exc}"
            return []

        clips = []
        for stem in sorted(entries.keys(), reverse=True):
            info = entries[stem]
            if not (info["has_mp4"] or info["has_jpg"]):
                continue
            try:
                dt = datetime.datetime.strptime(stem, "%Y%m%d_%H%M%S")
                ts_label = dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                ts_label = stem
            clips.append({
                "id": stem,
                "timestamp": ts_label,
                "video": f"/clips/{stem}.mp4" if info["has_mp4"] else None,
                "thumb": f"/clips/{stem}.jpg" if info["has_jpg"] else None,
                "size_mb": round(info["size_bytes"] / (1024 * 1024), 2),
            })
        return clips

    def delete_clip(self, clip_id):
        if not re.match(r"^\d{8}_\d{6}$", clip_id):
            raise ValueError("Invalid clip id")
        save_dir = self.get_cfg("save_dir")
        removed = False
        for ext in ("mp4", "jpg"):
            p = os.path.join(save_dir, f"{clip_id}.{ext}")
            if os.path.exists(p):
                os.remove(p)
                removed = True
        return removed

    def _prune_old_clips(self, save_dir):
        max_clips = int(self.get_cfg("max_clips") or 500)
        if max_clips <= 0:
            return
        try:
            stems = sorted({
                m.group(1)
                for name in os.listdir(save_dir)
                for m in [CLIP_RE.match(name)]
                if m
            })
            if len(stems) <= max_clips:
                return
            for stem in stems[: len(stems) - max_clips]:
                for ext in ("mp4", "jpg"):
                    p = os.path.join(save_dir, f"{stem}.{ext}")
                    if os.path.exists(p):
                        os.remove(p)
        except Exception as exc:
            print(f"Prune warning: {exc}", flush=True)

    def _start_live_locked(self):
        cfg = self.get_cfg()
        preset = PRESETS[cfg["resolution"]]
        self.picam2 = Picamera2()
        cam_cfg = self.picam2.create_video_configuration(
            main={"size": preset["main"]},
            raw={"size": preset["raw"]},
            buffer_count=2,
            controls={"FrameRate": preset["fps"], **self._af_controls()},
        )
        self.picam2.configure(cam_cfg)
        self.mjpeg_output.clear()
        self.picam2.start_recording(MJPEGEncoder(), FileOutput(self.mjpeg_output))
        self.mode = "live"
        self.last_error = ""
        print(f"Mode -> live ({cfg['resolution']})", flush=True)

    def _start_motion_locked(self):
        cfg = self.get_cfg()
        preset = PRESETS[cfg["resolution"]]
        # Clamp recording main size to <= 1280x960 (or 1920x1080) so VC4 H.264 fits CMA memory.
        if preset["main"][0] > 1920 or preset["main"][1] > 1080:
            main_size = (1024, 768)
            raw_size = (2328, 1748)
        else:
            main_size = preset["main"]
            raw_size = preset["raw"]

        self.picam2 = Picamera2()
        cam_cfg = self.picam2.create_video_configuration(
            main={"size": main_size},
            lores={"size": (LORES_W, LORES_H), "format": "YUV420"},
            raw={"size": raw_size},
            buffer_count=2,
            controls={"FrameRate": MOTION_FPS, **self._af_controls()},
        )
        self.picam2.configure(cam_cfg)
        self.circular_output = TimedCircularOutput(buffersize=CIRCULAR_FRAMES)
        encoder = H264Encoder(
            bitrate=1500000,
            repeat=True,
            iperiod=10,
            framerate=MOTION_FPS,
            enable_sps_framerate=True,
        )
        self.picam2.start_recording(encoder, self.circular_output)
        self.mode = "motion"
        self.last_error = ""
        print(f"Mode -> motion ({main_size[0]}x{main_size[1]}@{MOTION_FPS})", flush=True)

    def _stop_camera_locked(self):
        self.recording_clip = False
        if self.circular_output is not None:
            try:
                self.circular_output.stop()
            except Exception:
                pass
            self.circular_output = None
        if self.picam2 is not None:
            try:
                self.picam2.stop_recording()
            except Exception:
                pass
            try:
                self.picam2.close()
            except Exception:
                pass
            self.picam2 = None
        self.mjpeg_output.clear()
        self.mode = "idle"

    def _capture_motion_clip(self):
        save_dir = self.get_cfg("save_dir")
        os.makedirs(save_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        jpg_path = os.path.join(save_dir, f"{stamp}.jpg")
        mp4_path = os.path.join(save_dir, f"{stamp}.mp4")
        if os.path.exists(mp4_path) or os.path.exists(jpg_path):
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            jpg_path = os.path.join(save_dir, f"{stamp}.jpg")
            mp4_path = os.path.join(save_dir, f"{stamp}.mp4")

        tmp_fd, tmp_h264 = tempfile.mkstemp(prefix="raspiw_", suffix=".h264", dir="/tmp")
        os.close(tmp_fd)
        tmp_mp4 = tmp_h264[:-5] + ".mp4"
        tmp_jpg = tmp_h264[:-5] + ".jpg"

        self.recording_clip = True
        self.last_motion_at = stamp
        print(f"Motion triggered -> capturing {stamp}", flush=True)
        try:
            # 1. Grab thumbnail at the movement moment.
            with self.cam_lock:
                if self.picam2 is None or self.mode != "motion":
                    return
                req = self.picam2.capture_request()
                try:
                    img = req.make_image("main")
                finally:
                    req.release()
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(tmp_jpg, format="JPEG", quality=85)

            # 2. Flush circular -2s pre-buffer and continue recording for +8s.
            with self.cam_lock:
                if self.circular_output is None or self.mode != "motion":
                    return
                self.circular_output.fileoutput = tmp_h264
                self.circular_output.start()

            deadline = time.monotonic() + POST_SECONDS
            self.wakeup.clear()
            while time.monotonic() < deadline:
                if self.stop_event.is_set() or self._desired_mode() != "motion":
                    break
                if self.wakeup.wait(0.2):
                    self.wakeup.clear()

            with self.cam_lock:
                actual_fps = float(MOTION_FPS)
                if self.circular_output is not None:
                    self.circular_output.stop()
                    co = self.circular_output
                    if co.written_frames > 1 and co.first_ts is not None and co.last_ts is not None:
                        span_s = (co.last_ts - co.first_ts) / 1_000_000.0
                        if span_s > 0.5:
                            actual_fps = max(1.0, min(30.0, (co.written_frames - 1) / span_s))
                    self.circular_output.fileoutput = None

            # 3. Remux raw H.264 to faststart MP4 locally in /tmp, then move to save_dir.
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-fflags", "+genpts", "-r", f"{actual_fps:.3f}",
                    "-i", tmp_h264, "-c:v", "copy", "-movflags", "+faststart",
                    tmp_mp4,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()}")
            shutil.move(tmp_jpg, jpg_path)
            shutil.move(tmp_mp4, mp4_path)
            self._prune_old_clips(save_dir)
            print(f"Saved clip {mp4_path}", flush=True)
        except Exception as exc:
            self.last_error = f"Clip save error: {exc}"
            print(self.last_error, flush=True)
        finally:
            self.recording_clip = False
            for p in (tmp_h264, tmp_mp4, tmp_jpg):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    def _run_motion_loop(self):
        bg = None
        consec = 0
        warmup_until = time.monotonic() + 2.5
        cooldown_until = 0.0

        while not self.stop_event.is_set():
            if self._desired_mode() != "motion":
                return

            if self.manual_trigger.is_set():
                self.manual_trigger.clear()
                self._capture_motion_clip()
                bg = None
                consec = 0
                cooldown_until = time.monotonic() + 2.0
                continue

            try:
                with self.cam_lock:
                    if self.picam2 is None or self.mode != "motion":
                        return
                    arr = self.picam2.capture_array("lores")
            except Exception as exc:
                self.last_error = f"Capture error: {exc}"
                time.sleep(0.5)
                continue

            y = arr[:LORES_H, :LORES_W]
            small = y.reshape(60, 4, 80, 4).mean(axis=(1, 3))

            if bg is None:
                bg = small
            else:
                now = time.monotonic()
                if now >= warmup_until and now >= cooldown_until:
                    delta = small - bg
                    centered = np.abs(delta - np.median(delta))
                    changed_pct = float(np.mean(centered > 12.0) * 100.0)
                    thresh = SENSITIVITY_MAP.get(self.get_cfg("sensitivity"), 2.5)
                    if changed_pct >= thresh:
                        consec += 1
                    else:
                        consec = 0
                    if consec >= 2:
                        consec = 0
                        self._capture_motion_clip()
                        bg = None
                        cooldown_until = time.monotonic() + 2.0
                        continue
                bg = 0.9 * bg + 0.1 * small

            self.wakeup.wait(0.15)
            self.wakeup.clear()

    def _run(self):
        while not self.stop_event.is_set():
            # Auto-clear live_requested once grace window passes with 0 active stream clients.
            with self.cfg_lock:
                if self.live_requested and self.live_clients == 0 and self.last_live_activity > 0:
                    if time.monotonic() - self.last_live_activity >= 4.0:
                        self.live_requested = False
                        self.last_live_activity = 0.0

            target = self._desired_mode()
            if target != self.mode:
                try:
                    with self.cam_lock:
                        self._stop_camera_locked()
                        if target == "live":
                            self._start_live_locked()
                        elif target == "motion":
                            self._start_motion_locked()
                except Exception as exc:
                    self.last_error = f"Camera switch error ({target}): {exc}"
                    print(self.last_error, flush=True)
                    with self.cam_lock:
                        self._stop_camera_locked()
                    self.wakeup.wait(2.0)
                    self.wakeup.clear()
                    continue

            if self.mode == "motion":
                self._run_motion_loop()
            else:
                self.wakeup.wait(1.0)
                self.wakeup.clear()

    def stop(self):
        self.stop_event.set()
        self.wakeup.set()
        self.thread.join(timeout=5.0)
        with self.cam_lock:
            self._stop_camera_locked()


def render_index(status):
    options = "\n".join(
        f'<option value="{html.escape(p["id"])}"{" selected" if p["id"] == status["resolution"] else ""}>{html.escape(p["label"])}</option>'
        for p in status["presets"]
    )
    locked = status["af_locked"]
    lp = status["lens_position"]
    motion_on = status["motion_enabled"]
    sched_on = status["schedule_enabled"]
    sens = status["sensitivity"]
    sens_opts = "".join(
        f'<option value="{s}"{" selected" if s == sens else ""}>{s.capitalize()}</option>'
        for s in ("high", "medium", "low")
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>raspiw camera</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background: #111;
      color: #eee;
      font-family: system-ui, -apple-system, sans-serif;
      padding: 16px;
      max-width: 1120px;
      margin-inline: auto;
    }}
    h1 {{ font-size: 18px; margin: 0; font-weight: 600; }}
    .card {{
      background: #1a1a1a;
      border: 1px solid #2b2b2b;
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 14px;
    }}
    .row {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      align-items: center;
    }}
    .between {{ justify-content: space-between; }}
    .badge {{
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: #2a2a2a;
      color: #ccc;
    }}
    .badge.active {{ background: #1d4d2f; color: #7ee787; }}
    .badge.paused {{ background: #4a3b18; color: #f2cc60; }}
    .badge.rec {{ background: #6b1d24; color: #ff8e8e; }}
    .btn, select, input[type=text], input[type=time] {{
      background: #222;
      color: #eee;
      border: 1px solid #3c3c3c;
      border-radius: 5px;
      padding: 5px 10px;
      font-size: 13px;
    }}
    .btn {{ cursor: pointer; }}
    .btn:hover {{ background: #2c2c2c; }}
    .btn.primary {{ background: #2b4c7e; border-color: #5b8fd9; color: #fff; }}
    .btn.danger {{ background: #642228; border-color: #a6444c; color: #fff; }}
    .btn:disabled {{ opacity: 0.55; cursor: default; }}
    label {{ display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: #bbb; }}
    input[type=range] {{ width: 110px; accent-color: #7ab7ff; }}
    input[type=text] {{ min-width: 220px; }}
    a {{ color: #7ab7ff; text-decoration: none; font-size: 13px; }}
    a:hover {{ text-decoration: underline; }}
    .muted {{ color: #888; font-size: 12px; }}
    #livePanel {{ display: none; text-align: center; }}
    #livePanel.open {{ display: block; }}
    #stream {{
      max-width: 100%;
      max-height: 70vh;
      border-radius: 6px;
      background: #000;
      display: block;
      margin: 0 auto 10px auto;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
      gap: 12px;
      margin-top: 10px;
    }}
    .clip {{
      background: #141414;
      border: 1px solid #2b2b2b;
      border-radius: 6px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .clip img {{
      width: 100%;
      aspect-ratio: 4 / 3;
      object-fit: cover;
      background: #000;
      cursor: pointer;
      display: block;
    }}
    .clip-meta {{
      padding: 8px 10px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 12px;
      color: #bbb;
      gap: 6px;
    }}
    dialog {{
      background: #181818;
      color: #eee;
      border: 1px solid #3c3c3c;
      border-radius: 8px;
      max-width: 92vw;
      padding: 12px;
    }}
    dialog::backdrop {{ background: rgba(0, 0, 0, 0.78); }}
    dialog video {{ max-width: 85vw; max-height: 75vh; display: block; background: #000; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="row between">
      <div class="row">
        <h1>raspiw &middot; IMX519</h1>
        <span id="motionBadge" class="badge">{html.escape(status["motion_state"])}</span>
        <span id="msg" class="muted"></span>
      </div>
      <div class="row">
        <button id="motionBtn" class="btn {"danger" if motion_on else "primary"}" type="button">
          {"Stop Motion Detection" if motion_on else "Start Motion Detection"}
        </button>
        <button id="liveBtn" class="btn" type="button">Open Live View</button>
      </div>
    </div>
  </div>

  <div id="livePanel" class="card">
    <img id="stream" alt="Live camera stream">
    <div class="row" style="justify-content:center;">
      <select id="res" aria-label="Resolution">{options}</select>
      <a href="/snapshot.jpg" target="_blank">Snapshot</a>
    </div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <strong style="font-size:13px;">Focus</strong>
      <button id="lockBtn" class="btn {"primary" if locked else ""}" type="button">
        {"Unlock AF" if locked else "Lock AF"}
      </button>
      <button id="refocusBtn" class="btn" type="button">Refocus</button>
      <label title="Manual lens position (diopters: 0 = infinity)">
        Pos
        <input id="lens" type="range" min="0" max="15" step="0.25" value="{lp:.2f}">
        <span id="lensVal">{lp:.2f} dpt</span>
      </label>
    </div>
    <div class="row">
      <strong style="font-size:13px;">Motion Settings</strong>
      <label><input id="schedEnabled" type="checkbox" {"checked" if sched_on else ""}> Schedule</label>
      <label>Start <input id="startTime" type="time" value="{html.escape(status["start_time"])}"></label>
      <label>Stop <input id="stopTime" type="time" value="{html.escape(status["stop_time"])}"></label>
      <label>Sensitivity <select id="sens">{sens_opts}</select></label>
      <label>Save path <input id="saveDir" type="text" value="{html.escape(status["save_dir"])}"></label>
      <button id="saveCfgBtn" class="btn" type="button">Save Settings</button>
      <button id="testClipBtn" class="btn" type="button">Test Clip</button>
    </div>
  </div>

  <div class="card">
    <div class="row between">
      <div class="row">
        <strong style="font-size:14px;">Motion Clips</strong>
        <span id="diskInfo" class="muted"></span>
      </div>
      <button id="refreshClipsBtn" class="btn" type="button">Refresh</button>
    </div>
    <div id="clipsGrid" class="grid"></div>
  </div>

  <dialog id="playerDialog">
    <video id="playerVideo" controls autoplay></video>
    <div class="row between" style="margin-top:8px;">
      <span id="playerTitle" class="muted"></span>
      <div class="row">
        <a id="playerDownload" download>Download MP4</a>
        <button id="closeModalBtn" class="btn" type="button">Close</button>
      </div>
    </div>
  </dialog>

  <script>
    const msg = document.getElementById("msg");
    const motionBadge = document.getElementById("motionBadge");
    const motionBtn = document.getElementById("motionBtn");
    const liveBtn = document.getElementById("liveBtn");
    const livePanel = document.getElementById("livePanel");
    const streamImg = document.getElementById("stream");
    const resSel = document.getElementById("res");
    const lockBtn = document.getElementById("lockBtn");
    const refocusBtn = document.getElementById("refocusBtn");
    const lens = document.getElementById("lens");
    const lensVal = document.getElementById("lensVal");
    const schedEnabled = document.getElementById("schedEnabled");
    const startTime = document.getElementById("startTime");
    const stopTime = document.getElementById("stopTime");
    const sensSel = document.getElementById("sens");
    const saveDir = document.getElementById("saveDir");
    const saveCfgBtn = document.getElementById("saveCfgBtn");
    const testClipBtn = document.getElementById("testClipBtn");
    const refreshClipsBtn = document.getElementById("refreshClipsBtn");
    const clipsGrid = document.getElementById("clipsGrid");
    const diskInfo = document.getElementById("diskInfo");
    const playerDialog = document.getElementById("playerDialog");
    const playerVideo = document.getElementById("playerVideo");
    const playerTitle = document.getElementById("playerTitle");
    const playerDownload = document.getElementById("playerDownload");
    const closeModalBtn = document.getElementById("closeModalBtn");

    let state = {{
      af_locked: {"true" if locked else "false"},
      motion_enabled: {"true" if motion_on else "false"},
      live_open: false,
    }};

    async function api(url, payload) {{
      const resp = await fetch(url, payload ? {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload),
      }} : undefined);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
      return data;
    }}

    function renderStatus(s) {{
      state.af_locked = Boolean(s.af_locked);
      state.motion_enabled = Boolean(s.motion_enabled);
      motionBadge.textContent = s.motion_state;
      motionBadge.className = "badge";
      if (s.recording_clip) motionBadge.classList.add("rec");
      else if (s.motion_state === "Active") motionBadge.classList.add("active");
      else if (s.motion_state.startsWith("Paused") || s.motion_state.startsWith("Outside")) motionBadge.classList.add("paused");

      motionBtn.textContent = state.motion_enabled ? "Stop Motion Detection" : "Start Motion Detection";
      motionBtn.className = "btn " + (state.motion_enabled ? "danger" : "primary");

      lockBtn.textContent = state.af_locked ? "Unlock AF" : "Lock AF";
      lockBtn.classList.toggle("primary", state.af_locked);
      if (typeof s.lens_position === "number") {{
        lens.value = s.lens_position.toFixed(2);
        lensVal.textContent = s.lens_position.toFixed(2) + " dpt";
      }}
      if (s.disk) {{
        diskInfo.textContent = `(${{s.disk.free_mb}} MB free of ${{s.disk.total_mb}} MB)`;
      }}
      if (s.last_error) msg.textContent = s.last_error;
    }}

    async function refreshStatus() {{
      try {{
        const s = await api("/status");
        renderStatus(s);
      }} catch (err) {{
        msg.textContent = err.message;
      }}
    }}

    function setLiveOpen(open) {{
      state.live_open = open;
      livePanel.classList.toggle("open", open);
      liveBtn.textContent = open ? "Close Live View" : "Open Live View";
      liveBtn.classList.toggle("primary", open);
      if (open) {{
        streamImg.src = "/stream.mjpg?t=" + Date.now();
      }} else {{
        streamImg.removeAttribute("src");
      }}
    }}

    liveBtn.addEventListener("click", async () => {{
      const next = !state.live_open;
      msg.textContent = next ? "Opening live view (pausing motion)..." : "Closing live view...";
      try {{
        await api("/live", {{ enabled: next }});
        setLiveOpen(next);
        await refreshStatus();
        msg.textContent = "";
      }} catch (err) {{
        msg.textContent = err.message;
      }}
    }});

    streamImg.addEventListener("error", () => {{
      if (state.live_open) {{
        setTimeout(() => {{
          if (state.live_open) streamImg.src = "/stream.mjpg?t=" + Date.now();
        }}, 1500);
      }}
    }});

    resSel.addEventListener("change", async () => {{
      resSel.disabled = true;
      msg.textContent = "Switching resolution...";
      try {{
        await api("/resolution", {{ resolution: resSel.value }});
        if (state.live_open) streamImg.src = "/stream.mjpg?t=" + Date.now();
        msg.textContent = "";
      }} catch (err) {{
        msg.textContent = err.message;
      }} finally {{
        resSel.disabled = false;
      }}
    }});

    motionBtn.addEventListener("click", async () => {{
      motionBtn.disabled = true;
      const next = !state.motion_enabled;
      try {{
        if (next && state.live_open) setLiveOpen(false);
        await api("/motion/config", {{ motion_enabled: next }});
        await refreshStatus();
        msg.textContent = "";
      }} catch (err) {{
        msg.textContent = err.message;
      }} finally {{
        motionBtn.disabled = false;
      }}
    }});

    saveCfgBtn.addEventListener("click", async () => {{
      saveCfgBtn.disabled = true;
      msg.textContent = "Saving...";
      try {{
        await api("/motion/config", {{
          schedule_enabled: schedEnabled.checked,
          start_time: startTime.value,
          stop_time: stopTime.value,
          sensitivity: sensSel.value,
          save_dir: saveDir.value.trim(),
        }});
        await refreshStatus();
        await loadClips();
        msg.textContent = "Settings saved";
      }} catch (err) {{
        msg.textContent = "Save failed: " + err.message;
      }} finally {{
        saveCfgBtn.disabled = false;
      }}
    }});

    testClipBtn.addEventListener("click", async () => {{
      msg.textContent = "Capturing 10s test clip...";
      try {{
        await api("/motion/trigger", {{}});
        setTimeout(refreshStatus, 500);
        setTimeout(loadClips, 9500);
      }} catch (err) {{
        msg.textContent = err.message;
      }}
    }});

    lockBtn.addEventListener("click", async () => {{
      try {{
        const data = await api("/focus", {{ locked: !state.af_locked }});
        renderStatus({{ ...data, motion_state: motionBadge.textContent, motion_enabled: state.motion_enabled }});
        msg.textContent = data.af_locked ? "AF locked" : "AF continuous";
      }} catch (err) {{
        msg.textContent = err.message;
      }}
    }});

    refocusBtn.addEventListener("click", async () => {{
      refocusBtn.disabled = true;
      msg.textContent = "Focusing...";
      try {{
        const data = await api("/focus", {{ action: "cycle" }});
        renderStatus({{ ...data, motion_state: motionBadge.textContent, motion_enabled: state.motion_enabled }});
        msg.textContent = data.cycle_ok === false ? "AF did not lock (low contrast)" : "Focused";
      }} catch (err) {{
        msg.textContent = err.message;
      }} finally {{
        refocusBtn.disabled = false;
      }}
    }});

    lens.addEventListener("input", () => {{
      lensVal.textContent = Number(lens.value).toFixed(2) + " dpt";
    }});

    lens.addEventListener("change", async () => {{
      try {{
        const data = await api("/focus", {{ locked: true, lens_position: Number(lens.value) }});
        renderStatus({{ ...data, motion_state: motionBadge.textContent, motion_enabled: state.motion_enabled }});
        msg.textContent = "Focus set";
      }} catch (err) {{
        msg.textContent = err.message;
      }}
    }});

    async function loadClips() {{
      try {{
        const data = await api("/clips");
        clipsGrid.innerHTML = "";
        if (!data.clips.length) {{
          clipsGrid.innerHTML = '<div class="muted">No motion clips yet.</div>';
          return;
        }}
        for (const c of data.clips) {{
          const card = document.createElement("div");
          card.className = "clip";
          const img = document.createElement("img");
          img.src = c.thumb || "";
          img.alt = c.timestamp;
          img.loading = "lazy";
          img.addEventListener("click", () => {{
            if (!c.video) return;
            playerTitle.textContent = `${{c.timestamp}} (${{c.size_mb}} MB)`;
            playerVideo.src = c.video;
            playerDownload.href = c.video;
            playerDialog.showModal();
          }});
          const meta = document.createElement("div");
          meta.className = "clip-meta";
          const label = document.createElement("span");
          label.textContent = c.timestamp + (c.video ? ` (${{c.size_mb}} MB)` : " (saving...)");
          const del = document.createElement("button");
          del.className = "btn";
          del.textContent = "Delete";
          del.type = "button";
          del.addEventListener("click", async () => {{
            await api("/clips/delete", {{ id: c.id }});
            loadClips();
          }});
          meta.append(label, del);
          card.append(img, meta);
          clipsGrid.append(card);
        }}
      }} catch (err) {{
        msg.textContent = err.message;
      }}
    }}

    closeModalBtn.addEventListener("click", () => {{
      playerVideo.pause();
      playerVideo.removeAttribute("src");
      playerDialog.close();
    }});

    refreshClipsBtn.addEventListener("click", loadClips);
    window.addEventListener("beforeunload", () => {{
      if (state.live_open && navigator.sendBeacon) {{
        navigator.sendBeacon("/live", JSON.stringify({{ enabled: false }}));
      }}
    }});

    refreshStatus();
    loadClips();
    setInterval(refreshStatus, 5000);
    setInterval(loadClips, 15000);
  </script>
</body>
</html>
""".encode("utf-8")


class StreamingHandler(http.server.BaseHTTPRequestHandler):
    supervisor = None

    def log_message(self, format, *args):
        pass

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(min(length, 8192)).decode("utf-8", errors="replace")
        if not raw_body:
            return {}
        try:
            return json.loads(raw_body)
        except Exception:
            params = urllib.parse.parse_qs(raw_body)
            return {k: v[0] for k, v in params.items()}

    def _serve_clip_file(self, rel_name):
        if not CLIP_RE.match(rel_name):
            self.send_error(404)
            return
        save_dir = self.supervisor.get_cfg("save_dir")
        full_path = os.path.join(save_dir, rel_name)
        if not os.path.isfile(full_path):
            self.send_error(404)
            return

        size = os.path.getsize(full_path)
        ctype = "video/mp4" if rel_name.endswith(".mp4") else "image/jpeg"
        range_hdr = self.headers.get("Range")
        start, end = 0, size - 1
        status_code = 200

        if range_hdr and size > 0:
            m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
            if m:
                s_str, e_str = m.group(1), m.group(2)
                if s_str:
                    start = int(s_str)
                    end = int(e_str) if e_str else size - 1
                elif e_str:
                    start = max(0, size - int(e_str))
                    end = size - 1
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                status_code = 206

        length = (end - start + 1) if size > 0 else 0
        self.send_response(status_code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status_code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        try:
            with open(full_path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = render_index(self.supervisor.get_status())
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/status":
            self._send_json(200, self.supervisor.get_status())
            return

        if path == "/clips":
            self._send_json(200, {"clips": self.supervisor.list_clips()})
            return

        if path.startswith("/clips/"):
            self._serve_clip_file(path[len("/clips/"):])
            return

        if path == "/snapshot.jpg":
            if self.supervisor.mode != "live":
                self.send_error(409, "Open Live View to take a snapshot")
                return
            output = self.supervisor.mjpeg_output
            with output.condition:
                while output.frame is None:
                    output.condition.wait(timeout=5.0)
                    if output.frame is None:
                        self.send_error(503, "Camera frame not ready")
                        return
                frame = output.frame
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Length", str(len(frame)))
            self.end_headers()
            self.wfile.write(frame)
            return

        if path == "/stream.mjpg":
            self.supervisor.stream_client_enter()
            try:
                # Wait briefly for supervisor to switch from motion -> live if needed.
                deadline = time.monotonic() + 8.0
                while self.supervisor.mode != "live" and time.monotonic() < deadline:
                    time.sleep(0.1)
                if self.supervisor.mode != "live":
                    self.send_error(503, "Live View failed to start")
                    return

                output = self.supervisor.mjpeg_output
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                while self.supervisor.mode == "live":
                    with output.condition:
                        output.condition.wait(timeout=2.0)
                        frame = output.frame
                    if frame is None:
                        continue
                    self.wfile.write(b"--FRAME\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            finally:
                self.supervisor.stream_client_exit()
            return

        self.send_error(404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            data = self._read_body()
        except Exception:
            self._send_json(400, {"ok": False, "error": "Invalid request body"})
            return

        try:
            if path == "/live":
                self.supervisor.set_live_view(bool(data.get("enabled")))
                self._send_json(200, {"ok": True, **self.supervisor.get_status()})
                return
            if path == "/resolution":
                active = self.supervisor.set_resolution(data.get("resolution"))
                self._send_json(200, {"ok": True, "resolution": active})
                return
            if path == "/focus":
                res = self.supervisor.set_focus(
                    locked=data.get("locked"),
                    lens_position=data.get("lens_position"),
                    action=data.get("action"),
                )
                self._send_json(200, res)
                return
            if path == "/motion/config":
                self.supervisor.set_motion_config(data)
                self._send_json(200, {"ok": True, **self.supervisor.get_status()})
                return
            if path == "/motion/trigger":
                self.supervisor.trigger_test_clip()
                self._send_json(200, {"ok": True})
                return
            if path == "/clips/delete":
                removed = self.supervisor.delete_clip(str(data.get("id", "")))
                self._send_json(200, {"ok": removed})
                return
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return

        self.send_error(404)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    supervisor = CameraSupervisor()
    StreamingHandler.supervisor = supervisor
    server = ThreadingHTTPServer(("", PORT), StreamingHandler)

    def shutdown_handler(signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown_handler)
    signal.signal(signal.SIGINT, shutdown_handler)

    print(f"Serving raspiw camera on http://0.0.0.0:{PORT}/", flush=True)
    try:
        server.serve_forever()
    finally:
        supervisor.stop()


if __name__ == "__main__":
    main()
