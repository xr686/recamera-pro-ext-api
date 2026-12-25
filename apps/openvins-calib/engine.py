"""engine.py -- capture/recording/session engine for openvins-calib.

Reuses the verified rec_sync.py pipeline (temp/openvins-rec-step1):
  * broker FrameSource 1280x720@30fps NV12 (pts_us = CLOCK_MONOTONIC us)
  * IIO ICM42670 200Hz (scan 24B: >6h + pad4 + <q ts, CLOCK_REALTIME ns)
  * software clock alignment: periodic (time_ns, monotonic_ns) pairs,
    linear offset interpolation maps frame pts to REALTIME ns.
  * IIO state is ALWAYS restored after recording (restore_verify.json).

Lightweight by design: frames processed at 8fps preview / record_fps
(5-15, default 10) recording; corner detection on 640x360 downscaled
gray with FAST_CHECK; preview JPEG at 5fps. Camera hub auto-releases
the broker lock after 8s without UI activity.
"""
from __future__ import annotations

import collections
import csv
import json
import os
import queue
import shutil
import statistics
import struct
import threading
import time
import zipfile

import cv2
import numpy as np

import calib_core as cc

IIO_DIR = "/sys/bus/iio/devices/iio:device1"
IIO_DEV = "/dev/iio:device1"
CHANS = ["in_accel_x", "in_accel_y", "in_accel_z",
         "in_anglvel_x", "in_anglvel_y", "in_anglvel_z", "in_timestamp"]
PROC_W, PROC_H = 640, 360
IDLE_RELEASE_S = 8.0


def _rd(p):
    with open(p) as f:
        return f.read().strip()


def _wr(p, v):
    with open(p, "w") as f:
        f.write(str(v))


class ClockMap:
    def __init__(self):
        self.samples = []

    def sample(self):
        r, m = time.time_ns(), time.monotonic_ns()
        self.samples.append((r, m))
        return r, m

    def offset_at(self, mono_ns):
        s = self.samples
        if not s:
            return 0
        if len(s) == 1:
            return s[0][0] - s[0][1]
        for i in range(len(s) - 1):
            r0, m0 = s[i]
            r1, m1 = s[i + 1]
            if m0 <= mono_ns <= m1:
                if m1 == m0:
                    return r0 - m0
                w = (mono_ns - m0) / (m1 - m0)
                return int((r0 - m0) * (1 - w) + (r1 - m1) * w)
        if mono_ns < s[0][1]:
            return s[0][0] - s[0][1]
        return s[-1][0] - s[-1][1]


class Engine:
    def __init__(self, data_root, record_fps=10.0, default_duration=90.0):
        self.data_root = data_root
        os.makedirs(data_root, exist_ok=True)
        self.record_fps = float(record_fps)
        self.default_duration = float(default_duration)
        self.lock = threading.RLock()
        self.err = ""
        self.preview_jpg = None
        self.last_touch = 0.0
        self.hub_thread = None
        self.hub_stop = threading.Event()
        self.rec = None          # active recording state
        self.last_rec = None     # finished recording (for UI quality step)
        self.jobs = {}           # (session, kind) -> job dict
        self.live = {"processed": 0, "found": 0}

    # ---------------- camera hub ----------------
    def touch(self):
        self.last_touch = time.monotonic()
        self.ensure_hub()

    def ensure_hub(self):
        with self.lock:
            if self.hub_thread is None or not self.hub_thread.is_alive():
                self.hub_stop.clear()
                self.preview_jpg = None  # stale preview must not fake readiness
                self.hub_thread = threading.Thread(
                    target=self._hub_loop, name="cam-hub", daemon=True)
                self.hub_thread.start()

    def _hub_loop(self):
        src = None
        try:
            from recamera_ext import FrameSource, FrameConfig
            src = FrameSource(config=FrameConfig(width=1280, height=720),
                              timeout_ms=8000)
        except Exception as e:
            self.err = f"camera init: {e}"
            print(f"[openvins-calib] {self.err}", flush=True)
            return
        next_proc = 0.0
        next_prev = 0.0
        next_clock = 0.0
        next_det = 0.0
        det_found, det_corners = False, None
        try:
            while not self.hub_stop.is_set():
                try:
                    f = src.acquire()
                except Exception:
                    if self.hub_stop.is_set():
                        break
                    continue
                now = time.monotonic()
                rec = self.rec
                if rec and rec["state"] == "recording":
                    if now - rec["t0_mono"] >= rec["duration"]:
                        self._cam_end(rec)
                    if now >= next_clock:
                        next_clock = now + 10.0
                        rec["clock"].sample()
                saving = rec if (rec and rec["state"] == "recording"
                                 and not rec["cam_stop"]) else None
                proc_fps = saving["fps"] if saving else 8.0
                if now < next_proc:
                    continue
                next_proc = now + 1.0 / proc_fps
                try:
                    # f.array is the NV12 **Y plane only** (720x1280 uint8),
                    # i.e. true grayscale. The old cvtColor(YUV2BGR_NV12) on it
                    # was wrong (green cast + broken geometry: NV12 needs h*3/2
                    # rows). Zero-copy view is valid only until next acquire().
                    gray = f.array
                except Exception as e:
                    self.err = f"proc: {e}"
                    continue
                # corner detection decoupled from save ticks: real scenes cost
                # ~1.3s per findChessboardCorners at 640x360 on A53, so detect
                # at 320x180 ~2fps (lightweight) and reuse for overlay/metrics.
                if now >= next_det:
                    next_det = now + 0.5
                    try:
                        tiny = cv2.resize(gray, (PROC_W // 2, PROC_H // 2),
                                          interpolation=cv2.INTER_AREA)
                        det_found, corners_t = cc.detect_corners(tiny)
                        det_corners = (corners_t * 2.0) if det_found else None
                    except Exception as e:
                        self.err = f"detect: {e}"
                        det_found, det_corners = False, None
                    self.live["processed"] += 1
                    self.live["found"] += int(det_found)
                    if saving:
                        elapsed = now - saving["t0_mono"]
                        phase = min(2, int(elapsed / saving["duration"] * 3))
                        cx = cy = None
                        if det_found:
                            cx, cy = cc.board_center_norm(det_corners,
                                                          PROC_W, PROC_H)
                            saving["cov_grid"][cc.coverage_cell(cx, cy)] += 1
                        saving["det_rows"].append(
                            {"elapsed": round(elapsed, 3), "phase": phase,
                             "found": int(det_found), "cx": cx, "cy": cy})
                        saving["processed"] += 1
                        saving["found"] += int(det_found)
                        saving["phase_stats"][phase]["n"] += 1
                        saving["phase_stats"][phase]["found"] += int(det_found)
                if saving:
                    mono_ns = int(f.pts_us * 1000)
                    if mono_ns >= saving["t0_mono_ns"]:
                        t_ns = mono_ns + saving["clock"].offset_at(mono_ns)
                        try:
                            # owned copy: writer thread consumes this after the
                            # next acquire() releases the frame lease
                            saving["frame_q"].put((t_ns, gray.copy()),
                                                  timeout=2.0)
                        except queue.Full:
                            saving["q_full"] += 1
                if now >= next_prev:
                    next_prev = now + 0.2
                    try:
                        # SDK assembles Y+UV planes into full NV12 then converts
                        # (uses bundled cv2 via app.py sys.path bootstrap).
                        # Only needed at preview ticks (5fps), not every tick.
                        bgr = f.to_bgr()
                        # seq7: full-resolution preview (1280x720, no
                        # downscale) + JPEG q85 — 640x360 q70 looked blurry.
                        vis = bgr
                        if det_found and det_corners is not None:
                            # det_corners live in PROC_W/H space; scale up
                            sx = vis.shape[1] / PROC_W
                            sy = vis.shape[0] / PROC_H
                            corners_full = det_corners * np.array(
                                [sx, sy], dtype=np.float32)
                            cv2.drawChessboardCorners(vis, cc.PATTERN,
                                                      corners_full, True)
                        ok, buf = cv2.imencode(
                            ".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok:
                            self.preview_jpg = buf.tobytes()
                    except Exception:
                        pass
                if not self.rec and now - self.last_touch > IDLE_RELEASE_S:
                    break
        finally:
            try:
                src.close()
            except Exception:
                pass
            print("[openvins-calib] camera hub released", flush=True)

    # ---------------- recording ----------------
    def start_record(self, duration=None, square_mm=25.0, fps=None):
        with self.lock:
            if self.rec and self.rec["state"] in ("recording", "finalizing"):
                raise ValueError("recording already in progress")
            duration = float(duration or self.default_duration)
            duration = max(5.0, min(300.0, duration))
            fps = float(fps or self.record_fps)
            fps = max(5.0, min(15.0, fps))
            square_m = float(square_mm) / 1000.0
            if square_m not in (0.025, 0.030):
                raise ValueError("square_mm must be 25 or 30")
            self.touch()
        # wait for the hub to deliver a first preview frame (~2s broker connect)
        t_wait = time.monotonic()
        while self.preview_jpg is None and time.monotonic() - t_wait < 15:
            time.sleep(0.1)
        name = self._new_session_name()
        sdir = os.path.join(self.data_root, name)
        os.makedirs(os.path.join(sdir, "cam0", "data"), exist_ok=True)
        os.makedirs(os.path.join(sdir, "imu0"), exist_ok=True)
        orig = {
            "accel_sf": _rd(IIO_DIR + "/in_accel_sampling_frequency"),
            "gyro_sf": _rd(IIO_DIR + "/in_anglvel_sampling_frequency"),
            "buflen": _rd(IIO_DIR + "/buffer/length"),
            "watermark": _rd(IIO_DIR + "/buffer/watermark"),
        }
        en_before = {c: _rd(f"{IIO_DIR}/scan_elements/{c}_en") for c in CHANS}
        rec = {
            "session": name, "dir": sdir, "duration": duration,
            "square_m": square_m, "fps": fps,
            "state": "recording", "cam_stop": False,
            "t0_mono": time.monotonic(), "t0_ns": 0,
            "clock": ClockMap(), "orig_iio": orig, "en_before": en_before,
            "accel_scale": float(_rd(IIO_DIR + "/in_accel_scale")),
            "gyro_scale": float(_rd(IIO_DIR + "/in_anglvel_scale")),
            "frame_q": queue.Queue(maxsize=60),
            "cam_rows": [], "imu_raw": bytearray(),
            "imu_live": collections.deque(maxlen=600),
            "imu_ready": threading.Event(), "imu_stop": threading.Event(),
            "det_rows": [], "cov_grid": [0] * (cc.COV_COLS * cc.COV_ROWS),
            "processed": 0, "found": 0, "saved": 0, "q_full": 0,
            "phase_stats": [{"n": 0, "found": 0} for _ in range(3)],
            "quality": None, "err": "",
        }
        rec["imu_thread"] = threading.Thread(
            target=self._imu_loop, args=(rec,), name="imu", daemon=True)
        rec["writer_thread"] = threading.Thread(
            target=self._writer_loop, args=(rec,), name="writer", daemon=True)
        rec["imu_thread"].start()
        if not rec["imu_ready"].wait(timeout=10):
            rec["imu_stop"].set()
            raise RuntimeError("IMU init timeout")
        # wait for the gyro startup-invalid segment to pass so IMU strictly
        # covers the first saved frame (EuRoC requirement)
        t_wait = time.monotonic()
        while not rec["imu_live"] and time.monotonic() - t_wait < 5:
            time.sleep(0.02)
        time.sleep(0.05)
        rec["t0_mono"] = time.monotonic()
        rec["t0_mono_ns"] = int(rec["t0_mono"] * 1e9)
        rec["t0_ns"] = rec["clock"].sample()[0]
        rec["writer_thread"].start()
        with self.lock:
            self.rec = rec
            self.last_rec = None
        print(f"[openvins-calib] record start {name} dur={duration} fps={fps}",
              flush=True)
        return {"session": name, "duration": duration, "fps": fps}

    def _new_session_name(self):
        if time.gmtime().tm_year >= 2020:
            base = "calib-" + time.strftime("%Y%m%d-%H%M%S")
        else:
            base = "calib-s%d" % int(time.monotonic())
        name, k = base, 1
        while os.path.exists(os.path.join(self.data_root, name)):
            k += 1
            name = f"{base}-{k}"
        return name

    def _imu_loop(self, rec):
        fd = None
        try:
            _wr(IIO_DIR + "/in_accel_sampling_frequency", 200)
            _wr(IIO_DIR + "/in_anglvel_sampling_frequency", 200)
            for c in CHANS:
                _wr(f"{IIO_DIR}/scan_elements/{c}_en", 1)
            _wr(IIO_DIR + "/buffer/length", 2000)
            _wr(IIO_DIR + "/buffer/watermark", 100)
            _wr(IIO_DIR + "/buffer/enable", 1)
            rec["imu_ready"].set()
            fd = os.open(IIO_DEV, os.O_RDONLY | os.O_NONBLOCK)
            a_s, g_s = rec["accel_scale"], rec["gyro_scale"]
            while (not rec["imu_stop"].is_set()
                   and time.monotonic() < rec["t0_mono"] + rec["duration"] + 1.5):
                try:
                    b = os.read(fd, 24 * 512)
                except BlockingIOError:
                    time.sleep(0.002)
                    continue
                if not b:
                    continue
                rec["imu_raw"].extend(b)
                n = len(b) // 24
                for i in range(n):
                    ax, ay, az, gx, gy, gz = struct.unpack_from(">6h", b, i * 24)
                    ts = struct.unpack_from("<q", b, i * 24 + 16)[0]
                    gx, gy, gz = gx * g_s, gy * g_s, gz * g_s
                    if max(abs(gx), abs(gy), abs(gz)) > 4.0:
                        continue  # gyro startup invalid segment
                    rec["imu_live"].append(
                        (ts, ax * a_s, ay * a_s, az * a_s, gx, gy, gz))
        except Exception as e:
            rec["err"] += f" imu:{e}"
            rec["imu_ready"].set()
        finally:
            try:
                _wr(IIO_DIR + "/buffer/enable", 0)
            except Exception:
                pass
            if fd is not None:
                try:
                    os.close(fd)
                except Exception:
                    pass

    def _writer_loop(self, rec):
        data_dir = os.path.join(rec["dir"], "cam0", "data")
        while True:
            try:
                item = rec["frame_q"].get(timeout=0.5)
            except queue.Empty:
                if rec["cam_stop"] and rec["frame_q"].empty():
                    break
                continue
            if item is None:
                break
            t_ns, gray = item
            fn = f"{t_ns}.png"
            try:
                cv2.imwrite(os.path.join(data_dir, fn), gray,
                            [cv2.IMWRITE_PNG_COMPRESSION, 0])
                rec["cam_rows"].append((t_ns, fn))
                rec["saved"] += 1
            except Exception as e:
                rec["err"] += f" write:{e}"

    def stop_record(self):
        with self.lock:
            rec = self.rec
            if not rec or rec["state"] != "recording":
                raise ValueError("not recording")
            elapsed = time.monotonic() - rec["t0_mono"]
            rec["duration"] = max(1.0, elapsed)
        self._cam_end(rec)
        return {"session": rec["session"], "elapsed": round(elapsed, 1)}

    def _cam_end(self, rec):
        if rec["cam_stop"]:
            return
        rec["cam_stop"] = True
        rec["state"] = "finalizing"
        threading.Thread(target=self._finalize, args=(rec,),
                         name="finalize", daemon=True).start()

    def _finalize(self, rec):
        try:
            rec["imu_thread"].join(timeout=15)
            rec["imu_stop"].set()
            rec["clock"].sample()
            rec["frame_q"].put(None)
            rec["writer_thread"].join(timeout=60)
            samples = self._parse_imu(rec)
            cc.write_euroc_imu(os.path.join(rec["dir"], "imu0", "data.csv"),
                               samples)
            cc.write_euroc_cam_csv(os.path.join(rec["dir"], "cam0", "data.csv"),
                                   rec["cam_rows"])
            imu_sum = cc.imu_summary(samples, rec["t0_ns"], rec["duration"])
            quality = cc.quality_report(rec["det_rows"], imu_sum, rec["duration"])
            with open(os.path.join(rec["dir"], "quality.json"), "w") as fp:
                json.dump(quality, fp, indent=1)
            with open(os.path.join(rec["dir"], "det_log.csv"), "w",
                      newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["elapsed_s", "phase", "found", "cx_norm", "cy_norm"])
                for r in rec["det_rows"]:
                    w.writerow([r["elapsed"], r["phase"], r["found"],
                                "" if r["cx"] is None else round(r["cx"], 4),
                                "" if r["cy"] is None else round(r["cy"], 4)])
            with open(os.path.join(rec["dir"], "clock_map.csv"), "w",
                      newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["realtime_ns", "monotonic_ns", "offset_ns"])
                for r, m in rec["clock"].samples:
                    w.writerow([r, m, r - m])
            meta = {
                "tool": "openvins-calib v0.1.0", "board": "reCamera Pro RV1126B",
                "session": rec["session"], "duration_s": rec["duration"],
                "fps": rec["fps"], "square_m": rec["square_m"],
                "pattern": list(cc.PATTERN),
                "frames_saved": rec["saved"], "frames_processed": rec["processed"],
                "q_full": rec["q_full"], "imu_samples": len(samples),
                "imu": imu_sum, "orig_iio": rec["orig_iio"],
                "scan_en_before": rec["en_before"],
                "accel_scale": rec["accel_scale"], "gyro_scale": rec["gyro_scale"],
                "image": "1280x720 gray PNG comp0 (NV12 Y plane, source 1280x720@30fps)",
                "frame_clock": "pts_us=CLOCK_MONOTONIC us -> REALTIME ns via clock_map interp",
                "imu_clock": "CLOCK_REALTIME ns (ICM42670 200Hz)",
                "units": {"accel": "m/s^2", "gyro": "rad/s"},
                "errors": rec["err"],
            }
            with open(os.path.join(rec["dir"], "meta.json"), "w") as fp:
                json.dump(meta, fp, indent=1)
            rec["quality"] = quality
            rec["state"] = "done"
            print(f"[openvins-calib] record done {rec['session']} "
                  f"frames={rec['saved']} imu={len(samples)} "
                  f"pass={quality['pass']}", flush=True)
        except Exception as e:
            rec["state"] = "error"
            rec["err"] += f" finalize:{e}"
            print(f"[openvins-calib] finalize error: {e}", flush=True)
        finally:
            self._restore_iio(rec)
            with self.lock:
                if self.rec is rec:
                    self.last_rec = rec
                    self.rec = None

    def _parse_imu(self, rec):
        raw = rec["imu_raw"]
        n = len(raw) // 24
        a_s, g_s = rec["accel_scale"], rec["gyro_scale"]
        samples = []
        for i in range(n):
            ax, ay, az, gx, gy, gz = struct.unpack_from(">6h", raw, i * 24)
            ts = struct.unpack_from("<q", raw, i * 24 + 16)[0]
            samples.append((ts, ax * a_s, ay * a_s, az * a_s,
                            gx * g_s, gy * g_s, gz * g_s))
        while samples and max(abs(v) for v in samples[0][4:7]) > 4.0:
            samples.pop(0)
        samples.sort(key=lambda s: s[0])
        return samples

    def _restore_iio(self, rec):
        errs = []
        for c in CHANS:
            try:
                _wr(f"{IIO_DIR}/scan_elements/{c}_en", rec["en_before"][c])
            except Exception as e:
                errs.append(repr(e)[:80])
        for k, p in [("accel_sf", "/in_accel_sampling_frequency"),
                     ("gyro_sf", "/in_anglvel_sampling_frequency"),
                     ("buflen", "/buffer/length"),
                     ("watermark", "/buffer/watermark")]:
            try:
                _wr(IIO_DIR + p, rec["orig_iio"][k])
            except Exception as e:
                errs.append(repr(e)[:80])
        try:
            verify = {
                "accel_sf": _rd(IIO_DIR + "/in_accel_sampling_frequency"),
                "gyro_sf": _rd(IIO_DIR + "/in_anglvel_sampling_frequency"),
                "buf_enable": _rd(IIO_DIR + "/buffer/enable"),
                "errors": errs,
            }
            verify["match_orig"] = (
                verify["accel_sf"] == rec["orig_iio"]["accel_sf"]
                and verify["gyro_sf"] == rec["orig_iio"]["gyro_sf"]
                and verify["buf_enable"] == "0" and not errs)
            with open(os.path.join(rec["dir"], "restore_verify.json"), "w") as fp:
                json.dump(verify, fp, indent=1)
        except Exception:
            pass

    # ---------------- live status ----------------
    def _rec_live(self, rec):
        if rec["state"] == "recording":
            elapsed = min(rec["duration"], time.monotonic() - rec["t0_mono"])
        else:
            elapsed = rec["duration"]
        phase = min(2, int(elapsed / rec["duration"] * 3))
        ps = rec["phase_stats"][phase]
        live = list(rec["imu_live"])
        recent = live[-400:] if live else []
        gyro_rms = 0.0
        if recent:
            mags = [s[4] ** 2 + s[5] ** 2 + s[6] ** 2 for s in recent]
            gyro_rms = round((sum(mags) / len(mags)) ** 0.5, 4)
        rot_frac = 0.0
        if rec["state"] == "recording" and phase == 2 and recent:
            rot_frac = round(sum(1 for s in recent
                                 if (s[4] ** 2 + s[5] ** 2 + s[6] ** 2) ** 0.5
                                 > cc.GYRO_ACTIVE_RAD_S) / len(recent), 3)
        return {
            "session": rec["session"], "state": rec["state"],
            "elapsed": round(elapsed, 1), "duration": rec["duration"],
            "phase": phase, "phase_remain": round(
                rec["duration"] * (phase + 1) / 3 - elapsed, 1),
            "progress": round(elapsed / rec["duration"], 3),
            "detect_rate": round(rec["found"] / rec["processed"], 3)
            if rec["processed"] else 0.0,
            "phase_rate": round(ps["found"] / ps["n"], 3) if ps["n"] else 0.0,
            "processed": rec["processed"], "found": rec["found"],
            "saved": rec["saved"], "coverage_grid": list(rec["cov_grid"]),
            "gyro_rms": gyro_rms, "rot_frac": rot_frac,
            "imu_live_n": len(live), "err": rec["err"],
            "quality": rec["quality"],
        }

    def status(self):
        with self.lock:
            rec = self.rec or self.last_rec
            return {
                "ok": True, "app": "openvins-calib", "err": self.err,
                "preview_ready": self.preview_jpg is not None,
                "recording": self._rec_live(rec) if rec else None,
                "sessions": self.sessions(),
                "jobs": {f"{s}:{k}": {"status": j["status"],
                                      "error": j.get("error", "")}
                         for (s, k), j in self.jobs.items()},
                "config": {"record_fps": self.record_fps,
                           "default_duration": self.default_duration},
                "data_root": self.data_root,
            }

    # ---------------- sessions ----------------
    def sessions(self):
        out = []
        try:
            names = sorted(os.listdir(self.data_root), reverse=True)
        except OSError:
            return out
        for name in names:
            sdir = os.path.join(self.data_root, name)
            if not os.path.isdir(sdir) or name.startswith("."):
                continue
            info = {"name": name, "mtime": int(os.path.getmtime(sdir))}
            try:
                with open(os.path.join(sdir, "meta.json")) as fp:
                    meta = json.load(fp)
                info.update(duration=meta.get("duration_s"),
                            frames=meta.get("frames_saved"),
                            imu_samples=meta.get("imu_samples"),
                            square_m=meta.get("square_m"))
            except Exception:
                pass
            try:
                with open(os.path.join(sdir, "quality.json")) as fp:
                    info["pass"] = json.load(fp).get("pass")
            except Exception:
                pass
            info["calibrated"] = os.path.exists(os.path.join(sdir, "calib.json"))
            info["has_zip"] = os.path.exists(os.path.join(sdir, "euroc.zip"))
            out.append(info)
        return out

    def session_dir(self, name):
        if not name or "/" in name or ".." in name:
            raise ValueError("bad session name")
        sdir = os.path.join(self.data_root, name)
        if not os.path.isdir(sdir):
            raise FileNotFoundError(name)
        return sdir

    def delete_session(self, name):
        sdir = self.session_dir(name)
        with self.lock:
            if self.rec and self.rec["session"] == name:
                raise ValueError("session is being recorded")
            for (s, k), j in self.jobs.items():
                if s == name and j["status"] == "running":
                    raise ValueError("session has a running job")
        shutil.rmtree(sdir)
        with self.lock:
            if self.last_rec and self.last_rec["session"] == name:
                self.last_rec = None
        return {"ok": True, "deleted": name}

    def load_json(self, name, fname):
        sdir = self.session_dir(name)
        with open(os.path.join(sdir, fname)) as fp:
            return json.load(fp)

    # ---------------- background jobs (calib / zip) ----------------
    def start_job(self, name, kind):
        sdir = self.session_dir(name)
        key = (name, kind)
        with self.lock:
            j = self.jobs.get(key)
            if j and j["status"] == "running":
                return {"status": "running"}
            if kind == "zip" and os.path.exists(os.path.join(sdir, "euroc.zip")):
                return {"status": "done", "cached": True}
            j = {"status": "running", "error": "", "started": time.time()}
            self.jobs[key] = j
        threading.Thread(target=self._run_job, args=(name, kind, sdir, j),
                         name=f"job-{kind}", daemon=True).start()
        return {"status": "running"}

    def _run_job(self, name, kind, sdir, j):
        try:
            if kind == "calib":
                meta = {}
                try:
                    with open(os.path.join(sdir, "meta.json")) as fp:
                        meta = json.load(fp)
                except Exception:
                    pass
                square_m = meta.get("square_m") or 0.025
                res = cc.calibrate_session(sdir, square_m)
                j["result"] = {"rms_px": res["rms_px"],
                               "views_used": res["views_used"]}
            elif kind == "zip":
                out = os.path.join(sdir, "euroc.zip")
                tmp = out + ".part"
                with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
                    for root, dirs, files in os.walk(sdir):
                        dirs[:] = [d for d in dirs if d != "__pycache__"]
                        for fn in sorted(files):
                            if fn in ("euroc.zip", "euroc.zip.part"):
                                continue
                            p = os.path.join(root, fn)
                            z.write(p, os.path.relpath(p, sdir))
                os.replace(tmp, out)
                j["result"] = {"bytes": os.path.getsize(out)}
            else:
                raise ValueError("unknown job kind")
            j["status"] = "done"
        except Exception as e:
            j["status"] = "error"
            j["error"] = str(e)[:300]
            print(f"[openvins-calib] job {name}:{kind} error: {e}", flush=True)

    def zip_path(self, name):
        sdir = self.session_dir(name)
        p = os.path.join(sdir, "euroc.zip")
        if not os.path.exists(p):
            raise FileNotFoundError("euroc.zip not built yet")
        return p

    # ---------------- shutdown ----------------
    def close(self):
        self.hub_stop.set()
        rec = self.rec
        if rec and rec["state"] == "recording":
            try:
                self.stop_record()
            except Exception:
                pass
            t0 = time.monotonic()
            while rec["state"] == "finalizing" and time.monotonic() - t0 < 20:
                time.sleep(0.2)
        if self.hub_thread:
            self.hub_thread.join(timeout=10)