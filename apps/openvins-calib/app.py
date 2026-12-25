#!/usr/bin/env python3
"""openvins-calib -- OpenVINS calibration bench for reCamera Pro (RV1126B).

Step-wizard LAN console: target prep -> 90s three-phase guided recording
(live corner overlay + coverage heatmap + rotation excitation) -> quality
report -> on-board pinhole+radtan intrinsics -> EuRoC zip export for
host-side kalibr (cam-imu extrinsics + td, run by MOSS).

Frameless kit app (needs_frames=False): the engine owns a broker
FrameSource hub (rec_sync.py-verified pipeline) plus IIO IMU capture;
this run() loop only services config reloads and publishes metrics.

Run on device (via App Center; manual debug):
    python3 -m kit.run /userdata/local/apps/openvins-calib --sink ws --port 8124
"""
from __future__ import annotations

import os as _os
import sys as _sys


def _prefer_bundled_cv2():
    """appmgr's PYTHONPATH puts the platform site-packages (stripped cv2 4.6,
    no calib3d) ahead of the per-release venv. Prefer the bundled full
    opencv-python-headless when present. kit/recamera_ext import cv2 lazily,
    so this bootstrap (before any cv2 import) wins process-wide."""
    try:
        venv_site = _os.path.join(
            _os.path.dirname(_os.path.dirname(_sys.executable)),
            "lib", "python3.11", "site-packages")
        if _os.path.isdir(_os.path.join(venv_site, "cv2")):
            if venv_site in _sys.path:
                _sys.path.remove(venv_site)
            _sys.path.insert(0, venv_site)
    except Exception:
        pass


_prefer_bundled_cv2()

import os
import time
import traceback

from kit import config as kit_cfg
from kit.app import App, run_app

from engine import Engine
from ui_server import UiServer

DATA_ROOT = "/userdata/openvins-calib"


class OpenvinsCalibApp(App):
    id = "openvins-calib"
    name = "OpenVINS Calibration Bench"
    owns_loop = True
    needs_frames = False

    # config-bound (manifest config_schema)
    record_fps = 10.0
    default_duration = 90.0
    ui_port = 8242                # apply: restart

    def setup(self, config):
        super().setup(config)
        root = DATA_ROOT
        try:
            os.makedirs(root, exist_ok=True)
            probe = os.path.join(root, ".w")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
        except OSError:
            root = os.path.join(kit_cfg.appdata_root(), self.id)
            os.makedirs(root, exist_ok=True)
        self._engine = Engine(root, record_fps=self.record_fps,
                              default_duration=self.default_duration)
        self._ui = UiServer(self._engine, port=self.ui_port)
        self._ui.start()
        self._t0 = time.time()
        print(f"[{self.id}] ready: data_root={root} ui_port={self.ui_port}",
              flush=True)

    def on_params_changed(self, changed):
        if "record_fps" in changed:
            self._engine.record_fps = float(self.record_fps)
        if "default_duration" in changed:
            self._engine.default_duration = float(self.default_duration)

    def run(self):
        next_emit = 0.0
        while not self._stop_flag:
            self.tick()
            now = time.monotonic()
            if now >= next_emit:
                next_emit = now + 1.0
                try:
                    st = self._engine.status()
                    rec = st.get("recording") or {}
                    self.emit([], results=[], extra={
                        "recording": bool(rec) and rec.get("state") == "recording",
                        "phase": rec.get("phase"),
                        "detect_rate": rec.get("detect_rate"),
                        "sessions": len(st.get("sessions") or []),
                        "ui_port": self.ui_port,
                        "last_err": st.get("err") or "",
                        "uptime_sec": round(time.time() - self._t0, 1),
                    })
                except Exception as e:
                    print(f"[{self.id}] emit error: {e}", flush=True)
            time.sleep(0.2)

    def finish(self):
        try:
            self._engine.close()
        except Exception:
            traceback.print_exc()
        try:
            self._ui.stop()
        except Exception:
            pass
        super().finish()


if __name__ == "__main__":
    run_app(OpenvinsCalibApp())