"""ui_server.py -- LAN calibration-bench console (stdlib http.server).

Endpoints:
  /                     wizard page (ui_page.html)
  /preview.jpg          latest 1280x720 JPEG with corner overlay (5fps)
  /assets/<file>        checkerboard PDF/PNG downloads
  /api/state            wizard state + live recording metrics + sessions
  /api/record/start     POST {duration, square_mm, fps}
  /api/record/stop      POST
  /api/quality?session= quality report JSON
  /api/calib?session=   GET calib.json | POST start calibration job
  /api/job?session=&kind=  job status (calib|zip)
  /api/export?session=  POST start zip job
  /api/session/file?session=&name=  sensor.yaml / calib.json / quality.json / meta.json
  /api/session/zip?session=         euroc.zip download
  /api/session/delete   POST {session}
  /api/health           liveness
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_DIR, "ui_page.html"), encoding="utf-8") as _f:
    PAGE = _f.read()

_SAFE_FILES = {"sensor.yaml": "text/yaml; charset=utf-8",
               "calib.json": "application/json",
               "quality.json": "application/json",
               "meta.json": "application/json"}
_ASSET_TYPES = {".pdf": "application/pdf", ".png": "image/png"}


class UiServer:
    def __init__(self, engine, port: int):
        self.engine = engine
        self.port = int(port)
        eng = engine

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code, obj):
                self._send(code, "application/json",
                           json.dumps(obj, ensure_ascii=False).encode())

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 65536:
                    return {}
                return json.loads(self.rfile.read(n))

            def _q(self):
                return {k: v[0] for k, v in
                        parse_qs(urlparse(self.path).query).items()}

            def _file_stream(self, path, ctype, download_name=None):
                size = os.path.getsize(path)
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                if download_name:
                    self.send_header("Content-Disposition",
                                     f'attachment; filename="{download_name}"')
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(path, "rb") as fp:
                    while True:
                        chunk = fp.read(262144)
                        if not chunk:
                            break
                        self.wfile.write(chunk)

            def do_GET(self):
                try:
                    u = urlparse(self.path)
                    path, q = u.path, self._q()
                    if path == "/":
                        self._send(200, "text/html; charset=utf-8",
                                   PAGE.encode())
                    elif path == "/preview.jpg":
                        eng.touch()
                        j = eng.preview_jpg
                        if j:
                            self._send(200, "image/jpeg", j)
                        else:
                            self._send(503, "text/plain", b"no frame yet")
                    elif path.startswith("/assets/"):
                        fn = os.path.basename(path)
                        ext = os.path.splitext(fn)[1]
                        fp = os.path.join(_DIR, "assets", fn)
                        if ext in _ASSET_TYPES and os.path.isfile(fp):
                            self._file_stream(fp, _ASSET_TYPES[ext], fn)
                        else:
                            self._send(404, "text/plain", b"not found")
                    elif path == "/api/state":
                        eng.touch()
                        self._json(200, eng.status())
                    elif path == "/api/health":
                        self._json(200, {"ok": True, "err": eng.err})
                    elif path == "/api/quality":
                        self._json(200, eng.load_json(q["session"],
                                                      "quality.json"))
                    elif path == "/api/calib":
                        self._json(200, eng.load_json(q["session"],
                                                      "calib.json"))
                    elif path == "/api/job":
                        key = (q.get("session", ""), q.get("kind", ""))
                        j = eng.jobs.get(key)
                        self._json(200, j or {"status": "idle"})
                    elif path == "/api/session/file":
                        fn = q.get("name", "")
                        if fn not in _SAFE_FILES:
                            raise ValueError("file not allowed")
                        sdir = eng.session_dir(q.get("session", ""))
                        fp = os.path.join(sdir, fn)
                        if not os.path.isfile(fp):
                            self._send(404, "text/plain", b"not built yet")
                            return
                        self._file_stream(fp, _SAFE_FILES[fn],
                                          f"{q['session']}-{fn}")
                    elif path == "/api/session/zip":
                        p = eng.zip_path(q.get("session", ""))
                        self._file_stream(p, "application/zip",
                                          f"{q['session']}-euroc.zip")
                    else:
                        self._send(404, "text/plain", b"not found")
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                except (ValueError, KeyError, FileNotFoundError) as e:
                    try:
                        self._json(400, {"error": str(e)})
                    except Exception:
                        pass
                except Exception as e:
                    try:
                        self._json(500, {"error": str(e)[:200]})
                    except Exception:
                        pass

            def do_POST(self):
                try:
                    path = urlparse(self.path).path
                    q = self._q()
                    body = self._body()
                    if path == "/api/record/start":
                        self._json(200, eng.start_record(
                            duration=body.get("duration"),
                            square_mm=body.get("square_mm", 25),
                            fps=body.get("fps")))
                    elif path == "/api/record/stop":
                        self._json(200, eng.stop_record())
                    elif path == "/api/calib":
                        self._json(200, eng.start_job(q["session"], "calib"))
                    elif path == "/api/export":
                        self._json(200, eng.start_job(q["session"], "zip"))
                    elif path == "/api/session/delete":
                        self._json(200, eng.delete_session(
                            body.get("session", "")))
                    else:
                        self._send(404, "text/plain", b"not found")
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                except (ValueError, KeyError, FileNotFoundError) as e:
                    try:
                        self._json(400, {"error": str(e)})
                    except Exception:
                        pass
                except Exception as e:
                    try:
                        self._json(500, {"error": str(e)[:200]})
                    except Exception:
                        pass

        self._srv = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._srv.daemon_threads = True
        self._thread = threading.Thread(target=self._srv.serve_forever,
                                        daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        try:
            self._srv.shutdown()
            self._srv.server_close()
        except Exception:
            pass