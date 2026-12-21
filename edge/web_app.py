"""Local web console for the edge demo. Run with python -m edge.web_app."""

import json
import re
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

from edge.local_dashboard import EVENTS, recent_events

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
RUNTIME = ROOT / "instance" / "web"
UPLOADS = RUNTIME / "targets"
PREVIEW = RUNTIME / "preview.jpg"
DEFAULT_TARGET = ROOT / "targets" / "target.jpg"
MAX_UPLOAD = 8 * 1024 * 1024
LOCK = threading.Lock()
PROCESS = None
RUN_CONFIG = None
LAST_ERROR = ""
LOG = RUNTIME / "worker.log"


def target_list():
    targets = []
    if DEFAULT_TARGET.is_file():
        targets.append({"id": "default", "name": "Default reference"})
    for path in UPLOADS.glob("*.json"):
        if not re.fullmatch(r"[0-9a-f]{32}", path.stem):
            continue
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            if (UPLOADS / (path.stem + ".jpg")).is_file():
                targets.append({"id": path.stem, "name": item["name"]})
        except (OSError, ValueError, KeyError):
            continue
    return targets


def target_path(target_id):
    if target_id == "default":
        return DEFAULT_TARGET if DEFAULT_TARGET.is_file() else None
    if isinstance(target_id, str) and re.fullmatch(r"[0-9a-f]{32}", target_id):
        path = UPLOADS / (target_id + ".jpg")
        return path if path.is_file() else None
    return None


def worker_state():
    global PROCESS, LAST_ERROR
    with LOCK:
        if PROCESS is not None and PROCESS.poll() is not None:
            code = PROCESS.returncode
            PROCESS = None
            if code:
                try:
                    LAST_ERROR = LOG.read_text(encoding="utf-8", errors="replace")[-1800:]
                except OSError:
                    LAST_ERROR = f"Worker exited with code {code}"
        running = PROCESS is not None
        return {
            "running": running,
            "preview": running and PREVIEW.is_file(),
            "config": RUN_CONFIG if running else None,
            "error": LAST_ERROR,
        }


def start_worker(config):
    global PROCESS, RUN_CONFIG, LAST_ERROR
    target = target_path(config.get("target"))
    if target is None:
        raise ValueError("Select an available reference photo.")
    camera = config.get("camera", 0)
    electronics = config.get("electronics", True)
    if type(camera) is not int or not 0 <= camera <= 9 or type(electronics) is not bool:
        raise ValueError("Invalid camera or electronics setting.")
    with LOCK:
        if PROCESS is not None and PROCESS.poll() is None:
            raise ValueError("The detector is already running.")
        RUNTIME.mkdir(parents=True, exist_ok=True)
        PREVIEW.unlink(missing_ok=True)
        args = [sys.executable, "-u", "-m", "edge.edge_computing",
                "--target", str(target), "--camera", str(camera),
                "--preview-file", str(PREVIEW)]
        if not electronics:
            args.append("--no-electronics")
        with LOG.open("wb") as output:
            PROCESS = subprocess.Popen(
                args, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        RUN_CONFIG = {"target": config["target"], "camera": camera, "electronics": electronics}
        LAST_ERROR = ""


def stop_worker():
    global PROCESS, RUN_CONFIG, LAST_ERROR
    with LOCK:
        if PROCESS is not None and PROCESS.poll() is None:
            PROCESS.terminate()
            try:
                PROCESS.wait(timeout=5)
            except subprocess.TimeoutExpired:
                PROCESS.kill()
                PROCESS.wait()
        PROCESS = None
        RUN_CONFIG = None
        LAST_ERROR = ""
        PREVIEW.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, value, status=200):
        self.send_data(json.dumps(value).encode("utf-8"), "application/json", status)

    def do_GET(self):
        path = urlsplit(self.path).path
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.css": ("app.css", "text/css; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8")}
        if path in static:
            name, mime = static[path]
            self.send_data((WEB / name).read_bytes(), mime)
        elif path == "/api/state":
            self.send_json(worker_state())
        elif path == "/api/targets":
            self.send_json(target_list())
        elif path == "/api/events":
            self.send_json(recent_events())
        elif path == "/api/preview":
            if worker_state()["preview"]:
                try:
                    self.send_data(PREVIEW.read_bytes(), "image/jpeg")
                    return
                except FileNotFoundError:
                    pass
            self.send_error(404)
        elif re.fullmatch(r"/api/target-image/(default|[0-9a-f]{32})", path):
            image = target_path(path.rsplit("/", 1)[1])
            if image:
                self.send_data(image.read_bytes(), "image/jpeg")
            else:
                self.send_error(404)
        elif re.fullmatch(r"/api/event-image/[0-9a-f]{32}", path):
            image = EVENTS / (path.rsplit("/", 1)[1] + ".jpg")
            if image.is_file():
                self.send_data(image.read_bytes(), "image/jpeg")
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        # Browser requests must originate from this local console.
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.send_json({"error": "Origin not allowed."}, 403)
            return
        parsed = urlsplit(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_UPLOAD:
                raise ValueError("Upload exceeds the 8 MB limit.")
            data = self.rfile.read(length)
            if parsed.path == "/api/targets":
                if worker_state()["running"]:
                    raise ValueError("Stop the detector before uploading a reference.")
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
                if image is None or image.shape[0] * image.shape[1] > 20_000_000:
                    raise ValueError("Upload a valid image up to 20 megapixels.")
                name = parse_qs(parsed.query).get("name", ["Reference photo"])[0][:100]
                target_id = uuid.uuid4().hex
                UPLOADS.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(UPLOADS / (target_id + ".jpg")), image):
                    raise ValueError("Could not save the image.")
                (UPLOADS / (target_id + ".json")).write_text(
                    json.dumps({"name": name}), encoding="utf-8")
                self.send_json({"id": target_id, "name": name}, 201)
            elif parsed.path == "/api/start":
                config = json.loads(data or b"{}")
                if not isinstance(config, dict):
                    raise ValueError("Invalid settings.")
                start_worker(config)
                self.send_json({"ok": True})
            elif parsed.path == "/api/stop":
                stop_worker()
                self.send_json({"ok": True})
            else:
                self.send_error(404)
        except (ValueError, OSError, cv2.error) as error:
            self.send_json({"error": str(error)}, 400)

    def log_message(self, format, *args):
        pass


def main():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 8766), Handler)
    print("Edge AI Console: http://127.0.0.1:8766")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_worker()
        server.server_close()


if __name__ == "__main__":
    main()
