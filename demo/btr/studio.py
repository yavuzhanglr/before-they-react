"""Loopback-only interface. Untrusted filenames never become paths."""

import json
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .cli import predict_file
from .data import read
from .media import Encoder
from .model import restore
from .source import preview


def serve(args):
    models = {"default": restore(args.model)}
    if Path(args.model).resolve() == Path("results/reply/predictor.pt").resolve():
        models["visual"] = restore("results/reply/video.pt")
        models["types"] = restore("results/types/predictor.pt")
    address = f"127.0.0.1:{args.port}"
    url = "http://" + address
    lock = threading.Lock()
    encoder = None
    examples = {r["id"]: r for r in read("data/encounters.csv")}

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, content, content_type="application/json"):
            blob = (
                content if isinstance(content, bytes) else json.dumps(content).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def do_GET(self):
            if self.headers.get("Host") != address:
                return self.send_error(403)
            if self.path in ("/", "/report"):
                file = "studio/index.html" if self.path == "/" else "Dashboard.html"
                return self.respond(
                    200, Path(file).read_bytes(), "text/html; charset=utf-8"
                )
            if self.path == "/info":
                return self.respond(
                    200,
                    {
                        name: {"task": m["task"], "mode": n.mode, "length": m["length"]}
                        for name, (n, _, m) in models.items()
                    },
                )
            self.send_error(404)

        def do_POST(self):
            nonlocal encoder
            if (
                self.path not in ("/predict", "/preview")
                or self.headers.get("Host") != address
                or self.headers.get("Origin") != url
                or self.headers.get("X-BTR") != "1"
            ):
                return self.send_error(403)
            try:
                if self.path == "/preview":
                    row = examples.get(self.headers.get("X-Example"))
                    if not row:
                        raise ValueError("Unknown example ID")
                    with lock:
                        clip = preview(row)
                    return self.respond(200, clip, "video/mp4")
                selected = models[self.headers.get("X-Model", "default")]
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 800 * 1024**2:
                    raise ValueError("Use a local clip below 800 MB.")
                self.connection.settimeout(120)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "clip.mp4"
                    with open(path, "wb") as f:
                        while size:
                            b = self.rfile.read(min(1024**2, size))
                            if not b:
                                raise ValueError("Incomplete upload.")
                            size -= len(b)
                            f.write(b)
                    with lock:
                        if encoder is None:
                            encoder = Encoder(args.backbone)
                        ret = predict_file(
                            path, float(self.headers["X-Event"]), *selected, encoder
                        )
                self.respond(200, ret)
            except (
                ValueError,
                RuntimeError,
                OSError,
                KeyError,
                IndexError,
                TypeError,
                ImportError,
            ) as e:
                self.respond(400, {"error": str(e)[:500]})

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print("Open", url, "in your browser. Ctrl+C to stop.", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        server.serve_forever()
