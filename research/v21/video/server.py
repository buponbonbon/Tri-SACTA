"""In-memory video analysis on a loopback-only service."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter

import av

from engine import Clip, TASKS, duration, predict


HERE = Path(__file__).parent


def run_windows(model, config, task, blob, full=False):
    start = perf_counter()
    length = duration(blob)
    windows = []
    left = 0
    while length - left >= 0.5:
        right = min(length, left + 10)
        windows.append(predict(model, config, task, blob, left, right, full=full))
        left = right
    return dict(
        seconds=length,
        windows=windows,
        classes=TASKS[task],
        ms=round((perf_counter() - start) * 1000, 2),
    )


def serve(root, port):
    model = Clip(root)
    config = json.loads((HERE / "audio.json").read_text())
    page = (HERE / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/":
                return self.send_error(404)
            self.reply(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            task = self.path.removeprefix("/analyze/")
            if not self.path.startswith("/analyze/") or task not in TASKS:
                return self.send_error(404)
            if self.headers.get("X-Video-Lab") != "local":
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 64 * 1024 * 1024:
                    raise ValueError("Choose a file under 64 MiB.")
                result = run_windows(
                    model,
                    config,
                    task,
                    self.rfile.read(size),
                    full=self.headers.get("X-Reference") == "yes",
                )
            except (av.FFmpegError, StopIteration, OverflowError):
                return self.reply(400, b'{"error":"Cannot decode this video."}')
            except ValueError as exc:
                return self.reply(400, json.dumps({"error": str(exc)}).encode())
            self.reply(200, json.dumps(result).encode())

    service = HTTPServer(("127.0.0.1", port), Handler)
    print(f"Video lab at http://127.0.0.1:{port}", flush=True)
    service.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8121)
    args = parser.parse_args()
    serve(args.root, args.port)
