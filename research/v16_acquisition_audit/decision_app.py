"""Serve the V16 audit console and the same replay engine used by the benchmark."""

import argparse
import json
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from uuid import uuid4

from decision import Replay, STRATEGIES
from decision_cases import demo_cases, dsa_cases, exact_demo_cases, har_cases, mhealth_cases


ASSETS = Path(__file__).with_name("web")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


def handler(cases, report, solver="fast"):
    replays = OrderedDict()
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, data, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, value, status=200):
            self.send_bytes(json.dumps(value, allow_nan=False).encode(), "application/json", status)

        def do_GET(self):
            if self.path in STATIC:
                file, kind = STATIC[self.path]
                self.send_bytes((ASSETS / file).read_bytes(), kind)
                return
            if self.path == "/api/cases":
                self.send_json({
                    "cases": [{"id": c.name, "title": c.title, "rows": len(c.y), "budget": c.budget,
                               "margin": c.margin, "source": c.source,
                               "minimax": len(c.y) <= 24 and len(c.utilities) == 1} for c in cases.values()],
                    "strategies": STRATEGIES,
                })
                return
            if self.path == "/api/benchmark":
                self.send_json(report)
                return
            self.send_json({"error": "Không tìm thấy đường dẫn."}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if self.path not in ("/api/start", "/api/advance", "/api/predict"):
                self.send_json({"error": "Không tìm thấy đường dẫn."}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError("Kích thước yêu cầu không hợp lệ.")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("Dữ liệu yêu cầu không hợp lệ.")
                with lock:
                    if self.path == "/api/predict":
                        self.send_json(self.predict(request))
                        return
                    if self.path == "/api/start":
                        session, result = self.start(request)
                    else:
                        session, result = self.advance(request)
                self.send_json({"session": session, **result})
            except (ValueError, KeyError, TypeError):
                self.send_json({"error": "Yêu cầu không hợp lệ hoặc phiên đã hết hạn."}, HTTPStatus.BAD_REQUEST)
            except RuntimeError:
                self.send_json({"error": "Bộ giải chưa hoàn tất. Hãy khởi tạo lại ca."},
                               HTTPStatus.INTERNAL_SERVER_ERROR)

        def start(self, request):
            case = cases[request["case"]]
            budget = request.get("budget", case.budget)
            if type(budget) is not int or not 0 <= budget <= min(300, len(case.y)):
                raise ValueError("Ngân sách không hợp lệ")
            replay = Replay(case, request["strategy"], budget=budget, solver=solver)
            session = uuid4().hex
            replays[session] = replay
            if len(replays) > 32:
                replays.popitem(last=False)
            return session, self.response(replay)

        def advance(self, request):
            session = request["session"]
            replay = replays[session]
            replays.move_to_end(session)
            steps = request.get("steps", 1)
            expected = request["used"]
            if type(steps) is not int or not 1 <= steps <= 12 or type(expected) is not int:
                raise ValueError("Số lượt không hợp lệ")
            # Retries with the same observed position only return the newer state.
            if expected == replay.history[-1]["used"]:
                for _ in range(steps):
                    if not replay.advance():
                        break
            return session, self.response(replay)

        @staticmethod
        def predict(request):
            row = request["row"]
            if type(row) is not int:
                raise ValueError("Mã dòng không hợp lệ")
            return replays[request["session"]].predict(row)

        @staticmethod
        def response(replay):
            snapshot = replay.snapshot()
            if snapshot["state"] != "pair":
                snapshot["verification"] = replay.validate()
                snapshot["schedules"] = replay.recommended_schedules()
            return snapshot

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3100)
    parser.add_argument("--har", type=Path)
    parser.add_argument("--mhealth", type=Path)
    parser.add_argument("--dsa", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--solver", choices=("fast", "legacy"), default="fast")
    args = parser.parse_args()
    cases = list(demo_cases())
    cases.extend(exact_demo_cases())
    if args.har:
        cases.extend(har_cases(args.har))
    if args.mhealth:
        cases.extend(mhealth_cases(args.mhealth)[0])
    if args.dsa:
        cases.extend(dsa_cases(args.dsa)[0])
    report = json.loads(args.report.read_text()) if args.report else None
    print(f"Audit console loaded {len(cases)} cases on {args.host}:{args.port}", flush=True)
    with ThreadingHTTPServer((args.host, args.port), handler({c.name: c for c in cases}, report, args.solver)) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
