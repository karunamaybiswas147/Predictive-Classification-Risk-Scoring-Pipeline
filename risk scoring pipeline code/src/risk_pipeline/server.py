"""Lightweight HTTP server for the Risk Scoring Pipeline dashboard and live scoring API."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

from risk_pipeline.inference.scorer import RiskModelBundle, load_bundle, score_dataframe


def _default_project_root() -> Path:
    # server.py lives at <project_root>/src/risk_pipeline/server.py
    return Path(__file__).resolve().parents[2]


class RiskScoringHandler(BaseHTTPRequestHandler):
    """Serve the HTML5 evaluation dashboard and a JSON /api/score inference endpoint."""

    def __init__(
        self,
        *args: Any,
        project_root: Path,
        bundle: RiskModelBundle,
        **kwargs: Any,
    ) -> None:
        self.project_root = project_root
        self.bundle = bundle
        super().__init__(*args, **kwargs)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {file_path.name}"})
            return

        content_type, _ = mimetypes.guess_type(str(file_path))
        if not content_type:
            content_type = "application/octet-stream"
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]
        artifacts_dir = (self.project_root / "artifacts").resolve()

        if route in ("/", "/index.html"):
            self._send_file(artifacts_dir / "report" / "risk_pipeline_report.html")
            return

        if route == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "champion": self.bundle.champion_name,
                    "optimal_threshold": self.bundle.optimal_threshold,
                    "features": self.bundle.feature_columns,
                },
            )
            return

        if route == "/api/summary":
            self._send_file(artifacts_dir / "evaluation_summary.json")
            return

        if route.startswith("/artifacts/"):
            rel = route[len("/artifacts/") :]
            target = (artifacts_dir / rel).resolve()
            if not str(target).startswith(str(artifacts_dir)):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied"})
                return
            self._send_file(target)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})

    def do_POST(self) -> None:
        route = self.path.split("?", 1)[0]
        if route not in ("/api/score", "/score"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        if isinstance(payload, dict) and "records" in payload:
            records = payload["records"]
        elif isinstance(payload, dict):
            records = [payload]
        elif isinstance(payload, list):
            records = payload
        else:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Payload must be a JSON object, a list of objects, or {'records': [...]}."},
            )
            return

        try:
            df = pd.DataFrame(records)
            scored = score_dataframe(self.bundle, df)
            self._send_json(
                HTTPStatus.OK,
                {
                    "champion": self.bundle.champion_name,
                    "threshold": self.bundle.optimal_threshold,
                    "count": int(len(scored)),
                    "results": scored.to_dict(orient="records"),
                },
            )
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def run_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    project_root: Path | None = None,
) -> None:
    root = (project_root or _default_project_root()).resolve()
    bundle_path = root / "artifacts" / "models" / "champion_bundle.joblib"
    bundle = load_bundle(bundle_path)
    handler = partial(RiskScoringHandler, project_root=root, bundle=bundle)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Serving Risk Scoring Pipeline on http://{host}:{port} (root={root})")
    server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Risk Scoring Pipeline dashboard and API")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--project-root", default=None)
    args = parser.parse_args()
    run_server(
        host=args.host,
        port=args.port,
        project_root=Path(args.project_root) if args.project_root else None,
    )


if __name__ == "__main__":
    main()
