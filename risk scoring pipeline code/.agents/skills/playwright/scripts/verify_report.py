"""Headless Playwright verifier for the generated Risk Scoring HTML dashboard."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
import threading
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP handler that suppresses request logs during local verification."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def _start_static_server(root_dir: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(root_dir))
    server = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def verify_dashboard(artifacts_dir: Path, screenshot_path: Path | None = None) -> dict[str, Any]:
    """Load the HTML dashboard in headless Chromium and validate rendering and interactions."""
    report_path = artifacts_dir / "report" / "risk_pipeline_report.html"
    if not report_path.exists():
        raise FileNotFoundError(f"Dashboard report not found at {report_path}")

    server, port = _start_static_server(artifacts_dir.resolve())
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []

    try:
        url = f"http://127.0.0.1:{port}/report/risk_pipeline_report.html"
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 960})
            page = context.new_page()

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            page.on(
                "requestfailed",
                lambda req: failed_requests.append(f"{req.url}: {req.failure}"),
            )

            page.goto(url, wait_until="networkidle")

            title = page.title()
            kpi_count = page.locator(".kpi-card").count()
            leaderboard_rows = page.locator("#leaderboard-body tr").count()

            # Check all diagnostic plot images loaded with naturalWidth > 0
            broken_images = page.evaluate(
                """() => Array.from(document.querySelectorAll('img'))
                    .filter(img => !img.complete || img.naturalWidth === 0)
                    .map(img => img.getAttribute('src'))"""
            )
            image_count = page.locator("img").count()

            # Test interactive threshold slider
            slider = page.locator("#threshold-slider")
            before_threshold = page.locator("#live-threshold").inner_text()
            target_val = "0.25" if float(before_threshold) > 0.50 else "0.75"
            slider.fill(target_val)
            slider.dispatch_event("input")
            after_threshold = page.locator("#live-threshold").inner_text()

            # Test tier filter and anomaly toggle
            total_sample_rows = page.locator("#predictions-body tr").count()
            page.locator("#tier-filter").select_option("High")
            high_filtered_rows = page.locator("#predictions-body tr").count()
            page.locator("#tier-filter").select_option("All")
            page.locator("#anomaly-only").check()
            anomaly_filtered_rows = page.locator("#predictions-body tr").count()
            page.locator("#anomaly-only").uncheck()

            if screenshot_path is not None:
                screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(screenshot_path), full_page=True)

            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and len(failed_requests) == 0
        and len(broken_images) == 0
        and kpi_count >= 6
        and leaderboard_rows >= 4
        and image_count >= 4
        and before_threshold != after_threshold
    )

    return {
        "status": "passed" if passed else "failed",
        "title": title,
        "kpi_cards": kpi_count,
        "leaderboard_rows": leaderboard_rows,
        "images_loaded": image_count - len(broken_images),
        "broken_images": broken_images,
        "threshold_interaction": {"before": before_threshold, "after": after_threshold},
        "sample_rows": {
            "total": total_sample_rows,
            "tier_high": high_filtered_rows,
            "anomaly_only": anomaly_filtered_rows,
        },
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "screenshot_path": str(screenshot_path) if screenshot_path else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify risk dashboard with Playwright.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--screenshot-path",
        type=Path,
        default=Path("artifacts/report/playwright_verification.png"),
    )
    args = parser.parse_args()
    result = verify_dashboard(args.artifacts_dir, args.screenshot_path)
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
