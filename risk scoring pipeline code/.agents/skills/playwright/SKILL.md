---
name: playwright
description: >-
  Use this skill to verify web UIs, interactive HTML dashboards, and rendered charts
  using Python Playwright and headless Chromium, checking for console/page errors,
  broken assets, and interactive control behavior.
---

# Playwright Verification Skill

Use this skill after running the risk scoring pipeline to verify that the generated
HTML evaluation dashboard (`artifacts/report/risk_pipeline_report.html`) renders
cleanly in a real Chromium browser with zero runtime errors.

## Prerequisites

1. Python environment with `playwright` installed.
2. Chromium browser installed via:
   ```powershell
   .\.venv\Scripts\python.exe -m playwright install chromium
   ```

## Steps

1. Run the standalone verification helper against the generated report directory:
   ```powershell
   .\.venv\Scripts\python.exe .agents\skills\playwright\scripts\verify_report.py `
     --artifacts-dir artifacts `
     --screenshot-path artifacts/report/playwright_verification.png
   ```
2. Run the automated Playwright E2E test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_playwright_e2e.py -v
   ```
3. Confirm the verification summary prints `"status": "passed"`, `"console_errors": []`,
   `"page_errors": []`, and `"broken_images": []`.
