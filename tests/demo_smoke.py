"""Headless acceptance test for the Flunex demo (addendum v3.2 section 7).

Runs scenes 1-5 automatically, captures 1080p screenshots to docs/figures/demo/,
and fails on any console error. The Canvas2D map renders without a GPU, so no
WebGL flags are needed.

Prereqs: backend on :8000 and `npm run preview` (web/) on :4174.
    ./.venv/bin/python tests/demo_smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://localhost:4174"
SHOTS = Path("docs/figures/demo")


def main() -> int:
    SHOTS.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))

        page.goto(URL, wait_until="networkidle")
        page.wait_for_selector(".leaflet-container", timeout=15000)
        page.wait_for_selector(".panel", timeout=15000)
        page.wait_for_timeout(2500)          # let tiles + pipes paint
        page.screenshot(path=str(SHOTS / "scene1_normal.png"))

        # scene 2: plant a hidden leak on a clicked pipe. Click around the
        # map centre until a pipe is actually selected (panel stops showing
        # the placeholder).
        page.keyboard.press("2")
        page.wait_for_timeout(250)
        box = page.query_selector(".leaflet-container").bounding_box()
        cx, cy = box["x"] + box["width"] * 0.45, box["y"] + box["height"] / 2
        selected = False
        for dx in range(-70, 71, 15):
            for dy in range(-70, 71, 15):
                page.mouse.click(cx + dx, cy + dy)
                if page.get_by_text("— click a pipe —").count() == 0:
                    selected = True
                    break
            if selected:
                break
        assert selected, "no pipe got selected by clicking the map"
        page.get_by_text("Cause hidden leak").click()
        page.wait_for_timeout(1200)          # sim + auto-advance to scene 3

        # scene 3: run the localizer, let the reasoning steps auto-play
        btn = page.get_by_text("Run the localizer")
        if btn.count():
            btn.click()
            page.wait_for_timeout(600)
            page.wait_for_selector("text=Confidence", timeout=15000)
            page.wait_for_timeout(3500)       # play through the layers
        page.screenshot(path=str(SHOTS / "scene3_think.png"))

        # scene 4: reveal
        page.keyboard.press("4")
        page.wait_for_timeout(700)
        page.screenshot(path=str(SHOTS / "scene4_reveal.png"))

        # scene 5: stress test
        page.keyboard.press("5")
        page.wait_for_timeout(250)
        page.get_by_text("Run 100 random leaks").click()
        page.wait_for_selector("text=median error", timeout=30000)
        page.wait_for_timeout(800)
        page.screenshot(path=str(SHOTS / "scene5_stress.png"))

        browser.close()

    shots = sorted(p.name for p in SHOTS.glob("scene*.png"))
    print("screenshots:", shots)
    if errors:
        print("CONSOLE ERRORS:")
        for e in errors[:20]:
            print("  -", e)
        return 1
    if len(shots) < 4:
        print("FAIL: expected scene screenshots missing")
        return 1
    print("demo acceptance OK — scenes 1-5 run, no console errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
