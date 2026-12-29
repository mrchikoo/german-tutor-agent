"""Take the README screenshots from a running server (dev helper; needs `pip install playwright` + Google Chrome).

    python scripts/screenshots.py http://localhost:8765 [path/to/german_speech.wav]
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765"
audio = sys.argv[2] if len(sys.argv) > 2 else None
out = Path(__file__).resolve().parent.parent / "docs"
SENTENCE = "Ich möchte mich für die Stelle als Werkstudent bewerben."

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")

    def page(w, h, scale=1):
        ctx = b.new_context(viewport={"width": w, "height": h}, device_scale_factor=scale)
        pg = ctx.new_page()
        pg.goto(base)
        pg.wait_for_selector("#start")
        return pg

    def study(pg, tag, focus, wrong):
        pg.select_option("#focus", focus)
        pg.click("#start")
        pg.wait_for_selector("#ans")
        pg.screenshot(path=out / f"{tag}-exercise.png")
        pg.fill("#ans", wrong)
        pg.press("#ans", "Enter")
        pg.wait_for_selector("#next")
        pg.screenshot(path=out / f"{tag}-feedback.png", full_page=True)

    d = page(1000, 760)
    study(d, "desktop", "konjunktiv2", "habe")
    d.click("#t-dash"); d.wait_for_selector(".lvl"); d.wait_for_timeout(300)
    d.screenshot(path=out / "desktop-dashboard.png", full_page=True)
    if audio:
        d.evaluate(f"S.pr={{sentence:{SENTENCE!r}}}; go('speak')")
        d.wait_for_selector("#file"); d.set_input_files("#file", audio)
        d.wait_for_selector(".target .heard", timeout=120000)
        d.screenshot(path=out / "desktop-pronunciation.png", full_page=True)

    m = page(390, 780, 2)
    study(m, "mobile", "passiv", "wird")
    m.click("#t-dash"); m.wait_for_selector(".lvl"); m.wait_for_timeout(300)
    m.screenshot(path=out / "mobile-dashboard.png")
    b.close()
