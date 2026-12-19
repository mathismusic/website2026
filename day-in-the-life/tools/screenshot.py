"""Serve web/ locally and screenshot it in headless Chromium.

Run:  python tools/screenshot.py out.png [--wait 1.5] [--query "t=12&paused"]
"""
import argparse
import functools
import http.server
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parent.parent / "web"

parser = argparse.ArgumentParser()
parser.add_argument("out")
parser.add_argument("--wait", type=float, default=1.5, help="seconds of animation before the shot")
parser.add_argument("--query", default="", help="URL query, e.g. t=12&paused&yaw=0.5")
args = parser.parse_args()

handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(WEB))
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

with sync_playwright() as p:
    browser = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.on("console", lambda m: print("console:", m.text))
    page.on("pageerror", lambda e: print("pageerror:", e))
    page.goto(f"http://127.0.0.1:{server.server_port}/index.html?{args.query}")
    page.wait_for_function("window.__ready === true", timeout=30000)
    page.wait_for_timeout(args.wait * 1000)
    page.screenshot(path=args.out)
    browser.close()
server.shutdown()
