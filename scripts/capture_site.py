"""Capture README images from the running site with headless Chrome.

Needs the API on :8000 and the site on :5173. Every picture is the real page
answering real requests; nothing is composited.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import websockets
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets"
SITE = "http://localhost:5173"
CHROME = next((c for c in (shutil.which("chrome"), r"C:\Program Files\Google\Chrome\Application\chrome.exe", shutil.which("google-chrome")) if c and Path(c).exists()), None)


class Page:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def call(self, method: str, **params):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == self.n:
                return m.get("result", {})

    async def js(self, code: str):
        return await self.call("Runtime.evaluate", expression=code, awaitPromise=True)

    async def open(self, path: str, wait: float = 6.0):
        await self.call("Page.navigate", url=SITE + path)
        await asyncio.sleep(wait)

    async def press(self, text: str, wait: float = 5.0):
        await self.js(f"[...document.querySelectorAll('button')].find(b => b.textContent.trim() === {json.dumps(text)}).click()")
        await asyncio.sleep(wait)

    async def grab(self) -> Image.Image:
        r = await self.call("Page.captureScreenshot", format="png")
        return Image.open(io.BytesIO(base64.b64decode(r["data"]))).convert("RGB")

    async def save(self, name: str):
        (await self.grab()).save(OUT / f"{name}.jpg", quality=88, optimize=True, progressive=True)
        print("saved", name, flush=True)


async def main() -> None:
    if not CHROME:
        sys.exit("Chrome was not found.")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        proc = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=9333", f"--user-data-dir={prof}", "--no-first-run", "--hide-scrollbars", "--enable-gpu", "--use-angle=d3d11" if sys.platform == "win32" else "--use-gl=angle", "--window-size=1600,900", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(40):
                try:
                    tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
                    break
                except OSError:
                    await asyncio.sleep(0.25)
            url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
            async with websockets.connect(url, max_size=None) as ws:
                p = Page(ws)
                await p.call("Emulation.setDeviceMetricsOverride", width=1600, height=900, deviceScaleFactor=1, mobile=False)
                await p.open("/")
                await p.save("home")
                await p.open("/?tab=network")
                await p.press("Real 2025 storms")
                await p.save("network")
                await p.open("/?tab=evidence")
                await p.save("evidence")
                await p.open("/?tab=dispatch", 4)
                await p.press("Ask", 4)
                await p.save("dispatch")
                await p.open("/?tab=forecast", 8)
                frames = [await p.grab() for _ in range(6)]
                await p.press("Storm ATL", 0)
                for _ in range(44):
                    frames.append(await p.grab())
                    await asyncio.sleep(0.04)
                await asyncio.sleep(2)
                small = [f.resize((960, 540), Image.LANCZOS) for f in frames]
                small[0].save(OUT / "storm.webp", save_all=True, append_images=small[1:], duration=[260] * 6 + [110] * 43 + [2600], loop=0, quality=66, method=5)
                print("saved storm", round((OUT / "storm.webp").stat().st_size / 1e6, 2), "MB", flush=True)
                await p.call("Browser.close")
        finally:
            proc.terminate()


if __name__ == "__main__":
    asyncio.run(main())
