#!/usr/bin/env python3
"""Smoke test of the web viewer in a real browser (headless Google Chrome or Chromium), with no installs.

Run from the project folder, with the virtual environment on:

    python tools/viewer_smoke.py [--shots results/viewer/smoke] [--keep]

What it does
  1. Builds a temporary project of its own: a few synthetic recordings (a small one, a larger one with several
     suction passes, one without a known amount, and a new file that is not in its manifest), a manifest, and empty
     results and cache folders. It never reads or writes the real data, manifest, results or cache.
  2. Starts the viewer for that project on a free port of 127.0.0.1, in this process, and starts headless Chrome with
     a debugging port. It drives the page through the Chrome DevTools protocol (a small WebSocket client written with
     the standard library only).
  3. Follows the page as a person would:
       home state; a card pressed too early; the picker (typing, arrow keys, Esc, Tab, the focus ring);
       Open; card 2 (headline and two plots); the "See more information about this" toggle; the sticky header after
       scrolling; card 3 (prepared by itself); card 4; another recording picked while card 4 is active; a reload;
       the new file and its form;
     and checks that the browser reported no JavaScript error.
  4. Saves screenshots to --shots (default results/viewer/smoke/, which git ignores): home.png, peaks.png,
     volume.png, volume_more.png, size.png, size_more.png and form.png. This is the only thing it writes outside the temporary project.

It prints one PASS or FAIL line per check and exits with 1 if any check fails. When Chrome is not found, cannot be
started, or its debugging port does not answer within 15 seconds, it prints SKIP with the reason and exits with 0.
Chrome, the viewer and the temporary folders are always stopped and removed at the end, also after a failure or
Ctrl-C (use --keep to keep the temporary project for a look).
"""
from __future__ import annotations

import argparse
import atexit
import base64
import csv
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CHROMES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
           "/Applications/Chromium.app/Contents/MacOS/Chromium", "google-chrome", "chromium", "chromium-browser",
           "chrome"]
START_TIMEOUT = 15.0            # seconds for Chrome's debugging port to answer
STEP_TIMEOUT = 240.0            # seconds for one step of the page (Open, a preparation)


class Skip(Exception):
    """The smoke test cannot run here; the message says why in plain words."""


# ------------------------------------------------------------------ the temporary project
def write_recording(path: str, seconds: float, peak_times, seed: int) -> None:
    """A synthetic recording: noise around a baseline on both channels and a narrow peak at each time."""
    import numpy as np

    from suctionpeaks.io import FS

    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    for tp in peak_times:
        h = rng.uniform(350, 450)
        lo, hi = max(0, int((tp - 0.02) * FS)), min(n, int((tp + 0.02) * FS))
        a2[lo:hi] += h * np.exp(-0.5 * ((t[lo:hi] - tp) / 0.0025) ** 2)
        a1[lo:hi] += 0.35 * h * np.exp(-0.5 * ((t[lo:hi] - tp - 0.004) / 0.0025) ** 2)
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("adc1,adc2\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",")


def passes_of(counts, spacing=0.12, pause=4.0, start=1.0):
    """Peak times for passes with the given numbers of peaks, a pause between passes; and the length in seconds."""
    times, t = [], start
    for k, c in enumerate(counts):
        times += [t + i * spacing for i in range(c)]
        t += c * spacing + pause
    return times, t + 1.0


def build_project(root: str) -> dict:
    """The synthetic project: a phantom group with three known amounts (one with three passes), a recording without
    an amount, and one file that is not in the manifest. About 20 peaks per ml per pass."""
    rows = []
    spec = [("small_one_pass", 1, [21], "1"), ("larger_three_passes", 2, [38, 42, 40], "2"),
            ("third_amount", 3, [57], "3"), ("amount_unknown", None, [30], "")]
    for seed, (rid, amount, counts, amount_text) in enumerate(spec, 1):
        times, seconds = passes_of(counts)
        write_recording(os.path.join(root, "rec", rid + ".csv"), seconds, times, seed)
        rows.append(dict(id=rid, path=f"rec/{rid}.csv", material="phantom", concentration="high", amount=amount_text,
                         unit="ml", passes=str(len(counts)), sample=rid, source="smoke test", notes=""))
    times, seconds = passes_of([25])
    write_recording(os.path.join(root, "rec", "found_later"), seconds, times, 9)     # no ending, not in the manifest
    manifest = os.path.join(root, "manifest.csv")
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return dict(manifest=manifest, out=os.path.join(root, "results"), cache=os.path.join(root, "cache"),
                small="small_one_pass", large="larger_three_passes", unknown="amount_unknown", new="found_later")


# ------------------------------------------------------------------ Chrome
def find_chrome():
    for c in CHROMES:
        path = c if os.path.isabs(c) else shutil.which(c)
        if path and os.path.exists(path):
            return path
    return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def page_socket_url(port: int, proc) -> str:
    """The WebSocket address of Chrome's first page, once its debugging port answers (Skip after START_TIMEOUT)."""
    t0 = time.time()
    while time.time() - t0 < START_TIMEOUT:
        if proc.poll() is not None:
            raise Skip(f"Chrome stopped right after it started (exit code {proc.returncode}).")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                targets = json.loads(r.read().decode())
            pages = [t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            if pages:
                return pages[0]["webSocketDebuggerUrl"]
        except (OSError, ValueError):
            pass
        time.sleep(0.25)
    raise Skip(f"Chrome's debugging port did not answer within {START_TIMEOUT:.0f} seconds.")


class DevTools:
    """A very small Chrome DevTools client over a WebSocket (RFC 6455 text frames), standard library only."""

    def __init__(self, ws_url: str):
        u = urllib.parse.urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname, u.port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
                          .encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("Chrome closed the connection during the handshake")
            head += chunk
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError("Chrome refused the WebSocket connection")
        self.buf = head.split(b"\r\n\r\n", 1)[1]
        self.next_id = 0
        self.errors = []                            # JavaScript errors reported by the page

    def _read(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("Chrome closed the connection")
            self.buf += chunk
        data, self.buf = self.buf[:n], self.buf[n:]
        return data

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        head = bytes([0x80 | opcode])
        n = len(payload)
        if n < 126:
            head += bytes([0x80 | n])
        elif n < 65536:
            head += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            head += bytes([0x80 | 127]) + struct.pack(">Q", n)
        mask = os.urandom(4)
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def _message(self) -> dict:
        parts = []
        while True:
            b0, b1 = self._read(2)
            opcode, n = b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            data = self._read(n)
            if mask:
                data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
            if opcode == 0x9:                        # ping
                self._send_frame(0xA, data)
                continue
            if opcode == 0x8:
                raise ConnectionError("Chrome closed the connection")
            if opcode in (0x1, 0x0):
                parts.append(data)
                if b0 & 0x80:
                    return json.loads(b"".join(parts).decode("utf-8"))

    def call(self, method: str, **params):
        self.next_id += 1
        my = self.next_id
        self._send_frame(0x1, json.dumps({"id": my, "method": method, "params": params}).encode())
        while True:
            msg = self._message()
            if msg.get("id") == my:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error'].get('message')}")
                return msg.get("result", {})
            self._event(msg)

    def _event(self, msg: dict) -> None:
        m, p = msg.get("method"), msg.get("params", {})
        if m == "Runtime.exceptionThrown":
            d = p.get("exceptionDetails", {})
            self.errors.append((d.get("exception") or {}).get("description") or d.get("text", "an exception"))
        elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
            self.errors.append(" ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", [])))

    def js(self, expression: str):
        r = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"the page could not run: {expression[:80]}")
        return r.get("result", {}).get("value")

    def wait(self, expression: str, timeout: float = STEP_TIMEOUT) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.js(expression):
                    return True
            except RuntimeError:
                pass
            time.sleep(0.2)
        return False

    def key(self, key: str, code: int) -> None:
        for kind in ("rawKeyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=kind, key=key, code=key, windowsVirtualKeyCode=code,
                      nativeVirtualKeyCode=code)

    def type_into_picker(self, text: str) -> None:
        self.js("(() => { const i = document.getElementById('pick-input'); i.focus(); i.select(); return true; })()")
        self.call("Input.insertText", text=text)

    def screenshot(self, path: str) -> bool:
        data = self.call("Page.captureScreenshot", format="png")["data"]
        with open(path, "wb") as f:
            f.write(base64.b64decode(data))
        return os.path.getsize(path) > 1000

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# ------------------------------------------------------------------ the test
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Smoke test of the web viewer in headless Chrome, on a temporary project.")
    ap.add_argument("--shots", default=os.path.join("results", "viewer", "smoke"),
                    help="folder for the screenshots (default results/viewer/smoke)")
    ap.add_argument("--keep", action="store_true", help="keep the temporary project (its path is printed)")
    a = ap.parse_args(argv)
    binary = find_chrome()
    if not binary:
        print("SKIP  no Google Chrome or Chromium found; nothing was tested")
        return 0

    state = {"proc": None, "server": None, "dirs": [], "tools": None}

    def cleanup():
        tools, state["tools"] = state["tools"], None
        if tools:
            tools.close()
        proc, state["proc"] = state["proc"], None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        server, state["server"] = state["server"], None
        if server is not None:
            server[0].should_exit = True
            server[1].join(timeout=10)
        for d in state["dirs"]:
            shutil.rmtree(d, ignore_errors=True)
        state["dirs"] = []

    atexit.register(cleanup)
    results = []

    def check(label, ok, detail=""):
        results.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f": {detail}" if detail else ""))
        return ok

    project = None
    try:
        project = tempfile.mkdtemp(prefix="viewer_smoke_project_")
        profile = tempfile.mkdtemp(prefix="viewer_smoke_chrome_")
        state["dirs"] = [profile] + ([] if a.keep else [project])
        print(f"Building a temporary project in \"{project}\" ...")
        p = build_project(project)

        import uvicorn

        from suctionpeaks.viewer_api import create_viewer

        port = free_port()
        server = uvicorn.Server(uvicorn.Config(create_viewer(p["manifest"], p["out"], p["cache"]), host="127.0.0.1",
                                               port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        state["server"] = (server, thread)
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.1)
        base = f"http://127.0.0.1:{port}"

        debug_port = free_port()
        try:
            state["proc"] = subprocess.Popen(
                [binary, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                 "--no-default-browser-check", f"--user-data-dir={profile}", f"--remote-debugging-port={debug_port}",
                 "--remote-allow-origins=*", "--window-size=1400,1000", "about:blank"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            raise Skip(f"Chrome could not be started ({e}).")
        t = DevTools(page_socket_url(debug_port, state["proc"]))
        state["tools"] = t
        for domain in ("Page", "Runtime"):
            t.call(f"{domain}.enable")
        t.call("Emulation.setDeviceMetricsOverride", width=1400, height=1000, deviceScaleFactor=1, mobile=False)
        shots = os.path.abspath(a.shots)
        os.makedirs(shots, exist_ok=True)

        def shot(name):
            path = os.path.join(shots, name)
            ok = t.screenshot(path)
            print(f"      screenshot: {path if ok else 'not made'}")

        def answer(card):
            return t.js(f"document.querySelector('#card-{card} .main .answer').textContent || "
                        f"document.querySelector('#card-{card} .main .reason').textContent || ''")

        # ---- home
        t.call("Page.navigate", url=base + "/")
        check("home: the page loads", t.wait("document.readyState === 'complete' && !!window.Plotly", 30))
        check("home: centred, nothing open", t.js("document.body.className") == "home"
              and t.js("document.getElementById('content').hidden"))
        check("home: the three cards", t.js("document.querySelectorAll('#cards .card').length") == 3)
        t.js("document.querySelector('.card[data-card=peaks]').click()")
        check("home: a card pressed too early says so", t.js("!document.getElementById('pick-first').hidden"))
        shot("home.png")

        # ---- the picker: type, arrows, Esc, Tab
        t.type_into_picker(p["small"][:8])
        check("picker: typing opens a filtered list", t.wait("!document.getElementById('pick-list').hidden && "
              "document.querySelectorAll('#pick-list [role=option]').length >= 1", 10))
        t.key("ArrowDown", 40)
        check("picker: the arrow keys move the highlight",
              bool(t.js("document.getElementById('pick-input').getAttribute('aria-activedescendant')")))
        t.key("Escape", 27)
        check("picker: Esc closes the list", t.js("document.getElementById('pick-list').hidden"))
        t.type_into_picker(p["small"])
        t.wait("!document.getElementById('pick-list').hidden", 10)
        t.key("Tab", 9)
        check("picker: Tab keeps the choice and moves to Open",
              t.js("document.getElementById('pick-input').value") == p["small"]
              and t.js("document.activeElement && document.activeElement.id") == "open-btn")
        outline = t.js("getComputedStyle(document.activeElement).outlineStyle")
        check("picker: the focus can be seen", outline not in (None, "none"), f"outline {outline}")

        # ---- open and card 2
        t.js("document.getElementById('open-btn').click()")
        check(f"open \"{p['small']}\"", t.wait("document.body.className === 'open' && "
              "/^Opened /.test(document.getElementById('open-line').textContent)"),
              t.js("document.getElementById('open-line').textContent || document.getElementById('top-error').textContent"))
        ok = t.wait("/peak groups? in this recording$/.test(document.getElementById('peaks-headline').textContent) && "
                    "document.querySelectorAll('#overview .main-svg').length > 0 && "
                    "document.querySelectorAll('#detail .main-svg').length > 0", 60)
        check("card 2: the headline and both plots", ok, t.js("document.getElementById('peaks-headline').textContent"))
        check("card 2: the grey note under the headline",
              t.js("document.querySelector('#card-peaks .main .hint').textContent") == "Peaks that overlap are counted as one group, so a person may count more peaks by eye.",
              t.js("document.querySelector('#card-peaks .main .hint').textContent"))
        check("card 2: the address", t.js("location.hash") == f"#{p['small']}/peaks", t.js("location.hash"))
        legend = t.js("(document.querySelector('#detail .legend') || {}).textContent || ''")
        check("card 2: the legend says peak groups", "peak groups (one marker per group)" in legend, legend[:80])
        shot("peaks.png")

        # ---- the toggle and the sticky header
        t.js("document.querySelector('#card-peaks .more-toggle').click()")
        check("card 2: \"See more information about this\" opens the details",
              t.js("!document.getElementById('more-peaks').hidden && "
                   "document.querySelector('#card-peaks .more-toggle').getAttribute('aria-expanded') === 'true'"))
        note = t.js("(document.querySelector('#card-peaks .delay-note') || {}).textContent || ''")
        check("card 2: the grey line about the 25 ms delay limit under the table",
              note.startswith("A delay of -25.00 or 25.00 ms means the delay is beyond what the program can measure")
              and t.js("document.querySelector('#card-peaks .delay-note').offsetParent !== null"), note[:60])
        t.js("window.scrollTo(0, 800)")
        time.sleep(0.3)
        top = t.js("document.getElementById('top').getBoundingClientRect().top")
        check("the header stays at the top after scrolling", t.js("window.scrollY") > 0 and abs(top) < 1,
              f"scrolled {t.js('window.scrollY')} px, header at {top}")
        t.js("window.scrollTo(0, 0)")
        t.js("document.querySelector('#card-peaks .more-toggle').click()")
        check("card 2: the toggle closes the details again", t.js("document.getElementById('more-peaks').hidden"))

        # ---- card 3 (prepared by itself), card 4
        t.js("document.querySelector('.card[data-card=volume]').click()")
        ok = t.wait("/^Estimated (volume|amount): /.test(document.querySelector('#card-volume .main .answer').textContent)"
                    " || !document.querySelector('#card-volume .main .reason').hidden")
        check("card 3: the main result", ok and answer("volume").startswith("Estimated"), answer("volume"))
        check("card 3: the address", t.js("location.hash") == f"#{p['small']}/volume", t.js("location.hash"))
        line = t.js("document.querySelector('#card-volume .main .setup-line').textContent")
        check("card 3: a calibration recording has the grey line", line == "This recording was used to set up the method, so the difference is smaller than for a new recording.", line)
        shot("volume.png")
        t.js("document.querySelector('#card-volume .more-toggle').click()")
        ok = t.wait("!document.getElementById('more-volume').hidden && "
                    "document.querySelector('#card-volume .group-sentence').textContent.length > 0 && "
                    "!!document.querySelector('#card-volume .report-box iframe')", 30)
        check("card 3: the details (method, checks, report, update button)", ok)
        loo = t.js("document.querySelector('#card-volume .more .loo-line').textContent")
        check("card 3: the details show the estimate with its sample left out",
              loo.startswith("Estimated without this recording's sample in the method (leave one sample out): "), loo)
        shot("volume_more.png")
        t.js("document.querySelector('#card-volume .more-toggle').click()")
        t.js("document.querySelector('.card[data-card=size]').click()")
        ok = t.wait("/^Predicted size: /.test(document.querySelector('#card-size .main .answer').textContent) || "
                    "!document.querySelector('#card-size .main .reason').hidden")
        check("card 4: the main result", ok and answer("size").startswith("Predicted size: "), answer("size"))
        line = t.js("document.querySelector('#card-size .main .setup-line').textContent")
        check("card 4: a calibration recording has the grey line", line == "This recording was used to set up the method, so the difference is smaller than for a new recording.", line)
        shot("size.png")
        t.js("document.querySelector('#card-size .more-toggle').click()")
        ok = t.wait("!document.getElementById('more-size').hidden && "
                    "/RESULT/.test(document.querySelector('#card-size .block').textContent) && "
                    "document.querySelector('#card-size .figure').complete && "
                    "document.querySelector('#card-size .figure').naturalWidth > 0", 30)
        check("card 4: the details (RESULT block and figure)", ok)
        shot("size_more.png")
        t.js("document.querySelector('#card-size .more-toggle').click()")

        # ---- another recording while card 4 is active, then a reload
        before = answer("size")
        t.type_into_picker(p["unknown"])
        t.wait("!document.getElementById('pick-list').hidden", 10)
        t.key("Enter", 13)
        ok = t.wait(f"location.hash === '#{p['unknown']}/size' && "
                    "/^Predicted size: /.test(document.querySelector('#card-size .main .answer').textContent)")
        check("card 4 is drawn again for another recording", ok and answer("size") != before, answer("size"))
        check("card 4: no grey setup line for a sample to predict",
              t.js("document.querySelector('#card-size .main .setup-line').hidden"))
        t.call("Page.reload")
        ok = t.wait(f"document.getElementById('pick-input').value === '{p['unknown']}' && "
                    "document.querySelector('.card[data-card=size]').getAttribute('aria-pressed') === 'true' && "
                    "/^Predicted size: /.test(document.querySelector('#card-size .main .answer').textContent)", 60)
        check("a reload comes back to the same recording and card", ok, t.js("location.hash"))

        # ---- the new file and its form
        t.type_into_picker(p["new"])
        t.wait("!document.getElementById('pick-list').hidden", 10)
        tag = t.js("(document.querySelector('#pick-list .option.active .opt-tag') || {}).textContent")
        head = t.js("(document.querySelector('#pick-list .group-head') || {}).textContent")
        check("the new file is listed under \"New files found\", \"not described\"",
              tag == "not described" and head == "New files found", f"{head}: {tag}")
        t.key("Enter", 13)
        ok = t.wait("!document.querySelector('#card-size .form-box').hidden && "
                    "document.querySelector('#card-size .form-box h2').textContent === "
                    "'Tell the program about this recording'")
        check("card 4 asks about the new file", ok)
        shot("form.png")

        check("no JavaScript error", not t.errors, "; ".join(t.errors[:3]))
    except Skip as e:
        print(f"SKIP  {e} Nothing was tested.")
        cleanup()
        return 0
    except Exception as e:                          # the reason in one line; cleaning up happens below
        check("the smoke test ran to the end", False, f"{type(e).__name__}: {e}")
    finally:
        if a.keep and project:
            print(f"The temporary project is kept in \"{project}\".")
        cleanup()
    print(f"\n{sum(results)} of {len(results)} checks passed.")
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
