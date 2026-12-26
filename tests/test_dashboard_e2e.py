"""The dashboard in a real browser, talking to a real server.

Drives a headless Chrome over its debugging protocol, so it needs no browser-automation
package. Skipped where no Chrome is installed (set CHROME_PATH to point at one).
"""
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import uvicorn

from smart_attendance.serving.api import create_app

from .conftest import FakeDetector, FakeEmbedder, enroll

websockets = pytest.importorskip("websockets.sync.client")

_CANDIDATES = (
    os.environ.get("CHROME_PATH"),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
)
CHROME = next((path for path in _CANDIDATES if path and Path(path).exists()), None)
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chrome or Chromium installed")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _until(check, seconds=30, what="the page"):
    end = time.monotonic() + seconds
    while True:
        value = check()
        if value:
            return value
        if time.monotonic() > end:
            raise AssertionError(f"Timed out waiting for {what}")
        time.sleep(0.05)


class Browser:
    def __init__(self, channel):
        self.channel, self.count, self.problems = channel, 0, []
        for domain in ("Page", "Runtime", "Log"):
            self.call(f"{domain}.enable")

    def call(self, method, **params):
        self.count += 1
        self.channel.send(json.dumps({"id": self.count, "method": method, "params": params}))
        while True:
            reply = json.loads(self.channel.recv(timeout=30))
            self._note(reply)
            if reply.get("id") == self.count:
                assert "error" not in reply, reply["error"]
                return reply.get("result", {})

    def _note(self, message):
        method, params = message.get("method"), message.get("params", {})
        if method == "Runtime.exceptionThrown":
            self.problems.append(params["exceptionDetails"])
        elif method == "Runtime.consoleAPICalled" and params["type"] == "error":
            self.problems.append(params["args"])
        elif method == "Log.entryAdded" and params["entry"]["level"] == "error":
            self.problems.append(params["entry"]["text"] + " " + params["entry"].get("url", ""))
        elif method == "Page.javascriptDialogOpening":
            self.problems.append("a dialog opened: " + params["message"])

    def js(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True,
                           awaitPromise=True)
        assert "exceptionDetails" not in result, result["exceptionDetails"]
        return result["result"].get("value")

    def open(self, address, title):
        self.call("Page.navigate", url=address)
        self.heading(title)

    def heading(self, title):
        _until(lambda: self.js("document.querySelector('#page h1')?.textContent") == title,
               what=f"the {title!r} page")

    def status(self, start):
        _until(lambda: (self.js("document.querySelector('#page [role=status]')?.textContent")
                        or "").startswith(start), what=f"a status starting {start!r}")


@pytest.fixture
def site(settings, db):
    enroll(db, "asha")
    enroll(db, "bilal")
    db.mark_attendance(db.person_id("Asha"), 0.9, when=datetime.now() - timedelta(minutes=1))
    port = _free_port()
    app = create_app(settings, detector=FakeDetector(), embedder=FakeEmbedder())
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _until(lambda: server.started, what="the server")
    yield f"http://127.0.0.1:{port}/", db
    server.should_exit = True
    thread.join(10)


@pytest.fixture
def browser(tmp_path):
    port = _free_port()
    flags = [CHROME, "--headless=new", f"--remote-debugging-port={port}",
             f"--user-data-dir={tmp_path / 'profile'}", "--no-first-run",
             "--hide-scrollbars", "about:blank"]
    if os.environ.get("CI"):
        flags.insert(1, "--no-sandbox")  # containers without user namespaces
    process = subprocess.Popen(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def debugger():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2) as reply:
                pages = [t for t in json.load(reply) if t["type"] == "page"]
            return pages[0]["webSocketDebuggerUrl"] if pages else None
        except OSError:
            return None

    try:
        with websockets.connect(_until(debugger, what="Chrome"), max_size=None) as channel:
            yield Browser(channel)
    finally:
        process.terminate()
        process.wait(10)


def test_an_operator_adds_marks_and_corrects_by_hand(site, browser):
    address, db = site
    name = "Devi <b>Rao</b>"  # a name must appear as text, never become markup

    browser.open(address, "Overview")
    assert "Present today" in browser.js("document.querySelector('#page').textContent")

    browser.open(address + "#/corrections", "Corrections")
    browser.js(f"document.querySelector('[aria-label=\"Full name\"]').value = {json.dumps(name)};"
               "document.querySelector('[aria-label=\"Full name\"]').form.requestSubmit()")
    browser.status("Added")
    assert name in [p["name"] for p in db.people()]

    choose = (f"document.querySelector('[aria-label=\"Person\"]').value = {json.dumps(name)};"
              "document.querySelector('[aria-label=\"Reason\"]').value = 'signed the register';")
    browser.js(choose + "document.querySelector('[aria-label=\"Person\"]').form.requestSubmit()")
    browser.status("Marked")
    assert {r["name"] for r in db.attendance() if r["source"] == "manual"} == {name}
    table = browser.js("document.querySelector('#page table').textContent")
    assert name in table and "signed the register" in table
    assert browser.js("document.querySelectorAll('#page table b').length") == 0

    browser.js(choose + "[...document.querySelectorAll('#page button')]"
                        ".find((b) => b.textContent === 'Remove record').click()")
    browser.status("Removed")
    assert [r for r in db.attendance() if r["source"] == "manual"] == []
    assert browser.problems == []


def test_every_page_loads_without_errors_and_fits_a_phone(site, browser):
    address, _ = site
    browser.call("Emulation.setDeviceMetricsOverride", width=390, height=844,
                 deviceScaleFactor=1, mobile=True)
    pages = [("", "Overview"), ("attendance", "Attendance"), ("corrections", "Corrections"),
             ("person/Asha", "Asha"), ("forecast", "Who may be absent"),
             ("audit", "Enrollment check"), ("search", "Photo search"), ("ask", "Ask"),
             ("results", "Lab results"), ("model", "Recognition model"),
             ("about", "How it works")]
    browser.open(address, "Overview")
    for path, title in pages:
        browser.js(f"location.hash = {json.dumps('#/' + path)}")
        browser.heading(title)
        over = browser.js("document.documentElement.scrollWidth - innerWidth")
        assert over <= 0, f"{title} is {over}px wider than a phone"
    assert browser.problems == []
