"""Operator-guided CPU demonstration on Boat. No score fixtures or reference actions."""
import json
import os
import secrets
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from playwright.sync_api import sync_playwright

from ...native_modality_v24.service import Server
from ..app import Handler, ThreadingHTTPServer
from ..local import load
from ..service import Scorer
from ..session import Session
from ..wire import Machine
from .record import serve


REQUESTS = (
    "Define one signed integer field named reading so I can log measurements.",
    "Insert one new record with reading 37.",
    "Subscribe a standing responsibility: whenever resource capacity changes, notify me of its new value.",
    "Construct a reusable function named Triple to show 3 times the latest reading.",
    "Set the trigger of Triple so it runs on each new record.",
)


def walk(page, url, session, guest, services, record):
    """Script the human side only. Continue after mistakes without repairing them."""
    def wait_text(selector, text):
        page.locator(selector).filter(has_text=text).wait_for(state="visible")

    def settle():
        limit = time.monotonic()+100
        while time.monotonic() < limit:
            with session.guard:
                if session.status in ("idle", "preview", "uncertain") and not session.inbox.pending:
                    return session.status
            page.wait_for_timeout(200)
        raise TimeoutError("The session did not settle")

    def capture(name):
        with session.guard:
            snap = session.state()
            record["stages"].append(dict(name=name, connected=session.connected, state=snap["workspace"],
                                         deliveries=session.deliveries, status=session.status,
                                         error=session.error, trace_length=len(session.trace),
                                         last_message=session.messages[-1:] or []))
        page.wait_for_timeout(1800)

    def submit(request):
        if not session.connected:
            raise ConnectionError("Numerical service disconnected")
        page.locator("textarea").press_sequentially(request, delay=34)
        with page.expect_response(url+"/action") as sent:
            page.locator("#send").click()
        if not sent.value.ok:
            raise RuntimeError("Request rejected")
        if settle() == "preview":
            page.locator("#proposal").wait_for(state="visible")
            capture("proposed: "+request)
            # Simulated consent to every visible proposal. No correctness filter.
            with page.expect_response(url+"/action") as approved:
                page.locator("#save").click()
            if not approved.value.ok:
                raise RuntimeError("Approval rejected")
        settle()
        capture(request)

    page.goto(url)
    wait_text("#saved", "Nothing saved")
    if guest.state()["revision"] != 0:
        raise ValueError("Not a fresh workspace")
    capture("empty guest")
    page.locator("#link").click()
    wait_text("#connection","Connected")
    for request in REQUESTS[:3]:
        submit(request)
    page.goto(url+"/inspect")
    wait_text("#summary","idle")
    for capacity in (2, 0):
        with page.expect_response(url+"/action") as changed:
            page.locator("#capacity").select_option(str(capacity))
        if not changed.value.ok:
            raise RuntimeError("Resource change rejected")
        settle()
        capture(f"simulated capacity {capacity}")
    page.goto(url)
    wait_text("#connection","Connected")
    for request in REQUESTS[3:]:
        submit(request)
    page.locator("#link").click()
    wait_text("#connection","Offline")
    services.close()
    capture("scorer stopped")
    fields = page.locator("#insert input")
    if fields.count() == 1 and fields.get_attribute("type") == "number":
        fields.fill("-19")
        with page.expect_response(url+"/action") as appended:
            page.locator("#insert button").click()
        record["offline_submit_accepted"] = appended.value.ok
        settle()
        capture("manual unseen input")
    else:
        capture("no compatible one-number input")
    with session.guard:
        before = guest.state()
        session.view = guest.restart()
        record["cold_equal"] = session.view == before
        if not record["cold_equal"] or session.connected:
            raise RuntimeError("Cold readback failed")
        session.note("Cold start complete. Workspace read back from disk.")
    page.reload()
    wait_text("#messages", "Cold start complete")
    capture("cold boot")


def main(elf, snapshot, out):
    out.mkdir(exist_ok=False, parents=True)
    os.environ["REFLEX_LIVE_KEY"] = secrets.token_hex(32)
    record = {"authority":"GS1 scores; scripted operator, one-change cap and simulated consent",
              "stages":[], "trace":[], "errors":[]}
    with ExitStack() as stack:
        services = stack.enter_context(ExitStack())
        provider, record["model"] = load(snapshot)
        services.callback(provider.close)
        port = services.enter_context(serve(Server(provider, 0)))
        guest = stack.enter_context(Machine(elf, out/"demo.raw", 202612))
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        session = server.session = Session(guest, Scorer(port), review_each=True)
        session.trace = record["trace"]
        server.host = "127.0.0.1:"+str(server.server_port)
        server.voice = None
        server.fixture = False
        server.workspace = "GS1 · guided synthetic run"
        stack.enter_context(serve(server))
        stack.callback(session.act, {"op":"shutdown"})
        threading.Thread(target=session.background, daemon=True).start()
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--mute-audio"])
        stack.callback(browser.close)
        size = {"width":1360,"height":900}
        context = browser.new_context(record_video_dir=out, record_video_size=size, viewport=size)
        page = context.new_page()
        page.set_default_timeout(12000)
        page.on("pageerror", lambda exc: record["errors"].append(type(exc).__name__))
        try:
            walk(page, "http://"+server.host, session, guest, services, record)
        except Exception as error:
            record["errors"].append(type(error).__name__)
            raise
        finally:
            context.close()
            Path(page.video.path()).rename(out/"continuous.webm")
            (out/"recording.json").write_text(json.dumps(record,allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
