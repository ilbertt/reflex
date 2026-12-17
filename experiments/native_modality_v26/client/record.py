"""One continuous page, synthetic guest, explicitly labeled scripted scores."""
import json
import os
import secrets
import sys
import threading
from contextlib import contextmanager, ExitStack
from pathlib import Path

from playwright.sync_api import sync_playwright

from ...native_modality_v24.service import Server
from ..app import Handler, ThreadingHTTPServer
from ..fixture_service import Fixture
from ..service import Conversation, Scorer, TalkServer
from ..session import Session
from ..wire import Machine


@contextmanager
def serve(server):
    with server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            worker.join(5)


def record(elf, out):
    out.mkdir(exist_ok=False, parents=True)
    os.environ["REFLEX_LIVE_KEY"] = secrets.token_hex(32)
    trace = []
    errors = []
    stops = []
    with ExitStack() as stack:
        services = stack.enter_context(ExitStack())
        fixture = Fixture(extended=True)
        score_port = services.enter_context(serve(Server(fixture, 0)))
        talk_port = services.enter_context(serve(TalkServer(fixture, 0)))
        guest = stack.enter_context(Machine(elf, out/"demo.raw", 202612))
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        session = server.session = Session(guest, Scorer(score_port), Conversation(talk_port))
        session.trace = trace
        server.host = "127.0.0.1:"+str(server.server_port)
        server.voice = None
        server.fixture = True
        server.workspace = "Field notes · scripted demo"
        stack.enter_context(serve(server))
        stack.callback(session.act, {"op":"shutdown"})
        threading.Thread(target=session.background, daemon=True).start()
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--mute-audio"])
        stack.callback(browser.close)
        size = {"width": 1360, "height": 900}
        context = browser.new_context(record_video_dir=out, record_video_size=size, viewport=size)
        page = context.new_page()
        page.set_default_timeout(12000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        url = "http://"+server.host

        def wait(selector, text):
            page.locator(selector).filter(has_text=text).wait_for(state="visible")

        def checkpoint(name):
            stops.append({"stage":name, "revision":guest.state()["revision"],
                          "actions":len(trace), "connected":session.connected})
            # Editorial dwell only, never a readiness test.
            page.wait_for_timeout(1150)

        def send(text):
            editor = page.locator("textarea")
            editor.press_sequentially(text, delay=39)
            page.locator("#send").click()

        def save(text):
            wait("#proposal", text)
            page.locator("#save").click()
            wait("#messages", text)

        try:
            page.goto(url)
            wait("#saved", "Nothing saved")
            assert guest.state()["revision"] == 0
            checkpoint("empty guest")
            page.locator("#link").click()
            wait("#connection","Scripted test")
            send("What is a sensor reading?")
            wait("#messages","particular time")
            send("Please save a reading.")
            wait("#messages","Which reading")
            checkpoint("clarification")
            send("Remember reading 37.")
            save("New record")
            checkpoint("direct memory")
            send("When resource capacity changes, tell me the number of available slots.")
            save("Responsibility")
            checkpoint("second objective")
            page.goto(url+"/inspect")
            wait("#summary","idle")
            page.locator("#capacity").select_option("2")
            wait("#events", "Response")
            checkpoint("event")
            page.locator("#capacity").select_option("0")
            page.locator("details.reaction").nth(1).wait_for(state="visible")
            page.goto(url)
            wait("#messages", "Update: 2")
            wait("#messages", "Update: 0")
            checkpoint("capacity reversal")
            send("Save Triple as reading times 3, on append.")
            save("Triple: 111")
            checkpoint("installed")
            send("interruption check")
            page.locator("#stop").click()
            wait("#messages","Stopped.")
            page.locator("#link").click()
            wait("#connection","Offline")
            services.close()
            checkpoint("services stopped")
            page.locator("#insert input").fill("-19")
            page.locator("#insert button").click()
            wait("#results", "-57")
            checkpoint("disconnected")
            with session.guard:
                before = guest.state()
                session.view = guest.restart()
                assert session.view == before and not session.connected
                session.note("Cold start complete. Saved information and calculations restored.")
            page.reload()
            wait("#results","-57")
            wait("#messages","Cold start complete")
            assert not errors
            checkpoint("cold boot")
        finally:
            context.close()
            Path(page.video.path()).rename(out/"continuous.webm")
            (out/"recording.json").write_text(json.dumps({
                "authority":"scripted fixture, real guest", "trace":trace, "errors":errors,
                "checkpoints":stops, "final":guest.state()}, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    record(Path(sys.argv[1]), Path(sys.argv[2]))
