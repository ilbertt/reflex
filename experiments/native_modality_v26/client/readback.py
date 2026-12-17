"""Cold workspace check for the observed memory-only empty-state regression."""
import sys
from contextlib import ExitStack
from pathlib import Path

from playwright.sync_api import sync_playwright

from ..app import Handler, ThreadingHTTPServer
from ..session import Session
from ..wire import Machine
from .record import serve


def verify(image, disk, out):
    with ExitStack() as stack:
        guest = stack.enter_context(Machine(image,disk,202612))
        server = ThreadingHTTPServer(("127.0.0.1",0), Handler)
        server.session = Session(guest)
        server.host = "127.0.0.1:"+str(server.server_port)
        server.voice = None
        server.fixture = False
        server.workspace = "Guided run · cold readback"
        stack.enter_context(serve(server))
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome")
        stack.callback(browser.close)
        out.mkdir(exist_ok=False, parents=True)
        state = guest.state()
        if state["rows"] or state["cells"] != [{"id":301,"value":37}]:
            raise ValueError("Use a disposable disk from guest.guided_replay")
        for theme in ("light","dark"):
            for width in (390,1360):
                page = browser.new_page(viewport={"width":width,"height":900}, color_scheme=theme)
                page.goto("http://"+server.host)
                page.locator("#saved").filter(has_text="Memory: 37").wait_for(timeout=10000)
                content = page.locator("#saved").inner_text()
                if "No records yet." not in content or "Nothing saved" in content:
                    raise ValueError("Empty state contradicts durable memory")
                if page.locator("#results strong").inner_text() != "0":
                    raise ValueError("Zero result lost")
                page.screenshot(path=out/f"{theme}-{width}.png", full_page=True)
                page.close()
        if guest.state() != state:
            raise ValueError("Reading the workspace changed it")
        print("Memory-only readback passed in four viewports")


if __name__ == "__main__":
    verify(*map(Path,sys.argv[1:]))
