"""Loopback Mac client. No infrastructure management, ever."""
import argparse
import hashlib
import json
import os
import secrets
import shutil
import threading
import wave
import webbrowser
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path

from ..native_modality_v25 import vault
from ..native_modality_v25.app import Handler as PersonalHandler, Voice
from .guest.assets import ELF, META
from .local import load as load_local
from .service import Scorer, Conversation
from .session import Session
from .wire import Machine

ROOT = Path(__file__).resolve().parent
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/inspect": ("inspect.html", "text/html; charset=utf-8"),
         "/live.js": ("live.js", "application/javascript"),
         "/live.css": ("live.css", "text/css")}


class Handler(PersonalHandler):
    def reply(self, obj, code=200, mime="application/json"):
        try:
            super().reply(obj, code, mime)
        except (BrokenPipeError, ConnectionResetError):
            # Navigation can close a pending poll. Never send a second reply
            # on a dead stream or repeat an action whose response was lost.
            self.close_connection = True

    def do_GET(self):
        if not self.allowed():
            return self.reply({}, 403)
        if self.path == "/state":
            try:
                state = self.server.session.state()
            except (OSError, ValueError, RuntimeError):
                return self.reply({"error": "Waiting for the local machine."}, 503)
            return self.reply(dict(state, voice=bool(self.server.voice), workspaceName=self.server.workspace,
                                   fixture=self.server.fixture))
        if self.path not in FILES:
            return self.reply({}, 404)
        file, mime = FILES[self.path]
        self.reply((ROOT/"client"/file).read_bytes(), mime=mime)

    def do_POST(self):
        if not self.allowed() or self.headers.get("Origin") != "http://"+self.server.host:
            return self.reply({}, 403)
        try:
            self.connection.settimeout(45)
            size = int(self.headers.get("Content-Length", 0))
            voice = self.path == "/voice" and self.server.voice
            if not 0 < size <= (990000 if voice else 8192):
                raise ValueError
            body = self.rfile.read(size)
            if voice:
                return self.reply({"text": self.server.voice.text(body)})
            if self.path != "/action" or self.headers.get_content_type() != "application/json":
                return self.reply({}, 404)
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError
            self.server.session.act(data)
            self.reply({"ok": True})
            if data["op"] == "shutdown":
                self.server.shutdown()
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, AttributeError,
                EOFError, wave.Error, OverflowError):
            self.reply({"error": "That action didn’t finish. Check the latest workspace before trying again."}, 400)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="Reflex 26 · no automatic provisioning")
    parser.add_argument("--image", type=Path, default=ROOT.parents[1]/".runs/v26"/ELF)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--workspace", default="main")
    target.add_argument("--fresh", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--fixture", action="store_true", help="Label an external scripted test service")
    parser.add_argument("--review-each", action="store_true",
                        help="Pause at the first proposed change in each message, without inferring completion")
    parser.add_argument("--voice-model", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="Load the pinned CPU GS1-0.8B model, no network")
    mode.add_argument("--model-port", type=int, help="Local numerical service port")
    mode.add_argument("--offline", action="store_true")
    parser.add_argument("--reason-port", type=int, help="Optional separate Qwen numerical port")
    parser.add_argument("--talk-port", type=int, help="Separate Qwen discussion port")
    args = parser.parse_args()
    if not shutil.which("qemu-system-x86_64") or not args.image.is_file():
        parser.error("Install QEMU and restore the v26 boot image first.")
    if (args.reason_port or args.talk_port) and not args.model_port:
        parser.error("Provide a numerical --model-port with the reasoning service.")
    with args.image.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != json.loads(META.read_text())["images"][ELF]["sha256"]:
            parser.error("The guest image does not match the v26 build.")
    if args.model_port and not os.getenv("REFLEX_LIVE_KEY"):
        parser.error("Set the shared service key first. No remote service was started.")
    primary = Scorer(args.model_port) if args.model_port else None
    conversation = Conversation(args.talk_port) if args.talk_port else None
    reasoning = Scorer(args.reason_port) if args.reason_port else None
    vault.HOME = Path.home()/".reflex-v26"
    workspace = "fresh-"+secrets.token_hex(4) if args.fresh else args.workspace
    with ExitStack() as stack:
        disk = stack.enter_context(vault.workspace(workspace))
        if args.local:
            from ..native_modality_v24.service import Server
            directory = ROOT.parents[1]/".runs/v26/gs1-08"
            if not (directory/"model.safetensors").is_file():
                parser.error("Restore the pinned 0.8B model as described in QUICKSTART.md.")
            os.environ["REFLEX_LIVE_KEY"] = secrets.token_hex(32)
            provider, _ = load_local(directory)
            stack.callback(provider.close)
            scorer = stack.enter_context(Server(provider, 0))
            threading.Thread(target=scorer.serve_forever, daemon=True).start()
            stack.callback(scorer.shutdown)
            primary = Scorer(scorer.server_address[1])
        guest = stack.enter_context(Machine(args.image, disk))
        session = Session(guest, primary, conversation, reasoning, review_each=args.review_each)
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.session = session
            server.fixture = args.fixture
            server.voice = Voice(args.voice_model) if args.voice_model else None
            server.workspace = workspace
            server.host = "127.0.0.1:"+str(server.server_port)
            url = "http://"+server.host+"/"
            print(f"Reflex 26 · {workspace} · {url}", flush=True)
            if primary:
                session.act({"op": "connect"})
            threading.Thread(target=session.background, daemon=True).start()
            if not args.no_open:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                session.act({"op": "shutdown"})


if __name__ == "__main__":
    main()
