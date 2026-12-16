"""Boat-only browser recording and UI checks against a real local Reflex service."""
import argparse
from datetime import date
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
import wave

from playwright.sync_api import sync_playwright


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def action(page, button, op):
    """Wait for the real browser action. Never post a model decision here."""
    with page.expect_response(lambda r: urlsplit(r.url).path == "/action" and
                              r.request.method == "POST", timeout=65000) as response:
        button.click()
    r = response.value
    require(r.request.post_data_json["op"] == op, "Unexpected client action")
    require(r.ok and r.json().get("ok"), f"Action rejected: {op}")


def replay(page, args):
    require(page.locator("#mode").inner_text().lower() == "replay", "Start a replay-mode service")
    require(page.locator("#empty").is_visible(), "Start with a blank disposable workspace")
    require(page.locator("#replay").is_enabled(), "Replay is not available")
    start = time.monotonic()
    action(page, page.locator("#replay"), "replay")
    # The replay may involve subprocess reboots and gaps between steps.
    # Require the actual server to leave replay and bring back a ready UI.
    page.wait_for_function(
        """() => document.body.dataset.replayed === 'true'
           && !document.querySelector('#add').disabled
           && document.querySelector('#add').offsetParent !== null
           && document.body.dataset.busy === 'false'""",
        timeout=args.timeout * 1000)
    page.wait_for_timeout(1200)
    page.screenshot(path=args.out / "restored.png")
    inputs = page.locator("#fields input")
    count = inputs.count()
    require(count > 0, "Restored workspace has no row inputs")
    values = args.append
    if values is None:
        sample = {"date":date.today().isoformat(), "text":"Sample", "number":"17"}
        values = [sample[inputs.nth(i).get_attribute("type")] for i in range(count)]
    require(isinstance(values, list) and len(values) == count, "One input value per column is required")
    before = page.locator("#rows tr").count()
    for i, value in enumerate(values):
        inputs.nth(i).fill(str(value))
        page.wait_for_timeout(350)
    action(page, page.locator("#add"), "append")
    page.wait_for_function("n => document.querySelectorAll('#rows tr').length === n", arg=before+1)
    page.wait_for_timeout(1300)
    page.screenshot(path=args.out / "appended.png")
    return dict(mode="recorded decisions, live guest append",
                rows_before=before, rows_after=before+1, inputs=count,
                elapsed_seconds=round(time.monotonic()-start, 3))


def microphone(page, args):
    """Exercise upload and local speech recognition on an explicitly supplied test file."""
    if args.select is not None:
        action(page, page.locator(f'[data-column="{args.select}"]'), "select")
        page.locator(f'[data-column="{args.select}"][aria-pressed=true]').wait_for()
    with wave.open(str(args.voice), "rb") as wav:
        duration = wav.getnframes()/wav.getframerate()
    require(.3 < duration < 18, "Use a 0.3 to 18 second PCM fixture with leading silence")
    mic = page.locator("#talk")
    require(mic.is_enabled(), "Voice requires a connected model and a secure loopback origin")
    page.mouse.move(**center(mic))
    page.mouse.down()
    page.wait_for_function("() => document.querySelector('#status').textContent === 'Listening'")
    page.wait_for_timeout(int(duration*1000)+250)
    with page.expect_response(lambda r: urlsplit(r.url).path == "/voice", timeout=35000) as response:
        page.mouse.up()
    r = response.value
    require(r.ok and r.json().get("text"), "No local transcription")
    page.wait_for_function("() => document.querySelector('#request').value.trim().length > 0")
    page.screenshot(path=args.out / "transcribed.png")
    # Never submit the dictated text automatically.
    return dict(mode="synthetic microphone, local draft only", seconds=duration,
                handle=args.select,transcript=r.json()['text'])


def center(locator):
    box = locator.bounding_box()
    require(box, "Microphone control is not visible")
    return dict(x=box["x"]+box["width"]/2, y=box["y"]+box["height"]/2)


def main(args):
    addr = urlsplit(args.url)
    require(addr.scheme == "http" and addr.hostname in ("localhost","127.0.0.1","::1")
            and addr.port and not addr.username and not addr.password and not addr.query
            and not addr.fragment and addr.path in ("","/"), "Use http://127.0.0.1:PORT/")
    args.out.mkdir(parents=True, exist_ok=False)
    opts = ["--mute-audio"]
    if args.voice:
        opts += ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                 "--use-file-for-fake-audio-capture="+str(args.voice.resolve(strict=True))]
    size = {"width":1440,"height":900}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=opts, executable_path=args.chromium)
        context = browser.new_context(record_video_dir=args.out, record_video_size=size, viewport=size)
        context.route("**/*", lambda route: route.continue_() if
                      urlsplit(route.request.url)[:2] == addr[:2] else route.abort())
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(type(error).__name__))
        try:
            page.goto(args.url)
            page.wait_for_function("() => document.body.dataset.ready === 'true'", timeout=60000)
            page.wait_for_timeout(850)
            page.screenshot(path=args.out / "initial.png")
            if args.voice:
                result = microphone(page, args)
            elif args.private:
                require(page.locator("#mode").inner_text().lower() == "private", "Private mode required")
                require("5 of 5" in page.locator("#hint").inner_text(), "Start with five requests remaining")
                require(page.locator("#request").is_editable(), "Request input unavailable")
                result = dict(mode="private input ready, no request submitted")
            else:
                result = replay(page, args)
            require(not errors, f"Browser errors {errors}")
            result["video"] = "client.webm"
            (args.out/"result.json").write_text(json.dumps(result, indent=2)+"\n")
            print(result, flush=True)
        finally:
            context.close()
            page.video.path().rename(args.out/"client.webm")
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("out", type=Path, help="new recording directory")
    parser.add_argument("--chromium", help="optional system Chromium path")
    parser.add_argument("--timeout", type=int, default=240, help="replay time limit in seconds")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--append", type=json.loads, help="JSON array of values for a manual row after replay")
    group.add_argument("--private", action="store_true", help="check the input counter without submitting")
    group.add_argument("--voice", type=Path, help="exercise a synthetic PCM microphone fixture, no submit")
    parser.add_argument("--select", type=int, help="column handle to select before synthetic speech")
    main(parser.parse_args())
