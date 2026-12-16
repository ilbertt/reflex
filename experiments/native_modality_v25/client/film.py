"""Synthetic browser exercise only. All changes pass through normal controls."""
import argparse
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from playwright.sync_api import sync_playwright
from ...native_modality_v24.client.capture import action, microphone, replay
from ...native_modality_v24.service import Remote
from ..app import Handler, ThreadingHTTPServer, Voice
from ..session import Session
from ..wire import Machine


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def live(page, session, out, wav):
    """Stop at a failed objective. A model error is never repaired by test code."""
    pause = page.wait_for_timeout

    def click(selector, op):
        action(page, page.locator(selector), op)
        pause(400)

    def ask(message, interrupt=False):
        if message:
            page.locator('#request').fill('')
            page.locator('#request').press_sequentially(message, delay=20)
        pause(250)
        action(page, page.locator('#send'), 'ask')
        if interrupt:
            page.wait_for_function("() => !document.querySelector('#draft').hidden")
            pause(130)
            page.keyboard.press('Escape')
            page.wait_for_function("() => document.querySelector('#draft').hidden")
            pause(650)
            assert session.trace[-1].get('interrupt_ms') is not None
            return
        page.wait_for_function("""() => !document.querySelector('[data-op=confirm]').disabled ||
            document.querySelector('#status').textContent==='Error'""", timeout=90000)
        assert session.status == 'preview', session.error
        print('draft', session.view['columns'], session.view['functions'], flush=True)
        pause(850)

    def approve():
        click('[data-op=confirm]', 'confirm')

    def append(value):
        page.locator('#fields input').fill(str(value))
        pause(350)
        click('#add', 'append')

    def result():
        fn, = session.view['functions']
        return fn

    assert not session.view['columns']
    ask('Add a number field called Amount.')
    assert [c['name'] for c in session.view['columns']] == ['Amount']
    approve()
    append(1350)
    append(100)
    col = session.view['columns'][0]['id']
    if wav:
        speech = microphone(page, SimpleNamespace(out=out, voice=wav, select=col))
        write(out / 'speech.json', speech)
        ask(None)
    else:
        click(f'[data-column="{col}"]', 'select')
        ask('Show the total of this column.')
    assert result()['result'] == 1450
    approve()
    if session.view['selected']:
        click('#clear', 'select')
    fid = result()['id']
    click(f'[data-function="{fid}"]', 'select')
    ask('Double that result.', interrupt=True)
    assert result()['result'] == 1450
    before = result()
    ask('Keep this updated whenever I add a row.')
    assert result()['event'] == 1
    assert all(result()[k] == before[k] for k in ('id', 'tape', 'lowering', 'result'))
    approve()
    page.screenshot(path=out / 'installed.png')
    click('#connection', 'disconnect')
    assert not session.connected
    n = len(session.trace)
    append(730)
    assert result()['result'] == 2180
    pause(600)
    click('#undo-btn', 'undo')
    assert result()['result'] == 1450
    pause(600)
    append(-200)
    assert result()['result'] == 1250
    page.locator('#machine-menu summary').click()
    page.locator('[data-op=restart]').click()
    click('#proceed', 'restart')
    page.wait_for_function("() => document.body.dataset.busy==='false'")
    pause(850)
    assert result()['result'] == 1250 and result()['event'] == 1 and result()['id'] == fid
    append(310)
    assert result()['result'] == 1560 and len(session.trace) == n
    page.locator('#results summary').click()
    pause(1300)
    page.screenshot(path=out / 'restored.png')


def film(args):
    out = args.out
    out.mkdir(exist_ok=False)
    if args.workspace.exists():
        raise ValueError('Use a new synthetic disk')
    with sync_playwright() as pw, Machine(args.elf, args.workspace) as machine, \
            ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        server.host = '127.0.0.1:' + str(server.server_port)
        server.voice = Voice(args.model) if args.model else None
        if args.offline:
            s = Session(machine, None, 'replay', args.offline)
        else:
            s = Session(machine, Remote(args.port), 'live')
            s.act(dict(op='connect', revision=0))
        server.session = s
        s.voice = bool(server.voice)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        size = dict(width=1440, height=900)
        flags = ['--mute-audio']
        if args.wav:
            flags += ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
                      '--use-file-for-fake-audio-capture=' + str(args.wav.resolve(strict=True))]
        browser = pw.chromium.launch(args=flags)
        ctx = browser.new_context(record_video_dir=out, record_video_size=size, viewport=size)
        page = ctx.new_page()
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        try:
            page.goto('http://' + server.host + '/')
            page.wait_for_function("() => document.body.dataset.ready==='true'")
            page.wait_for_timeout(600)
            if args.offline:
                receipt = replay(page, SimpleNamespace(timeout=240, out=out, append=None))
                assert not s.connected
                write(out / 'offline.json', receipt)
            else:
                live(page, s, out, args.wav)
            assert not errors, errors
            write(out / 'final.json', s.view)
        finally:
            write(out / 'trace.json', s.trace)
            write(out / 'errors.json', errors)
            write(out / 'timings.json', page.evaluate('() => window.reflexTimings'))
            s.act(dict(op='shutdown'))
            ctx.close()
            page.video.path().rename(out / 'client.webm')
            browser.close()
            server.shutdown()
            thread.join(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('elf', type=Path)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('port', type=int, nargs='?')
    parser.add_argument('model', type=Path, nargs='?')
    parser.add_argument('wav', type=Path, nargs='?')
    parser.add_argument('--offline', type=Path)
    opts = parser.parse_args()
    if bool(opts.port) == bool(opts.offline) or bool(opts.wav) != bool(opts.model):
        parser.error('Supply PORT [VOICE_MODEL WAV] or --offline RECORDING')
    film(opts)
