"""Development recording only. The browser drives human controls on the real guest."""
from pathlib import Path
import json
import sys
import threading
import time
from types import SimpleNamespace
from playwright.sync_api import sync_playwright
from ..app import Handler,ThreadingHTTPServer,Voice
from ..session import Session
from ..service import Remote
from ..wire import Machine
from ..evaluate import write
from .capture import action,microphone


def film(elf,workspace,out,port,model,wav):
    out.mkdir()
    with sync_playwright() as pw, Machine(elf,workspace) as m:
        with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
            server.host='127.0.0.1:'+str(server.server_port)
            server.voice=Voice(model)
            s=server.session=Session(m,Remote(int(port)),'live')
            s.act(dict(op='connect',revision=0))
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            size=dict(width=1440,height=900)
            browser=pw.chromium.launch(args=['--mute-audio','--use-fake-device-for-media-stream',
                '--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+str(Path(wav).resolve())])
            ctx=browser.new_context(record_video_dir=out,record_video_size=size,viewport=size)
            page=ctx.new_page()
            def pause(n=600):
                page.wait_for_timeout(n)
            def click(selector,op):
                action(page,page.locator(selector),op)
                pause(400)
            def ask(message,interrupt=False):
                if message:
                    page.locator('#request').fill('')
                    page.locator('#request').press_sequentially(message,delay=21)
                pause(350)
                click('#send','ask')
                if interrupt:
                    page.keyboard.press('Escape')
                    page.wait_for_function("() => !document.querySelector('#draft').offsetParent")
                    pause(700)
                    assert s.trace[-1].get('interrupt_ms') is not None
                    return
                page.wait_for_function("""() => !document.querySelector('[data-op=confirm]').disabled ||
                    document.querySelector('#status').textContent==='Error'""",timeout=90000)
                assert s.status=='preview',s.error
                print('draft',s.view['title'],s.view['result'],s.view['program'],s.view['event'],flush=True)
            def approve():
                pause(1000)
                click('[data-op=confirm]','confirm')
            def append(values):
                inputs=page.locator('#fields input')
                assert inputs.count()==len(values)
                for j,v in enumerate(values):
                    inputs.nth(j).fill(str(v))
                    pause(160)
                click('#add','append')
                pause()
            def restart():
                page.locator('#machine-menu summary').click()
                page.locator('[data-op=restart]').click()
                click('#proceed','restart')
                page.wait_for_function("() => document.body.dataset.busy==='false'")
                pause(900)
            try:
                page.goto('http://'+server.host+'/')
                page.wait_for_function("() => document.body.dataset.ready==='true'")
                pause()
                restart()
                assert not s.view['columns']
                ask('Name my workspace Expenses.')
                assert s.view['title']=='Expenses'
                approve()
                ask('Add a Date field for dates, Description for text, Amount for numbers and Category for text.')
                assert [c['name'] for c in s.view['columns']]==['Date','Description','Amount','Category']
                approve()
                append(['2026-11-18','Travel',100,'Work'])
                append(['2026-12-01','Hotel',1350,'Work'])
                handle=s.view['columns'][2]['id']
                microphone(page,SimpleNamespace(out=out,voice=Path(wav),select=handle))
                transcript=page.locator('#request').input_value()
                print('speech',transcript,flush=True)
                write(out/'speech.json',dict(text=transcript,handle=handle))
                assert 'total' in transcript.lower()
                ask(None)
                assert s.view['result']==1450
                approve()
                ask('Instead double the first amount.',True)
                assert s.view['result']==1450
                ask('Make the result red when it is greater than 2,000.')
                assert s.view['cmp']==14 and s.view['threshold']==2000
                approve()
                ask('Always update it whenever a new record arrives.')
                assert s.view['event']==1 and s.view['result']==1450
                approve()
                click('#connection','disconnect')
                assert not s.connected
                before=len(s.trace)
                append(['2026-12-04','Desk',730,'Office'])
                assert s.view['result']==2180 and s.view['red']
                page.screenshot(path=out/'installed.png')
                restart()
                assert s.view['result']==2180 and s.view['red']
                append(['2026-12-06','Refund',-200,'Credit'])
                assert s.view['result']==1980 and not s.view['red'] and len(s.trace)==before
                page.locator('#program-panel summary').click()
                pause(1800)
                page.screenshot(path=out/'restored.png')
                write(out/'final.json',s.view)
            finally:
                write(out/'trace.json',s.trace)
                s.act(dict(op='shutdown'))
                ctx.close()
                page.video.path().rename(out/'client.webm')
                browser.close()
                server.shutdown()
                thread.join(3)


if __name__=='__main__':
    film(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),*sys.argv[4:])
