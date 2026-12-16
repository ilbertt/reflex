"""One conversation, one bounded guest transaction and human admission."""
import json
from pathlib import Path
import secrets
import threading
import time

from .controller import Controller
from .wire import row_words,describe,delta,Refused


def ms(start):
    return round((time.monotonic_ns()-start)/1e6,3)


class Session:
    def __init__(self,machine,provider=None,mode='offline',archive=None):
        self.machine=machine
        self.provider=provider
        self.mode=mode
        self.archive=archive
        self.guard=threading.RLock()
        self.connected=False
        self.cancelled=threading.Event()
        self.worker=None
        self.point=None
        self.steps=[]
        self.messages=[]
        self.error=''
        self.status='disconnected'
        self.remaining=5
        self.trace=[]
        self.view=machine.state()
        self.last_sync=0.
        self.handles=None
        self.private_path=None
        if self.view['tx']:
            self._abort()

    def note(self,role,text):
        self.messages.append(dict(role=role,text=text))
        self.messages=self.messages[-40:]

    def _abort(self):
        if self.view['tx']:
            self.view=self.machine.request([3,self.view['revision'],self.view['tx']])

    def state(self):
        with self.guard:
            if time.monotonic()-self.last_sync>.5 and self.status!='booting':
                self.view=self.machine.state()
                self.last_sync=time.monotonic()
            return dict(self.view,mode=self.mode,status=self.status,connected=self.connected,
                        remaining=self.remaining,steps=self.steps[:],messages=self.messages[:],
                        error=self.error,point=self.point)

    def interrupted(self):
        return self.cancelled.is_set()

    def _stop(self):
        start=time.monotonic_ns()
        self.cancelled.set()
        if self.provider is not None and (not self.connected or self.status in ('thinking','executing')):
            self.provider.cancel()
        self._abort()
        self.status='idle' if self.connected else 'disconnected'
        return ms(start)

    def _write(self,row):
        self.view=self.machine.request([row[0],self.view['revision'],0,*row[1:]])

    def _execute(self,item,signal,base,tx,start):
        def notify(data):
            if signal.is_set():
                raise InterruptedError()
            item.setdefault('first_model_ms',ms(start))
            item['decisions'].append(data)
        def stage(row,label):
            with self.guard:
                if signal.is_set() or self.view['tx']!=tx:
                    raise InterruptedError()
                before=self.view
                seq=len(item['actions'])
                sent=[row[0]+256*seq,base,tx,*row[1:]]
                stamp=time.monotonic_ns()
                try:
                    self.view=self.machine.request(sent)
                except Refused as e:
                    item['refused']=dict(row=row,status=e.status)
                    raise
                item['actions'].append(row)
                item['ack_ms'].append(ms(stamp))
                item['changes'].append(sorted(delta(describe(before),describe(self.view))))
                self.steps.append(label)
                item.setdefault('first_visible_ms',ms(start))
                self.status='executing'
                return self.view
        try:
            Controller(self.provider).turn(item['request'],item['before'],item['history'],
                item['point'],stage,signal,notify,self.handles)
            with self.guard:
                if signal.is_set() or self.view['tx']!=tx:
                    return
                if not item['actions']:
                    raise ValueError('No changes were proposed.')
                self.status='preview'
                item['preview']=self.view
                item['complete_ms']=ms(start)
                self.note('assistant','Preview ready. Confirm to save this revision, or interrupt to discard it.')
        except Exception as e:
            with self.guard:
                if signal.is_set() or self.cancelled is not signal:
                    return
                item['error']=str(e)[:256]
                item['complete_ms']=ms(start)
                self._abort()
                self.status='error'
                self.error=item['error']
                self.note('assistant','No changes saved. '+self.error)

    def ask(self,text):
        if not self.connected:
            raise ValueError('Connect a score service first.')
        if self.mode=='private' and not self.remaining:
            raise ValueError('All five private requests were used.')
        if not isinstance(text,str) or not text.strip() or len(text)>640:
            raise ValueError('Requests must be 1–640 characters.')
        self._stop()
        start=time.monotonic_ns()
        self.steps=[]
        self.error=''
        before=self.view
        base=before['revision']
        tx=secrets.randbelow(2**30)+1
        self.view=self.machine.request([1,base,tx])
        item=dict(request=text,point=self.point,history=self.messages[-4:],before=before,
                  actions=[],decisions=[],ack_ms=[],changes=[],tx=tx)
        self.point=None
        self.trace.append(item)
        self.trace=self.trace[-100:]
        self.note('user',text)
        if self.mode=='private':
            self.remaining-=1
        self.status='thinking'
        self.cancelled=threading.Event()
        item['acknowledgment_ms']=ms(start)
        self.worker=threading.Thread(target=self._execute,args=(item,self.cancelled,base,tx,start),daemon=True)
        self.worker.start()

    def act(self,body):
        with self.guard:
            op=body['op']
            if op not in ('cancel','shutdown') and body.get('revision')!=self.view['revision']:
                raise ValueError('The workspace changed. Review it before retrying.')
            if op=='cancel':
                if body.get('tx',self.view['tx'])!=self.view['tx'] and self.status!='replaying':
                    raise ValueError('Stale cancellation')
                elapsed=self._stop()
                if self.trace:
                    self.trace[-1]['interrupt_ms']=elapsed
                self.note('system','Interrupted. Previous revision retained.')
                self.error=''
                return
            if op=='disconnect' or op=='shutdown':
                self.connected=False
                self._stop()
                self.note('system','Intelligence disconnected. Installed work continues.')
                return
            if op=='connect':
                if not self.provider:
                    raise ValueError('Start with an explicitly configured SSH-forwarded score service.')
                self._stop()
                self.provider.connect()
                self.connected=True
                self.status='idle'
                self.error=''
                return
            if op=='ask':
                self.ask(body['text'])
                return
            if op=='confirm':
                if self.status!='preview' or self.view['tx']!=body.get('tx'):
                    raise ValueError('No matching preview')
                self.view=self.machine.request([2,self.view['revision'],self.view['tx']])
                self.trace[-1]['committed']=self.view
                self.status='idle'
                self.note('system',f"Saved revision {self.view['revision']}.")
                return
            if op=='replay':
                if self.mode!='replay' or self.connected or self.view['revision'] or not self.archive:
                    raise ValueError('Replay needs an empty offline replay workspace.')
                self._stop()
                self.cancelled=threading.Event()
                self.status='replaying'
                self.worker=threading.Thread(target=self._play,args=(self.cancelled,),daemon=True)
                self.worker.start()
                return
            if op=='restart':
                self._stop()
                self.status='booting'
                self.view=self.machine.restart()
                self.note('system','Cold boot complete. Restored from the guest disk.')
            elif op in ('select','point','undo','append','invoke'):
                self._stop()
                if op=='point':
                    point=body['position']
                    if type(point) is not int or point not in (0,1,2):
                        raise ValueError('Unknown position')
                    self.point=point
                elif op=='select':
                    self._write([5,*body['ids']])
                elif op=='undo':
                    self._write([4])
                elif op=='append':
                    self._write([6,*row_words(self.view,body['values'])])
                else:
                    self._write([7])
            else:
                raise ValueError('Unsupported action')
            self.status='idle' if self.connected else 'disconnected'
            self.error=''

    def _play(self,signal):
        try:
            entries=json.loads(Path(self.archive).read_bytes())
            for event in entries:
                if signal.wait(.45):
                    return
                with self.guard:
                    if signal.is_set():
                        return
                    if 'month' in event:
                        self._write([8,event['month']])
                        continue
                    if 'request' in event:
                        self.note('user',event['request'])
                        self.steps=[]
                        tx=secrets.randbelow(2**30)+1
                        rev=self.view['revision']
                        self.view=self.machine.request([1,rev,tx])
                    elif 'append' in event:
                        self._write([6,*row_words(self.view,event['append'])])
                        continue
                    elif 'select' in event:
                        self._write([5,*event['select']])
                        continue
                    elif 'invoke' in event:
                        self._write([7])
                        continue
                    elif 'restart' in event:
                        self.note('system','Restarting the machine from its saved disk.')
                        self.view=self.machine.restart()
                        continue
                    elif 'disconnect' in event:
                        self.note('system','Recorded disconnect. Further events run entirely in Reflex.')
                        continue
                    else:
                        raise ValueError('Unexpected replay entry')
                for i,row in enumerate(event['actions']):
                    if signal.wait(.32):
                        return
                    with self.guard:
                        if signal.is_set():
                            return
                        if row[0] not in range(10,19):
                            raise ValueError('Unexpected replay opcode')
                        self.view=self.machine.request([row[0]+256*i,rev,tx,*row[1:]])
                        self.steps.append('Recorded numerical action '+str(row[:3]))
                if signal.wait(.65):
                    return
                with self.guard:
                    if signal.is_set():
                        return
                    abort=event.get('abort',False)
                    self.view=self.machine.request([3 if abort else 2,rev,tx])
                    self.note('system','Interrupted. Draft discarded.' if abort else 'Recorded confirmation applied.')
            with self.guard:
                if not signal.is_set():
                    self.status='disconnected'
                    self.note('system','Replay complete. Add your own row to the running application.')
        except Exception as e:
            with self.guard:
                if signal.is_set():
                    return
                self._abort()
                self.error=str(e)
                self.status='error'
