"""Rebuild paired artifacts, test behavior, and benchmark both instruction paths."""
import argparse
import hashlib
import json
import platform
import re
import shutil
import statistics
import struct
import subprocess
import time
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer
from convert import convert
from frame import FrameFault, run_frame
from reference import assemble_measured, REVISION
import wire

ROOT = Path(__file__).resolve().parent
TAPES = {'idle': (0,) * 8, 'active': (2, 2, 16, 4, 0, 1, 8, 2)}
REQUESTS = {
    'flappy_bird': 'Fly a bird through moving pipes. Action makes the bird flap.',
    'snake': 'Steer a snake toward food with the arrow keys.',
    'arkanoid': 'Break bricks with a bouncing ball and steer the paddle left and right.',
    'mandelbrot': 'Draw a Mandelbrot fractal that the arrow keys can pan.',
    'falling_sand': 'Move a sand brush with the arrow keys and deposit falling grains with Action.',
}
FAMILIES = {'paddle':'arkanoid', 'flappy':'flappy_bird', 'lamp':'lamp', 'meter':'meter'}
# Four distinct hand-authored regression programs. Each has an independent pixel/state oracle.
SYNTH = {
    'lamp': ('Fill the screen in red while idle, blue while Action is down.', '''
mov edx,0xff0000
test r13d,16
jz paint
mov edx,0xff
paint:
xor ecx,ecx
fill:
mov [r15+rcx*4],edx
inc ecx
cmp ecx,19200
jb fill
xor eax,eax
jmp exit
'''),
    'clock': ('Display the millisecond clock as eight binary lamps along the top row.', '''
xor ecx,ecx
mov ebx,r12d
bit:
mov eax,ebx
and eax,1
neg eax
and eax,16777215
mov [r15+rcx*4],eax
shr ebx,1
inc ecx
cmp ecx,8
jb bit
xor eax,eax
jmp exit
'''),
    'cursor': ('Move a green cursor right on a circular 16-pixel strip when Right is held.', '''
mov rbp,0x10100000
mov ecx,[rbp]
mov dword [r15+rcx*4],0
test r13d,2
jz draw
inc ecx
and ecx,15
mov [rbp],ecx
draw:
mov dword [r15+rcx*4],0xff00
xor eax,eax
jmp exit
'''),
    'parity': ('Toggle a magenta indicator on a rising edge of Action, retaining its state between frames.', '''
mov rbp,0x10100000
mov ecx,r13d
and ecx,16
test ecx,ecx
jz save
cmp dword [rbp+4],0
jne save
xor dword [rbp],0xff00ff
save:
mov [rbp+4],ecx
mov edx,[rbp]
mov [r15],edx
xor eax,eax
jmp exit
'''),
}

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')

def digest(b):
    return hashlib.sha256(b).hexdigest()

def px(frame,x,y):
    return struct.unpack_from('<I', frame.pixels, 4*(160*y+x))[0] & 0xffffff

def word(frame, offset):
    return struct.unpack_from('<i', frame.state, offset)[0]

def oracle(kind, frames, keys):
    """Apply task-specific predicates; None means no sufficiently specific behavioral oracle."""
    last = frames[-1]
    if kind == 'lamp':
        return all(f.pixels == struct.pack('<I', 255 if k & 16 else 0xff0000)*19200
                   for f,k in zip(frames,keys))
    if kind == 'meter':
        count = 0
        for f,k in zip(frames,keys):
            count = min(160, count + bool(k & 2))
            if f.pixels != (bytes.fromhex('ffffff00') * count + bytes(4*(160-count)))*120:
                return False
        return True
    if kind == 'clock':
        return all(px(f,i,0) == (0xffffff if (n*1000//60) >> i & 1 else 0)
                   for n,f in enumerate(frames) for i in range(8))
    if kind == 'cursor':
        x = 0
        for f,k in zip(frames,keys):
            x = (x + bool(k & 2)) % 16
            if word(f,0)!=x or f.pixels.count(bytes.fromhex('00ff0000')) != 1 or px(f,x,0)!=0xff00:
                return False
        return True
    if kind == 'parity':
        prev = color = 0
        for f,k in zip(frames,keys):
            if k & 16 and not prev:
                color ^= 0xff00ff
            prev = k & 16
            if px(f,0,0) != color:
                return False
        return True
    if kind == 'arkanoid':
        x = 68
        for f,k in zip(frames,keys):
            x = min(134, max(2, x + 3*(bool(k&2)-bool(k&1))))
            if word(f,4)!=x or px(f,x,108)!=0x33eeff or px(f,word(f,8)>>8,word(f,12)>>8)!=0xffffff:
                return False
        return word(last,12) < word(frames[0],12)
    if kind == 'snake':
        for f in frames:
            head = word(f,64+4*word(f,4))
            if px(f,4*(head&255),4*(head>>8))!=0xaaff44 or px(f,4*word(f,28),4*word(f,32))!=0xff4433:
                return False
        return word(last,4) == 5 and word(last,8) == 2
    if kind == 'falling_sand':
        x,y,n = 40,10,3
        for f,k in zip(frames,keys):
            x += bool(k&2)-bool(k&1)
            y += bool(k&8)-bool(k&4)
            n += bool(k&16)
            grains = memoryview(f.state)[64:64+4800*4].cast('I')
            if px(f,2*x,2*y)!=0xffffff or sum(bool(v) for v in grains)!=n:
                return False
        return True
    if kind == 'flappy_bird':
        h,v,gate,prev = 13312,0,29184,0
        for f,k in zip(frames,keys):
            flap = k & 20
            if flap and not prev:
                v = -535
            v = min(530, v+(10 if flap else 23))
            h += v
            gate -= 272
            if (word(f,4),word(f,8),word(f,12)) != (h,v,gate) or px(f,36,(h>>8)+2)!=0xffd64f:
                return False
            prev = flap
        return True
    if kind == 'mandelbrot':
        x,y = -2048,-1200
        for f,k in zip(frames,keys):
            x += 40*(bool(k&2)-bool(k&1))
            y += 40*(bool(k&8)-bool(k&4))
            if (word(f,4),word(f,8)) != (x,y) or len(set(memoryview(f.pixels).cast('I')))<10:
                return False
        return px(last,100,60)==0
    return None

def trajectory(code, keys):
    frames, durations = [], []
    for n,key in enumerate(keys):
        prev = frames[-1] if frames else None
        start = time.perf_counter_ns()
        f = run_frame(code, prev.state if prev else bytes(65536), n*1000//60, key,
                      prev.pixels if prev else None, stack=prev.stack if prev else None)
        durations.append(time.perf_counter_ns()-start)
        frames.append(f)
        if f.status:
            break
    return frames,durations

def cases(generations, out):
    for p in sorted((ROOT/'reference/apps160').glob('*.uasm')):
        yield p.stem,p.stem,'upstream',REQUESTS[p.stem],p.read_text(),None
    for name,(prompt,src) in SYNTH.items():
        yield 'synthetic_'+name,name,'synthetic',prompt,src.strip()+'\n',None
    for p in sorted(generations.glob('*.json')):
        g = json.loads(p.read_text())
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', g['id']) or p.stem != g['id']:
            raise ValueError(f'invalid generation record identifier in {p}')
        record = Path('results/generations') / p.name
        saved = out / record
        if p.resolve() != saved.resolve():
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, saved)
        yield 'generated_'+g['id'], FAMILIES.get(g['id'],g['id']), 'model',g['request'],g.get('source',''),str(record)

def evaluate(item,tokenizer,encoder,out):
    ident,family,origin,request,src,generation = item
    app = out/'artifacts'/ident
    app.mkdir(parents=True,exist_ok=True)
    (app/'source.uasm').write_text(src)
    row = dict(id=ident,family=family,origin=origin,request=request,generation=generation,
               source_tokens=len(tokenizer.encode(src,add_special_tokens=False).ids),
               source_bytes=len(src.encode()),source_sha256=digest(src.encode()),
               assembly_ok=False,execution_ok=False,functional_pass=None,binary_equivalent=False)
    reference = compiled = None
    try:
        # Measure a warm host, fresh assembler guest per call.
        samples = [assemble_measured(src) for _ in range(3)]
        ref = samples[-1]
        reference = ref.code
        (app/'upstream.bin').write_bytes(reference)
        row.update(assembly_ok=True,reference_bytes=len(reference),reference_instructions=ref.instructions,
                   uasm_setup_ns=statistics.median(s.guest_setup_ns for s in samples),
                   uasm_parse_encode_link_ns=statistics.median(s.parse_encode_relocate_ns for s in samples))
    except (ValueError,UnicodeError) as e:
        row['assembly_error'] = str(e)
    try:
        start=time.perf_counter_ns()
        stream = convert(src)
        row['offline_conversion_ns']=time.perf_counter_ns()-start
        (app/'program.rabi').write_bytes(stream)
        times=[]
        for _ in range(7):
            start=time.perf_counter_ns()
            p=subprocess.run([encoder,app/'program.rabi',app/'program.bin'],capture_output=True,check=True,text=True)
            wall=time.perf_counter_ns()-start
            vals={k:int(v) for k,v in (field.split('=') for field in p.stdout.split())}
            times.append((wall,vals['decode_encode_ns'],vals['link_ns'],vals['decode_ns'],vals['encode_ns']))
        compiled=(app/'program.bin').read_bytes()
        row.update(abi_bytes=len(stream), symbols=len(wire.symbols(stream)), executable_bytes=len(compiled),
                   abi_commands=vals['instructions']+vals['blocks']+1,blocks=vals['blocks'],
                   instructions=vals['instructions'],encoder_process_ns=statistics.median(v[0] for v in times),
                   abi_decode_encode_ns=statistics.median(v[1] for v in times),abi_link_ns=statistics.median(v[2] for v in times),
                   abi_decode_ns=statistics.median(v[3] for v in times),abi_encode_ns=statistics.median(v[4] for v in times),
                   binary_equivalent=reference is not None and compiled==reference+b'\x0f\x0b')
    except (ValueError,subprocess.CalledProcessError) as e:
        row['abi_error']=e.stderr.strip() if isinstance(e,subprocess.CalledProcessError) else str(e)
    check_family = family
    if origin=='model' and family not in ('lamp','meter'):
        # Known-layout golden oracles may be used only for exactly the same implementation.
        known = out/'artifacts'/family/'upstream.bin'
        if reference is None or not known.exists() or known.read_bytes()!=reference:
            check_family=None
    for label,code in [('original',reference),('abi',compiled)]:
        if code is None:
            continue
        tests={}
        for tape,keys in TAPES.items():
            try:
                frames,times=trajectory(code,keys)
                f=frames[-1]
                tests[tape]=dict(frames=len(frames),terminal_status=f.status,arena_sha256=digest(f.state),
                                 framebuffer_sha256=digest(f.pixels),frame_hashes=[digest(v.pixels) for v in frames],
                                 frame_statuses=[v.status for v in frames],
                                 first_frame_ns=times[0],median_frame_ns=statistics.median(times),
                                 oracle=oracle(check_family,frames,keys) if len(frames)==len(keys) else False)
                if tape=='active':
                    image=Image.frombytes('RGB',(160,120),f.pixels,'raw','BGRX')
                    image.save(app/(label+'.png'))
            except FrameFault as e:
                tests[tape]={'fault':str(e)}
        row[label]=tests
    runs=row.get('original',{})
    row['execution_ok']=bool(runs) and all(t.get('frames')==8 for t in runs.values())
    if row['execution_ok']:
        row['input_reactive']=runs['idle']['frame_hashes']!=runs['active']['frame_hashes']
        predicates=[t['oracle'] for t in runs.values()]
        row['functional_pass']=all(predicates) if None not in predicates else None
    elif reference is not None or origin=='model':
        row['functional_pass']=False
    if 'abi' in row and 'original' in row:
        row['frame_equivalent']=all('framebuffer_sha256' in a and all(a[k]==row['abi'][t].get(k)
             for k in ('arena_sha256','framebuffer_sha256','frame_statuses')) for t,a in runs.items())
    dump(app/'verification.json',row)
    print(ident,row['assembly_ok'],row['execution_ok'],row['functional_pass'],row.get('frame_equivalent'),flush=True)
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,default=ROOT/'target/release/reflex-encode')
    parser.add_argument('--generations',type=Path,default=ROOT/'results/generations')
    parser.add_argument('--out',type=Path,default=ROOT)
    args=parser.parse_args()
    tok=Tokenizer.from_file(str(args.tokenizer))
    rows=[evaluate(v,tok,args.encoder,args.out) for v in cases(args.generations,args.out)]
    cohort=[json.loads(path.read_text()) for path in sorted(args.generations.glob('*.json'))]
    tokens=sum(g.get('completion_tokens',0) for g in cohort)
    elapsed=sum(g.get('generate_s',0) for g in cohort)
    generated=[r for r in rows if r['origin']=='model']
    goldens=[r for r in rows if r['origin']=='upstream']
    generation_summary=dict(attempts=len(cohort),assembly_ok=sum(r['assembly_ok'] for r in generated),
        execution_ok=sum(r['execution_ok'] for r in generated),functional_pass=sum(r['functional_pass'] is True for r in generated),
        tokens=tokens,generation_s=elapsed,tokens_per_s=tokens/elapsed if elapsed else None,
        output_limit_hits=sum(g.get('completion_tokens')==g['max_tokens'] for g in cohort))
    dump(args.out/'results/metrics.json',dict(schema_version=1,platform=platform.platform(),cpu=platform.machine(),
         generation_summary=generation_summary,golden_representation_totals={key:sum(r[key] for r in goldens)
             for key in ('source_tokens','symbols','abi_commands','source_bytes','abi_bytes','executable_bytes')},
         backend='Unicorn 2.1.4 x86-64 emulation', upstream_revision=REVISION, tape_keys=TAPES,
         repetitions=dict(assembler=3,encoder=7,frames_per_tape=8),apps=rows))
if __name__=='__main__':
    main()
