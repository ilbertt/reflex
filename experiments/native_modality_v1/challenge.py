"""Fresh natural-language requests with new operand combinations, sizes, inputs or dynamics."""
from pathlib import Path
import json

from corpus import CONTRACT, recipe, compile_verify

def tasks():
    # Prompts written separately from the training generator. Held back from all updates.
    examples=[
        ('diff_mask','Show the low eight bits of B minus the currently pressed keys in the top-left pixel.',
         dict(family='word_calculator',op='sub',tr='low_byte',left='B',right='keys'),
         ['mov eax,[rbp+4]','sub eax,r13d','and eax,255','mov [r15],eax']),
        ('clock_bits','Make a diagnostic that displays bits 3 through 7 of (B XOR the tick clock) in pixel (0,0).',
         dict(family='word_calculator',op='xor',tr='bits',left='B',right='tick'),
         ['mov eax,[rbp+4]','xor eax,r12d','shr eax,3','and eax,31','mov [r15],eax']),
        ('half_time','Multiply the pressed-key mask by the current ticks, truncate to a word, then display the unsigned half of that word at the upper left.',
         dict(family='word_calculator',op='imul',tr='half',left='keys',right='tick'),
         ['mov eax,r13d','imul eax,r12d','shr eax,1','mov [r15],eax']),
        ('right_edge','Count rising edges of Right. Keep the counter at arena byte 16 and the last masked Right value at byte 20. Show the count in pixel (0,0).',
         dict(family='event_counter',edge='press',op='up',mask=2),
         ['mov eax,[rbp+16]','mov ecx,r13d','and ecx,2','test ecx,ecx','jz done','cmp dword [rbp+20],0','jne done','inc eax','done:','mov [rbp+20],ecx','mov [rbp+16],eax','mov [r15],eax']),
        ('five_odd','At byte 32 in the arena there are five unsigned samples. Show the sum of the odd ones in the first pixel.',
         dict(family='sample_reducer',pred='odd',reduce='sum',n=5),
         ['xor eax,eax','xor ecx,ecx','loop:','mov edx,[rbp+rcx*4+32]','test edx,1','jz next','add eax,edx','next:','inc ecx','cmp ecx,5','jb loop','mov [r15],eax']),
        ('rail_four','Animate a particle at y=0 on a 32-pixel ring. Each frame erase its old pixel, add four to its signed velocity, move that many pixels with wraparound and draw white. Keep position and velocity at arena offsets 16 and 20.',
         dict(family='rail_simulation',law='gravity',boundary='wrap',stride=4),
         ['mov eax,[rbp+16]','mov ecx,[rbp+20]','mov dword [r15+rax*4],0','add ecx,4','add eax,ecx','and eax,31','mov [rbp+16],eax','mov [rbp+20],ecx','mov dword [r15+rax*4],0xffffff']),
    ]
    for name,prompt,spec,insns in examples:
        spec=spec.copy()
        family=spec.pop('family')
        r=recipe(family,'handwritten',name,spec,prompt,insns)
        r.update(id='challenge.'+name,template='challenge.'+name,split='test')
        yield r

def main():
    directory=Path(__file__).resolve().parent/'dataset'
    corpus=[json.loads(line) for line in (directory/'verified.jsonl').read_text().splitlines()]
    saved=[]
    for row in tasks():
        verified,error=compile_verify(row)
        if error:
            raise RuntimeError(error)
        if any(verified['code_sha256']==r['code_sha256'] for r in corpus):
            raise ValueError(f'challenge already exists: {row["id"]}')
        verified['provenance']='handwritten challenge, excluded from training and selection'
        saved.append(verified)
    (directory/'challenge.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in saved))
if __name__=='__main__':
    main()
