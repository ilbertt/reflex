"""Warm single-request latency from natural-language input to a linked image. No batching."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from evaluate import read_corpus,panel
from corpus import verify
from native_path import metrics_link,load_bridge
from reference import assemble_measured

def main():
    from modeling import load_for_inference
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',required=True)
    p.add_argument('--adapters',type=Path,required=True)
    p.add_argument('--corpus',default='dataset/verified.jsonl')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cohort=panel(read_corpus(args.corpus),'test',8)
    load_bridge()
    with args.out.open('x') as out:
        for arm in ['assembly','native']:
            engine=load_for_inference(args.backbone,args.adapters/(arm+'.safetensors'),arm)
            engine.generate(['Draw one white pixel.'],8,constrained=True)
            for row in cohort:
                started=time.perf_counter_ns()
                g,=engine.generate([row['prompt']],256,constrained=True)
                generated=time.perf_counter_ns()
                rec=dict(id=row['id'],arm=arm,prompt=row['prompt'],**g)
                try:
                    if arm=='native':
                        code,rec['link']=metrics_link(g['ids'])
                    else:
                        a=assemble_measured(g['source'])
                        code=a.code
                        rec['link']=dict(parse_encode_link_ns=a.parse_encode_relocate_ns,guest_setup_ns=a.guest_setup_ns)
                    if not code:
                        raise ValueError('empty application')
                    ready=time.perf_counter_ns()
                    rec.update(image_bytes=len(code),prompt_to_executable_ns=ready-started,
                               construction_wall_ns=ready-generated,code_sha256=hashlib.sha256(code).hexdigest(),
                               **verify(row,code))
                except ValueError as exc:
                    rec.update(functional_pass=False,error=str(exc),prompt_to_executable_ns=None)
                rec['generation_wall_ns']=generated-started
                out.write(json.dumps(rec,separators=(',',':'))+'\n')
                out.flush()
            del engine
if __name__=='__main__':
    main()
