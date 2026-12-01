"""Exercise the actual trained program adapter with common text/tool interfaces disabled."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

def main():
    from corpus import verify
    import convert as offline_converter
    import reference
    from modeling import load_for_inference
    from native_path import load_bridge,link,wire
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backbone',required=True)
    p.add_argument('--adapter',default='adapters/native.safetensors')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    sample=next(json.loads(l) for l in (root/'dataset/verified.jsonl').read_text().splitlines()
                if json.loads(l)['id']=='math_tile.diagonal.threshold.A')
    engine=load_for_inference(a.backbone,a.adapter,'native')
    load_bridge()
    engine.generate(['Initialize the display.'],1)
    def denied(*unused,**kwargs):
        raise AssertionError('forbidden text or tool path used')
    disabled=[]
    with ExitStack() as stack:
        for obj,key in [(engine.tokenizer,'decode'),(engine.tokenizer,'batch_decode'),(offline_converter,'convert'),
                        (reference,'assemble'),(reference,'assemble_measured'),(json,'loads'),(json,'dumps'),
                        (json,'load'),(json,'dump'),(subprocess,'Popen'),(os,'system')]:
            stack.enter_context(patch.object(obj,key,denied))
            disabled.append(key)
        generated,=engine.generate([sample['prompt']],256,constrained=True)
        words=generated['ids']
        if generated['stop_reason']!='commit' or 'source' in generated or not all(type(w) is int for w in words):
            raise ValueError('incomplete or nonnumerical response')
        code=link(words)
    observed=verify(sample,code)
    if not observed['functional_pass']:
        raise ValueError(observed)
    row=dict(id=sample['id'],generation=generated,model_output_type='integer IDs',disabled_interfaces=disabled,
             stream_sha256=hashlib.sha256(wire.from_symbols(words)).hexdigest(),
             code_sha256=hashlib.sha256(code).hexdigest(),verification=observed)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(row,indent=2)+'\n')
    print(sample['id'],len(words),'native symbols, linked image',row['code_sha256'],observed)
if __name__=='__main__':
    main()
