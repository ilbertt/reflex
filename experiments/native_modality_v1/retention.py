"""Small fixed language-side forced-choice probe, independent of application evaluation."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics

import torch

from modeling import load_for_inference, read_inference_adapter

SYSTEM = "Fill the missing expression or statement in the code as requested. Return only the missing code."
# Every item has one specified behavior. Choices are scored separately as continuations;
# the prompt seen by the model does not expose either alternative or their ordering.
CASES = (
    ("reverse", "Python: def reversed_word(word): return ____\nReturn word in reverse order.",
     "word[::-1]", "word[::1]"),
    ("last", "Python: def last(items): return ____\nReturn the last element of a nonempty list.",
     "items[-1]", "items[0]"),
    ("increment", "Python: counts[key] = ____\nIncrement the previous count by one. Missing keys start at zero.",
     "counts.get(key, 0) + 1", "counts.get(key, 0) - 1"),
    ("mean", "Python: def mean(values): return ____\nReturn the arithmetic mean of a nonempty list of numbers.",
     "sum(values) / len(values)", "sum(values) * len(values)"),
    ("inclusive", "Python: for i in ____: print(i)\nPrint each integer from 1 through n inclusive in ascending order.",
     "range(1, n + 1)", "range(1, n - 1)"),
    ("binary_search", "Python binary search: when a[mid] is smaller than the target, discard a[lo:mid+1]. "
     "Complete the update statement: ____", "lo = mid + 1", "hi = mid + 1"),
    ("remainder", "Python: def is_even(n): return ____\nReturn True exactly when the integer is even.",
     "n % 2 == 0", "n % 2 == 1"),
    ("sql_null", "SQL: SELECT id FROM tickets WHERE closed_at ____;\nSelect only tickets whose closed_at is NULL.",
     "IS NULL", "IS NOT NULL"),
    ("sql_desc", "SQL: SELECT name FROM scores ORDER BY points ____ LIMIT 1;\nSelect the name with the greatest points.",
     "DESC", "ASC"),
    ("js_every", "JavaScript: const allPositive = xs.____(x => x > 0);\nUse the method that tests all elements.",
     "every", "some"),
    ("fifo", "Java: Use an ArrayDeque as a FIFO queue. New elements are inserted with addLast. "
     "Remove and return the oldest element: queue.____();", "removeFirst", "removeLast"),
    ("rust_saturate", "Rust: fn previous(n: u8) -> u8 { ____ }\nSubtract one, clamping the result at zero.",
     "n.saturating_sub(1)", "n.saturating_add(1)"),
)


def prompt_ids(tokenizer, task):
    messages = [{"role":"system","content":SYSTEM},{"role":"user","content":task}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(prefix, add_special_tokens=False)


def parameter_counts(adapter):
    if adapter is None:
        return {"lora":0,"numerical_rows":0,"total":0}
    saved = read_inference_adapter(adapter)
    weights = saved["parameters"]
    numerical = sum(v.numel() for k,v in weights.items() if k.startswith("native."))
    total = sum(v.numel() for v in weights.values())
    return {"lora":total-numerical,"numerical_rows":numerical,"total":total}


@torch.inference_mode()
def score_pair(engine, task, correct, foil):
    # The assistant prefix is a fixed token boundary, followed by ordinary
    # language IDs only. Neither special native controls nor the numerical head run.
    prefix = prompt_ids(engine.tokenizer,task)
    targets = [engine.tokenizer.encode(x,add_special_tokens=False) for x in (correct,foil)]
    if not prefix or any(not ids for ids in targets):
        raise ValueError("language probe includes an empty token sequence")
    lengths = [len(prefix)+len(answer)-1 for answer in targets]
    width = max(lengths)
    seqs = [prefix + answer[:-1] + [engine.language_eos]*(width-n)
            for answer,n in zip(targets,lengths)]
    ids = torch.tensor(seqs,dtype=torch.long,device=engine.device)
    mask = torch.arange(width,device=engine.device)[None,:] < torch.tensor(lengths,device=engine.device)[:,None]
    hidden = engine.lm.model(input_ids=ids, attention_mask=mask.long(), use_cache=False).last_hidden_state
    selected = torch.cat([hidden[i,len(prefix)-1:n] for i,n in enumerate(lengths)])
    logits = engine.lm.get_output_embeddings()(selected).float()
    token_ids = torch.tensor(targets[0]+targets[1],device=engine.device)
    logp = logits.log_softmax(-1).gather(-1,token_ids[:,None]).flatten().cpu()
    outcomes=[]
    for answer, ids, values in zip((correct,foil),targets,logp.split([len(t) for t in targets])):
        outcomes.append({"continuation":answer,"token_ids":ids,"token_logp":values.tolist(),
                         "tokens":len(ids),"sum_logp":values.sum().item(),"mean_logp":values.mean().item()})
    return outcomes


def evaluate(backbone, adapter, arm, device=None):
    counts = parameter_counts(adapter)
    engine = load_for_inference(backbone,adapter,arm,device=device)
    if engine.family != "qwen2":
        raise ValueError("language probe was defined for the selected Qwen2 checkpoint")
    rows=[]
    for ident,prompt,correct,foil in CASES:
        preferred,alternate=score_pair(engine,prompt,correct,foil)
        margin=preferred["mean_logp"]-alternate["mean_logp"]
        rows.append({"id":ident,"prompt":prompt,"correct":preferred,"foil":alternate,
                     "margin_per_token":margin,"correct_preferred":margin>0})
    metadata={"device":str(engine.device),"backbone_dtype":str(engine.lm.get_input_embeddings().weight.dtype),
              "hardware":torch.cuda.get_device_name(engine.device) if engine.device.type=="cuda" else "CPU"}
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"rows":rows,"counts":counts,**metadata,"correct":sum(r["correct_preferred"] for r in rows),
            "ties":sum(r["margin_per_token"]==0 for r in rows),"total":len(rows),
            "mean_margin":statistics.mean(r["margin_per_token"] for r in rows)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone",required=True)
    parser.add_argument("--assembly",required=True)
    parser.add_argument("--native",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",help="default CUDA if available, otherwise CPU")
    args=parser.parse_args()
    arms={}
    for name,adapter,arm in (("original",None,"assembly"),("assembly",args.assembly,"assembly"),
                             ("native",args.native,"native")):
        result=evaluate(args.backbone,adapter,arm,args.device)
        arms[name]=result
        print(f"{name}: {result['correct']}/{result['total']}, mean paired margin {result['mean_margin']:.4f}",
              flush=True)
    for name in ("assembly","native"):
        for base,new in zip(arms["original"]["rows"],arms[name]["rows"]):
            if (base["id"]!=new["id"] or base["correct"]["token_ids"]!=new["correct"]["token_ids"]
                    or base["foil"]["token_ids"]!=new["foil"]["token_ids"]):
                raise ValueError("inconsistent retention prompt or continuation across arms")
    output={"schema":1,"backbone":str(args.backbone),"assembly_adapter":str(args.assembly),
            "native_adapter":str(args.native),"torch_version":str(torch.__version__),
            "cases_sha256":hashlib.sha256(json.dumps(CASES).encode()).hexdigest(),"system":SYSTEM,
            "method":"Teacher-forced continuation log probabilities, length-normalized by response tokens. "
                     "Both alternatives use ordinary language embeddings and LM head. The four attention "
                     "LoRA updates per layer remain active via merged weights in adapted conditions. "
                     "Ties are recorded and score zero.",
            "scope":"12 hand-authored short choices. This measures preference shifts on these items only; "
                    "it does not evaluate open-ended coding, execution or broad language retention.",
            "arms":arms}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
