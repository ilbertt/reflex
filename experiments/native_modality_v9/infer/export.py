"""Pack exact original tensors into symmetric per-output-row int8 matrices."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
from .bpe_export import pack_tokenizer


def export(source,output,context=128):
    output.mkdir(parents=True,exist_ok=True)
    config=json.loads((source/"config.json").read_text())
    d=config["hidden_size"];h=config["intermediate_size"];n=config["num_hidden_layers"]
    heads=config["num_attention_heads"];kv_heads=config["num_key_value_heads"];width=d//heads
    kdim=width*kv_heads
    qwen=config["model_type"]=="qwen2"
    assert config["tie_word_embeddings"] and config["hidden_act"]=="silu"
    header=[f"#define LM_{key} {value}" for key,value in dict(D=d,H=h,L=n,HEADS=heads,
            KV_HEADS=kv_heads,KV=kdim,HD=width,V=config["vocab_size"],CONTEXT=context,
            QWEN=int(qwen),EPS=f'{config["rms_norm_eps"]:.9g}f').items()]
    layout={}
    path=output/"weights.bin"
    with path.open("wb") as stream,safe_open(str(source/"model.safetensors"),framework="pt",device="cpu") as src:
        def array(key):
            return src.get_tensor(key).float().numpy()
        def add(key,x,dtype):
            stream.write(b"\0"*((-stream.tell())%64))
            off=stream.tell()
            values=np.ascontiguousarray(x,dtype=dtype)
            stream.write(values.data)
            layout[key]=dict(offset=off,shape=list(x.shape),dtype=dtype)
            return off
        def matrix(label,key):
            values=array(key)
            scale=np.max(np.abs(values),axis=1).astype("<f4")/127
            scale[scale==0]=1
            q=np.rint(values/scale[:,None]).clip(-127,127).astype(np.int8)
            start=add(label+".q",q,"i1")
            scales=add(label+".s",scale,"<f4")
            return f"{{{start}u,{scales}u}}"
        emb=matrix("embedding","model.embed_tokens.weight")
        header.append("static const struct lm_mat lm_embedding="+emb+";")
        blocks=[]
        for i in range(n):
            key=f"model.layers.{i}."
            offsets=[str(add(f"l{i}.{name}",array(key+name+".weight"),"<f4"))+"u"
                     for name in ("input_layernorm","post_attention_layernorm")]
            for name in ("q_proj","k_proj","v_proj"):
                offset=add(f"l{i}.{name}.bias",array(key+"self_attn."+name+".bias"),"<f4") if qwen else 0
                offsets.append(str(offset)+"u")
            for name in ("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj",
                         "mlp.gate_proj","mlp.up_proj","mlp.down_proj"):
                offsets.append(matrix(f"l{i}.{name}",key+name+".weight"))
            blocks.append("{"+",".join(offsets)+"}")
        header.append("static const struct lm_layer lm_layers[LM_L]={\n"+",\n".join(blocks)+"\n};")
        final=add("final",array("model.norm.weight"),"<f4")
        # RoPE values depend only on position and dimension. Never derive them from a prompt.
        freq=1./config["rope_theta"]**(np.arange(0,width,2,dtype=np.float32)/width)
        angle=np.arange(context,dtype=np.float32)[:,None]*freq[None,:]
        cos=add("cos",np.cos(angle),"<f4");sin=add("sin",np.sin(angle),"<f4")
        header += [f"#define LM_FINAL {final}u",f"#define LM_COS {cos}u",f"#define LM_SIN {sin}u"]
    # bpe.c only needs scalar constants; lm.c owns the matrix descriptor declarations.
    declarations="\n".join(h for h in header if not h.startswith("static "))
    layouts="\n".join(h for h in header if h.startswith("static "))
    (output/"lm_layout.h").write_text(declarations+"\n#ifdef LM_NEED_LAYOUT\n"+layouts+"\n#endif\n")
    pack_tokenizer(source/"tokenizer.json",output/"vocab.bin")
    sums={}
    for file in ("weights.bin","vocab.bin","lm_layout.h"):
        with (output/file).open("rb") as f:sums[file]=hashlib.file_digest(f,"sha256").hexdigest()
    receipt=dict(model_type=config["model_type"],size_bytes=path.stat().st_size,config=config,
                 context=context,format="symmetric W8A8, per output-row W scale, per activation-vector A scale",
                 files=sums,tensors=layout)
    (output/"layout.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print(receipt["size_bytes"],sums,flush=True)
    return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    export(a.source,a.out)
