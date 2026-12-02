"""Small real Transformers integrations. Tests use random local checkpoints on CPU."""
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

try:
    import torch
    from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM,
                              PreTrainedTokenizerFast)
    from tokenizers import Tokenizer, pre_tokenizers, trainers
    from tokenizers.models import BPE
    from modeling import Engine, Settings, load_for_inference, wire
    from train import save
    from export_adapter import export
    from modeling import read_inference_adapter
except ImportError as e:
    raise unittest.SkipTest(f"optional training integration dependencies missing: {e}")


def tiny_checkpoint(folder,family):
    tok=Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.train_from_iterator(["a word calculator test mov xor ret label left right 0 42 end red blue mode"],
        trainers.BpeTrainer(vocab_size=300,special_tokens=["[UNK]","[EOS]"],
                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    pt=PreTrainedTokenizerFast(tokenizer_object=tok,unk_token="[UNK]",eos_token="[EOS]",pad_token="[EOS]")
    pt.save_pretrained(folder)
    config, model = (LlamaConfig,LlamaForCausalLM) if family=="llama" else (Qwen2Config,Qwen2ForCausalLM)
    torch.manual_seed(445)
    model(config(vocab_size=tok.get_vocab_size(),hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                 num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
                 eos_token_id=1,pad_token_id=1,tie_word_embeddings=False)).save_pretrained(folder)
    return pt


class ModelTest(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,previous)
        cpu = patch("modeling._device", return_value=torch.device("cpu"))
        cpu.start()
        self.addCleanup(cpu.stop)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.row={"id":"tiny","split":"train","prompt":"a word calculator","family":"test",
                  "assembly":"ret","native":[64,513,22,65]}

    def test_native_training_cached_sampling_and_no_text(self):
        tiny_checkpoint(self.root,"llama")
        e=Engine(self.root,Settings("native")).train()
        opt=torch.optim.AdamW(e.trainable().values(),lr=.01)
        loss,n=e.loss([e.training_example(self.row)])
        self.assertEqual(n,5)  # Four wire words and a model-only numeric EOS
        loss.backward()
        self.assertGreater(float(e.native.coefficients.grad.abs().sum()),0)
        self.assertTrue(all(p.grad is None for p in e.parameters() if not p.requires_grad))
        opt.step()
        save(e,opt,random.Random(42),1,[],self.root/"checkpoint",{})
        exported=self.root/"native.safetensors"
        export(self.root/"checkpoint",exported)
        full=read_inference_adapter(self.root/"checkpoint")
        compact=read_inference_adapter(exported)
        self.assertEqual(set(compact),{"spec","parameters"})
        self.assertEqual(full["spec"],compact["spec"])
        for k,param in full["parameters"].items():
            self.assertEqual(param.dtype,compact["parameters"][k].dtype)
            self.assertTrue(torch.equal(param,compact["parameters"][k]))
        expected=load_for_inference(self.root,self.root/"checkpoint","native",device="cpu").generate(
            ["left","a word calculator"],9,temperature=.5,top_k=3,seed=12)
        e=load_for_inference(self.root,exported,"native",device="cpu")
        with patch.object(e.tokenizer,"decode",side_effect=AssertionError("text output leaked")), \
             patch.object(e.tokenizer,"batch_decode",side_effect=AssertionError("text output leaked")):
            cases=e.generate(["left","a word calculator"],9,temperature=.5,top_k=3,seed=12)
            again=e.generate(["left","a word calculator"],9,temperature=.5,top_k=3,seed=12)
        self.assertEqual([r["ids"] for r in cases],[r["ids"] for r in expected])
        for actual,other in zip(cases,again):
            self.assertEqual(actual["ids"],other["ids"])
            self.assertEqual(actual["ids"][:2],[64,513])
            self.assertNotIn("source",actual)
            self.assertEqual(wire.symbols(wire.from_symbols(actual["ids"])), actual["ids"])
            self.assertEqual(actual["passes"],len(actual["ids"]))

    def test_bundled_bfloat16_anchors_skip_tokenizer_and_spelling_at_load(self):
        tiny_checkpoint(self.root,"qwen")
        engine=Engine(self.root,Settings("native"),device="cpu",dtype=torch.bfloat16)
        opt=torch.optim.AdamW(engine.trainable().values(),lr=.001)
        save(engine,opt,random.Random(42),0,[],self.root/"checkpoint",{})
        legacy=self.root/"legacy.safetensors"
        bundle=self.root/"bundle.safetensors"
        export(self.root/"checkpoint",legacy)
        export(legacy,bundle,backbone=self.root)
        old=load_for_inference(self.root,legacy,"native",device="cpu",dtype=torch.bfloat16)
        prompts=["left","a word calculator"]
        expected=old.generate(prompts,9,temperature=.5,top_k=3,seed=12)
        with patch("modeling.semantic_spelling",side_effect=AssertionError("mnemonic initialization reached")):
            with patch("modeling.AutoTokenizer.from_pretrained",side_effect=AssertionError("tokenizer reached during loading")):
                new=load_for_inference(self.root,bundle,"native",device="cpu",dtype=torch.bfloat16)
                self.assertIsNone(new._tokenizer)
            for original,bundled in zip(old._inference_rows,new._inference_rows):
                self.assertTrue(torch.equal(original,bundled))
            actual=new.generate(prompts,9,temperature=.5,top_k=3,seed=12)
        self.assertEqual([r["ids"] for r in actual],[r["ids"] for r in expected])
        from modeling import validate_anchors
        saved=read_inference_adapter(bundle)
        for key in ("anchor.inputs","anchor.outputs"):
            for bad in (saved["anchors"][key].float(),saved["anchors"][key][:1]):
                with self.assertRaises(ValueError):
                    validate_anchors(dict(saved["anchors"],**{key:bad}),saved["spec"])


    def test_qwen_assembly_optimizer_and_cache(self):
        tiny_checkpoint(self.root,"qwen")
        e=Engine(self.root,Settings("assembly")).train()
        loss,n=e.loss([e.training_example(self.row)])
        self.assertGreater(n,1)
        self.assertEqual(n,1+len(e.tokenizer.encode("ret",add_special_tokens=False)))
        loss.backward()
        self.assertTrue(any("b"==k.split(".")[-1] and p.grad.abs().sum()>0 for k,p in e.trainable().items()))
        opt=torch.optim.AdamW(e.trainable().values(),lr=.001)
        opt.step()
        save(e,opt,random.Random(42),1,[],self.root/"checkpoint",{})
        e=load_for_inference(self.root,self.root/"checkpoint","assembly")
        batched=e.generate(["left","a word calculator"],3)
        single=[e.generate([s],3)[0] for s in ("left","a word calculator")]
        self.assertEqual([r["ids"] for r in batched],[r["ids"] for r in single])
        self.assertTrue(all("source" in r for r in batched))


    def test_retention_ordinary_language_logits(self):
        tiny_checkpoint(self.root,"qwen")
        from retention import score_pair, prompt_ids, CASES
        e=Engine(self.root,Settings("native")).prepare_inference()
        e.tokenizer.chat_template="{{ messages[0].content }} user {{ messages[1].content }} assistant "
        _,task,correct,foil=CASES[0]
        with patch.object(e,"_embed",side_effect=AssertionError("numerical input path reached")):
            outcomes=score_pair(e,task,correct,foil)
        prefix=prompt_ids(e.tokenizer,task)
        with torch.inference_mode():
            for answer in outcomes:
                seen=prefix.copy()
                expected=[]
                for word in answer["token_ids"]:
                    logits=e.lm(input_ids=torch.tensor([seen]),use_cache=False).logits[0,-1].float()
                    expected.append(logits.log_softmax(-1)[word].item())
                    seen.append(word)
                torch.testing.assert_close(torch.tensor(answer["token_logp"]),torch.tensor(expected),
                                           rtol=1e-5,atol=1e-5)


if __name__=="__main__":
    unittest.main()
