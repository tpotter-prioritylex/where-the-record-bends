"""LoRA DPO on Qwen 3.5 9B (Addendum 6, Amendment 1). Same TRL settings as train_dpo.py (OLMo full arm).

python train_dpo_qwen.py <pairs.jsonl> <out_dir> --seed 0 [--targets all|attnmlp] [--max_steps N]
Prompts are rendered with the chat template and thinking disabled, matching qgen.py at inference.
"""
import sys, os, json, argparse, inspect, time, re
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForImageTextToText
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

BASE = "Qwen/Qwen3.5-9B"
BASE_REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--targets", default="all", choices=["all", "attnmlp"])
    ap.add_argument("--max_steps", type=int, default=-1)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(l) for l in open(a.pairs)]
    def render(msgs):
        return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    ds = Dataset.from_list([{"prompt": render(r["prompt"]), "chosen": r["chosen"][0]["content"],
                             "rejected": r["rejected"][0]["content"]} for r in rows])
    model = AutoModelForImageTextToText.from_pretrained(BASE, revision=BASE_REV, dtype=torch.bfloat16, attn_implementation="sdpa")
    lin = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "language_model" in n and "lm_head" not in n]
    if a.targets == "attnmlp":
        lin = [n for n in lin if re.search(r"\.(self_attn|mlp)\.", n)]
    kinds = sorted({n.split(".")[-2] + "." + n.split(".")[-1] for n in lin})
    print("eos", repr(tok.eos_token), "n_target_modules", len(lin), "kinds", kinds, flush=True)
    print("prompt_tail", repr(ds[0]["prompt"][-60:]), flush=True)
    want = dict(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
                per_device_train_batch_size=4, gradient_accumulation_steps=4, lr_scheduler_type="cosine",
                warmup_steps=max(1, int(0.1 * len(rows) * a.epochs / 16)),
                max_length=1280, max_prompt_length=640, bf16=True, logging_steps=5, save_strategy="no", report_to=[],
                seed=a.seed, data_seed=a.seed, gradient_checkpointing=True, remove_unused_columns=False)
    fields = set(inspect.signature(DPOConfig.__init__).parameters)
    dropped = [k for k in want if k not in fields]
    cfg = DPOConfig(**{k: v for k, v in want.items() if k in fields})
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=lin, task_type="CAUSAL_LM")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    t0 = time.time()
    res = trainer.train()
    trainer.model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    meta = {"base": BASE, "revision": BASE_REV, "pairs": a.pairs, "n_pairs": len(rows), "seed": a.seed, "epochs": a.epochs,
            "lr": a.lr, "beta": a.beta, "max_steps": a.max_steps,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "targets": a.targets, "n_modules": len(lin), "kinds": kinds},
            "dropped_config_keys": dropped, "train_seconds": round(time.time() - t0), "train_metrics": res.metrics,
            "log_history": trainer.state.log_history[-20:]}
    json.dump(meta, open(os.path.join(a.out, "train_meta.json"), "w"), indent=1, default=str)
    print("TRAIN_DONE", json.dumps(res.metrics), flush=True)


if __name__ == "__main__":
    main()
