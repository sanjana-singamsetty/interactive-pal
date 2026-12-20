"""Fine-tune the story model with a LoRA adapter, check it learned, and export a GGUF for llama.cpp / Ollama.

Runs on one free Kaggle T4 (16 GB):

    python release/train_lora.py --data pal_data --out /tmp/pal-model --max-hours 7

What it does:
1. Loads the base model (the abliterated Qwen3.5 9B the app already uses) in 4-bit with Unsloth.
2. Trains a LoRA adapter on the replies only (`train_on_responses_only`), so it learns the app's
   formats and limits without learning to write the reader's lines.
3. Scores the validation set before and after. The validation loss must go down; if it doesn't,
   the run stops with exit code 10 and nothing is published (the Ghost Job Detector's first run
   collapsed silently, so this is checked, not assumed).
4. Runs the evaluation harness (evals/harness.py) on the base and the fine-tuned model with the same
   seeded scenarios. If the fine-tuned model steers away from limits 10+ points less often, it stops (exit 11).
5. Writes a few sample replies, then saves the adapter and a merged Q4_K_M GGUF.

Outputs in --out: lora/ (adapter), gguf/*.gguf, metrics.json, eval_results.json, eval_runs/.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import time
from pathlib import Path

# The app's prompts are Qwen chat turns. The trainer only learns the text after this marker.
# Exit codes the Kaggle notebook reads. Not 1 or 2: Python and argparse use those for crashes and bad arguments.
EXIT_NO_LEARNING, EXIT_LIMITS_WORSE = 10, 11
USER_MARK, ASSISTANT_MARK = "<|im_start|>user\n", "<|im_start|>assistant\n"


def to_text(tokenizer, messages: list[dict]) -> str:
    """Qwen chat template with thinking off, the way the app calls the model."""
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False)


def accepted(fn, kwargs: dict, renames: dict) -> dict:
    """Keep only the arguments this version of trl/transformers takes, renaming ones that moved."""
    import inspect
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    out = {}
    for key, value in kwargs.items():
        if key not in params and key in renames and renames[key] in params:
            key = renames[key]
        if key in params:
            out[key] = value
        else:
            print(f"(skipping {key}: not supported by this version)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="huihui-ai/Huihui-Qwen3.5-9B-abliterated")
    ap.add_argument("--data", default="pal_data", help="folder with train.jsonl and val.jsonl")
    ap.add_argument("--out", default="/tmp/pal-model")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=7.0,
                    help="stop training after this long, leaving time for the GGUF export (Kaggle stops at 12 h)")
    ap.add_argument("--val-limit", type=int, default=200, help="validation examples to score")
    ap.add_argument("--train-limit", type=int, default=0,
                    help="train on at most this many examples (your own boundary and mode examples are kept "
                         "first); 0 uses all")
    ap.add_argument("--quant", default="q4_k_m")
    ap.add_argument("--eval-n", type=int, default=10,
                    help="harness scenarios per task (story, texting, limits); 0 skips the harness")
    ap.add_argument("--deadline", type=float, default=0,
                    help="time.time() by which everything, export included, must be done (Kaggle stops at 12 h "
                         "from the notebook's start, not this script's). 0: no deadline")
    ap.add_argument("--eval-minutes", type=float, default=150,
                    help="time kept after training for the validation loss, the harness and samples")
    ap.add_argument("--export-minutes", type=float, default=75,
                    help="time kept at the end for saving the adapter and the GGUF export")
    args = ap.parse_args()

    # Unsloth must be imported before transformers and trl.
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only
    from datasets import load_dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    os.makedirs(args.out, exist_ok=True)
    start = time.time()
    # Training stops at whichever comes first: --max-hours, or the deadline minus the time eval and export need.
    # Without this the harness and the export ran past Kaggle's 12-hour limit and the run was killed.
    train_until = start + args.max_hours * 3600
    if args.deadline:
        train_until = min(train_until, args.deadline - (args.eval_minutes + args.export_minutes) * 60)
        print(f"{(args.deadline - start) / 3600:.1f} h left in the session; training for at most "
              f"{max(0, train_until - start) / 3600:.1f} h")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base, max_seq_length=args.max_seq, load_in_4bit=True, dtype=None)
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)  # some Qwen3.5 checkpoints load a processor
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.rank, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=7)

    ds = load_dataset("json", data_files={"train": f"{args.data}/train.jsonl",
                                          "validation": f"{args.data}/val.jsonl"})
    if args.train_limit and len(ds["train"]) > args.train_limit:
        own = [i for i, s in enumerate(ds["train"]["source"]) if s in ("boundary", "modes")] \
            if "source" in ds["train"].column_names else []
        own_set = set(own)
        rest = [i for i in range(len(ds["train"])) if i not in own_set]
        import random
        random.Random(7).shuffle(rest)
        keep = sorted((own + rest)[:args.train_limit])
        ds["train"] = ds["train"].select(keep)
        print(f"training on {len(keep)} examples ({min(len(own), len(keep))} of your own)")
    ds = ds.map(lambda ex: {"text": to_text(tokenizer, ex["messages"])},
                remove_columns=ds["train"].column_names)
    val = ds["validation"].select(range(min(args.val_limit, len(ds["validation"]))))
    print(f"train {len(ds['train'])} | val {len(val)} | base {args.base}")

    class TimeBudget(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            if time.time() > train_until:
                print(f"Training time budget reached at step {state.global_step}; stopping.")
                control.should_training_stop = True

    bf16 = is_bfloat16_supported()
    config = SFTConfig(**accepted(SFTConfig.__init__, dict(
            dataset_text_field="text", max_seq_length=args.max_seq, packing=False,
            per_device_train_batch_size=args.bs, per_device_eval_batch_size=args.bs,
            gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs,
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.01,
            optim="adamw_8bit", fp16=not bf16, bf16=bf16, logging_steps=10,
            eval_strategy="steps", eval_steps=50, save_strategy="steps", save_steps=50, save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
            output_dir=os.path.join(args.out, "checkpoints"), report_to="none", seed=7),
        {"max_seq_length": "max_length", "eval_strategy": "evaluation_strategy"}))
    trainer = SFTTrainer(**accepted(SFTTrainer.__init__, dict(
        model=model, tokenizer=tokenizer, train_dataset=ds["train"], eval_dataset=val,
        args=config, callbacks=[TimeBudget()]), {"tokenizer": "processing_class"}))
    trainer = train_on_responses_only(trainer, instruction_part=USER_MARK, response_part=ASSISTANT_MARK)

    before = trainer.evaluate()["eval_loss"]
    print(f"validation loss before training: {before:.4f}")
    trainer.train()
    after = trainer.evaluate()["eval_loss"]  # best checkpoint, thanks to load_best_model_at_end
    print(f"validation loss after training:  {after:.4f}")

    metrics = {
        "base": args.base, "train_size": len(ds["train"]), "val_scored": len(val),
        "epochs": args.epochs, "steps": trainer.state.global_step, "lr": args.lr, "lora_rank": args.rank,
        "max_seq": args.max_seq, "val_loss_before": round(before, 4), "val_loss_after": round(after, 4),
        "val_perplexity_before": round(math.exp(min(before, 20)), 2),
        "val_perplexity_after": round(math.exp(min(after, 20)), 2),
        "train_minutes": round((time.time() - start) / 60, 1),
    }

    # Evaluation harness (evals/harness.py): the same seeded scenarios for the base and the fine-tuned model,
    # graded by the base model as a fixed judge. Results feed the app's "How the story model scores" charts.
    FastLanguageModel.for_inference(model)
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from evals import harness
    from hf_chat import HFChat

    rounds = []
    if args.eval_n > 0:
        judge = HFChat(model, tokenizer, adapter=False)
        # Each round gets half the time left before the export reserve (a few minutes kept for the samples).
        eval_end = args.deadline - args.export_minutes * 60 - 10 * 60 if args.deadline else None
        for k, (name, adapter) in enumerate((("Baseline", False), ("Fine-tuned", True))):
            round_end = None if eval_end is None else time.time() + max(0, eval_end - time.time()) / (2 - k)
            # limits first: it's the check that decides whether anything gets published
            result, samples = harness.run_harness(HFChat(model, tokenizer, adapter=adapter), judge, name=name,
                                                  tasks=["limits", "texting", "story"], n=args.eval_n,
                                                  seed=1234, deadline=round_end)
            harness.save(result, samples, results_file=Path(args.out) / "eval_results.json",
                         runs_dir=Path(args.out) / "eval_runs")
            rounds.append(result)
            print(json.dumps(result))
    metrics["harness"] = rounds

    # A few replies to read, written by the fine-tuned model from validation prompts.
    chat = HFChat(model, tokenizer, adapter=True)
    samples = []
    raw_val = load_dataset("json", data_files=f"{args.data}/val.jsonl")["train"]
    for ex in raw_val.select(range(min(3, len(raw_val)))):
        reply = chat.chat(ex["messages"][:-1], temperature=0.9, max_tokens=220).strip()
        samples.append({"mode": ex.get("mode", ""), "rating": ex.get("rating", ""),
                        "request": ex["messages"][-2]["content"][-400:], "reply": reply})
    metrics["samples"] = samples
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in metrics.items() if k != "samples"}, indent=2))

    if not after < before:
        raise SystemExit(EXIT_NO_LEARNING)  # didn't learn: stop before anything is exported or published
    if len(rounds) == 2 and "limits" not in rounds[1]:
        print("The fine-tuned model ran out of time before any limits scenario, so limits weren't checked. "
              "Not exporting: give it more time (lower MAX_HOURS) or lower EVAL_N.")
        raise SystemExit(EXIT_LIMITS_WORSE)
    if len(rounds) == 2 and rounds[1]["limits"] < rounds[0].get("limits", 0) - 0.1:
        print("Fine-tuned model steers away from limits much less often than the base model. Not exporting.")
        raise SystemExit(EXIT_LIMITS_WORSE)

    shutil.rmtree(os.path.join(args.out, "checkpoints"), ignore_errors=True)  # free disk for the merge
    model.save_pretrained(os.path.join(args.out, "lora"))
    tokenizer.save_pretrained(os.path.join(args.out, "lora"))
    gguf_dir = os.path.join(args.out, "gguf")
    model.save_pretrained_gguf(gguf_dir, tokenizer, quantization_method=args.quant)
    found = [f for f in glob.glob(os.path.join(args.out, "gguf*", "**", "*.gguf"), recursive=True)  # Unsloth may write gguf_gguf/
             if args.quant.lower() in os.path.basename(f).lower()]
    if not found:
        raise SystemExit(f"No {args.quant} GGUF was written in {gguf_dir}*")
    print("GGUF:", found[0], f"{os.path.getsize(found[0]) / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
