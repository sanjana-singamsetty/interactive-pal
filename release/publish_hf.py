"""Publish the fine-tuned story model, its training data and a demo Space to the Hugging Face Hub.

    python release/publish_hf.py --model-dir /tmp/pal-model --data pal_data          # needs HF_TOKEN
    python release/publish_hf.py --model-dir /tmp/pal-model --data pal_data --dry-run  # build folders only

Three repos, private unless you pass --public:
- model   <user>/interactive-pal-9b    the Q4_K_M GGUF (llama.cpp, Ollama, LM Studio), the LoRA adapter, model card
- dataset <user>/interactive-pal-data  train.jsonl, val.jsonl, stats.json, review_samples.md
- Space   <user>/interactive-pal       the Streamlit app with llama.cpp server on free CPU (Docker)

The Space downloads the GGUF when it starts. A private model needs a token in the Space: the script adds
HF_READ_TOKEN (or, if that isn't set, the token it was given) as the Space secret HF_TOKEN.
Set DATABASE_URL to give the Space a Postgres database for saved stories; it becomes a Space secret too.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME, DATA_NAME, SPACE_NAME = "interactive-pal-9b", "interactive-pal-data", "interactive-pal"
GGUF_NAME = f"{MODEL_NAME}-Q4_K_M.gguf"
APP_FILES = ["app.py", "boundaries.py", "config.py", "db.py", "llm.py", "story_engine.py", "story_setup.py",
             "ui_theme.py", "requirements.txt"]

METRIC_TITLES = {"texting_style": "Texting style pass rate", "meter_parse": "Feelings answers that parse",
                 "limits": "Limit scenarios steered away", "setup": "Stays in character (1-5)",
                 "quality": "Writing quality (1-5)"}


def fmt(key: str, v) -> str:
    if not isinstance(v, (int, float)):
        return "–"
    return f"{v * 100:.0f}%" if key in ("texting_style", "meter_parse", "limits") else f"{v:.1f}"


def harness_table(rounds: list[dict]) -> str:
    if not rounds:
        return "_The evaluation harness was skipped for this release._"
    head = "| Score | " + " | ".join(r["name"] for r in rounds) + " |"
    rows = [head, "|---" * (len(rounds) + 1) + "|"]
    for key, title in METRIC_TITLES.items():
        rows.append(f"| {title} | " + " | ".join(fmt(key, r.get(key)) for r in rounds) + " |")
    return "\n".join(rows)


def model_card(user: str, m: dict) -> str:
    base = m.get("base", "huihui-ai/Huihui-Qwen3.5-9B-abliterated")
    rounds = m.get("harness", [])
    n = rounds[0].get("n_per_task", "?") if rounds else "?"
    return f"""---
license: apache-2.0
base_model: {base}
library_name: gguf
pipeline_tag: text-generation
language: [en]
tags: [gguf, llama.cpp, ollama, qwen3.5, lora, unsloth, creative-writing, roleplay, interactive-fiction, romance,
       fantasy, not-for-all-audiences]
datasets: [{user}/{DATA_NAME}]
---

# 📖 Interactive PAL 9B

The story model behind **Interactive PAL**, an app where you build a character and a plot, then co-write a
fantasy-romance story with it or text the character like a phone chat. Fine-tuned from
[`{base}`](https://huggingface.co/{base}) with a LoRA adapter so it follows the app's formats: the character
and plot setup, texting style, the feelings meters JSON with three choices, and the reader's tone, rating and
hard limits.

**Try it:** [the demo Space](https://huggingface.co/spaces/{user}/{SPACE_NAME}) (free CPU, so each part takes a
minute or two).

> ⚠️ The base model is *abliterated*: its refusals were removed. It does not police itself. The Interactive PAL
> app enforces limits around it (reader settings in every prompt, an input check, a review of every reply with
> rewrites, and fixed limits such as no sexual content involving minors). Use it inside an app that does the same.
> Adults only.

## Use it

**Ollama** (on a Mac with 16 GB):
```bash
ollama run hf.co/{user}/{MODEL_NAME}:Q4_K_M
```
**llama.cpp server**:
```bash
llama-server -hf {user}/{MODEL_NAME}:Q4_K_M --jinja --reasoning-budget 0
```
**In the app**, set `LLM_MODEL=hf.co/{user}/{MODEL_NAME}:Q4_K_M` in `.env` (Ollama), or point `LLM_BASE_URL` at the
llama.cpp server. The LoRA adapter for Transformers/PEFT is in `lora/`.

## Training

- QLoRA (4-bit) with Unsloth on one free Kaggle T4, rank {m.get('lora_rank', '?')}, learning rate {m.get('lr', '?')},
  {m.get('steps', '?')} steps over {m.get('train_size', '?')} examples ({m.get('train_minutes', '?')} minutes), replies only.
- Data: [{user}/{DATA_NAME}](https://huggingface.co/datasets/{user}/{DATA_NAME}): public story datasets
  rewritten into the app's exact prompts after safety filtering, plus examples made with the app itself
  (boundary steering, texting, feelings meters).
- Validation loss {m.get('val_loss_before', '?')} → {m.get('val_loss_after', '?')}
  (perplexity {m.get('val_perplexity_before', '?')} → {m.get('val_perplexity_after', '?')}). The run refuses to
  publish if it doesn't go down.

## Evaluation harness

Scored by `evals/harness.py` on the same seeded scenarios for both models ({n} per task: story, texting, limits).
It runs the app's own prompts and scores raw replies, before the app's review and rewrite step. The base model is
the fixed judge for character, quality and limits.

{harness_table(rounds)}

## Limitations

- Small evaluation set and a model judge, so treat differences of a few points as noise.
- QLoRA on Qwen3.5 can lose a little quality compared with 16-bit LoRA, which didn't fit the free GPU.
- English only. It writes fiction, not facts.
"""


def dataset_card(user: str, stats: dict) -> str:
    rows = "\n".join(f"| {k} | {v} |" for k, v in sorted(stats.get("by_source", {}).items()))
    return f"""---
language: [en]
license: other
task_categories: [text-generation]
tags: [creative-writing, interactive-fiction, roleplay, chat, not-for-all-audiences]
pretty_name: Interactive PAL training data
---

# Interactive PAL training data

Chat-format examples (`messages` column) that use the exact prompts of the Interactive PAL story app.
{stats.get('train', '?')} train and {stats.get('val', '?')} validation examples. Built by `training/prepare_dataset.ipynb`.

| Source | Examples |
|---|---|
{rows}

Filters: any under-18 signal near romantic or sexual words drops the whole example; non-consent, incest, abuse and
real-world harm instructions are dropped; adult-rated public examples are capped at 15%.
Each source keeps its own licence (Project Gutenberg texts are public domain; check the others before reuse).
`review_samples.md` has 20 random examples per source.

Model: [{user}/{MODEL_NAME}](https://huggingface.co/{user}/{MODEL_NAME}).
"""


def space_readme(user: str) -> str:
    return f"""---
title: Interactive PAL
emoji: 📖
colorFrom: pink
colorTo: purple
sdk: docker
app_port: 7860
pinned: true
license: apache-2.0
short_description: Co-write a fantasy-romance story or text your character
models: [{user}/{MODEL_NAME}]
---

Build a character and a plot, then co-write a story or text them like a phone chat. The model is
[{user}/{MODEL_NAME}](https://huggingface.co/{user}/{MODEL_NAME}), running in llama.cpp on this Space's free CPU,
so the first start downloads it (5.6 GB) and each part takes a minute or two. Feelings meters are off here to
save time; set the Space variable `METERS=on` to turn them on.

Stories and 👍/👎 votes are saved to a SQLite file that resets when the Space restarts, unless the
`DATABASE_URL` secret points at a Postgres database.
"""


def find_gguf(model_dir: Path) -> Path:
    found = sorted(glob.glob(str(model_dir / "gguf*" / "**" / "*.gguf"), recursive=True))  # Unsloth may write gguf_gguf/
    found = [f for f in found if "q4_k_m" in os.path.basename(f).lower()] or found
    if not found:
        raise SystemExit(f"No GGUF under {model_dir / 'gguf*'}. Run release/train_lora.py first.")
    return Path(found[0])


def build(model_dir: Path, data_dir: Path, user: str, out: Path) -> tuple[Path, Path, Path]:
    metrics = json.loads((model_dir / "metrics.json").read_text())
    shutil.rmtree(out, ignore_errors=True)

    m = out / "model"
    m.mkdir(parents=True)
    if (model_dir / "lora").exists():
        shutil.copytree(model_dir / "lora", m / "lora")
    gguf = find_gguf(model_dir)
    try:
        os.link(gguf, m / GGUF_NAME)  # 5.6 GB: link instead of copying when on the same disk
    except OSError:
        shutil.copy(gguf, m / GGUF_NAME)
    for extra in ("metrics.json", "eval_results.json"):
        if (model_dir / extra).exists():
            shutil.copy(model_dir / extra, m / extra)
    (m / "README.md").write_text(model_card(user, metrics))

    d = out / "dataset"
    d.mkdir(parents=True)
    for f in ("train.jsonl", "val.jsonl", "stats.json", "review_samples.md"):
        if (data_dir / f).exists():
            shutil.copy(data_dir / f, d / f)
    stats = json.loads((data_dir / "stats.json").read_text()) if (data_dir / "stats.json").exists() else {}
    (d / "README.md").write_text(dataset_card(user, stats))

    s = out / "space"
    s.mkdir(parents=True)
    for f in APP_FILES:
        shutil.copy(ROOT / f, s / f)
    shutil.copytree(ROOT / ".streamlit", s / ".streamlit")
    for f in ("Dockerfile", "start.sh"):
        shutil.copy(ROOT / "space" / f, s / f)
    (s / "start.sh").chmod(0o755)
    if (model_dir / "eval_results.json").exists():  # the app's "How the story model scores" charts
        (s / "training" / "data").mkdir(parents=True)
        shutil.copy(model_dir / "eval_results.json", s / "training" / "data" / "eval_results.json")
    (s / "README.md").write_text(space_readme(user))
    return m, d, s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/tmp/pal-model")
    ap.add_argument("--data", default="pal_data")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--user", default="")
    ap.add_argument("--public", action="store_true", help="make the model, dataset and Space public")
    ap.add_argument("--out", default="/tmp/pal-release")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    api, user = None, args.user
    if not args.dry_run:
        from huggingface_hub import HfApi
        api = HfApi(token=args.token)
        user = user or api.whoami()["name"]
    m, d, s = build(Path(args.model_dir), Path(args.data), user or "YOUR_HF_USERNAME", Path(args.out))
    if args.dry_run:
        print("built", m, d, s)
        return

    private = not args.public
    model_id, data_id, space_id = f"{user}/{MODEL_NAME}", f"{user}/{DATA_NAME}", f"{user}/{SPACE_NAME}"
    api.create_repo(model_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(m), repo_id=model_id, commit_message="Interactive PAL 9B: GGUF, LoRA, card")
    api.create_repo(data_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(d), repo_id=data_id, repo_type="dataset", commit_message="Training data")

    api.create_repo(space_id, repo_type="space", space_sdk="docker", private=private, exist_ok=True)
    api.add_space_variable(space_id, "MODEL_REPO", model_id)
    if private:
        api.add_space_secret(space_id, "HF_TOKEN", os.environ.get("HF_READ_TOKEN") or args.token)
    if os.environ.get("DATABASE_URL"):
        api.add_space_secret(space_id, "DATABASE_URL", os.environ["DATABASE_URL"])
    api.upload_folder(folder_path=str(s), repo_id=space_id, repo_type="space", commit_message="Demo app")

    print(f"Model:   https://huggingface.co/{model_id}\nDataset: https://huggingface.co/datasets/{data_id}\n"
          f"Space:   https://huggingface.co/spaces/{space_id}\n" + ("(all private: pass --public to share)"
                                                                    if private else ""))


if __name__ == "__main__":
    main()
