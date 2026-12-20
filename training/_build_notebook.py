"""Builds prepare_dataset.ipynb from the cells below, embedding prep_lib.py. Run: python training/_build_notebook.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = (HERE / "prep_lib.py").read_text()

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# Interactive PAL: build the fine-tuning dataset

This notebook streams public story datasets, removes anything unsafe, rewrites every example into the
**exact prompts the app sends** (tone, rating and hard limits included), and writes `train.jsonl` and
`val.jsonl` for an Unsloth QLoRA run.

**Run it on a CPU runtime** (no GPU needed unless you turn on the optional Llama Guard pass). It takes about
20-40 minutes, mostly streaming Project Gutenberg. Use *Runtime > Run all*.

What goes in (defaults, change them in the next cell):

| Source | Licence | Trains | Default count |
|---|---|---|---|
| euclaise/writingprompts | MIT tag, Reddit text | Two lines -> first chapter | 2,200 |
| sedthh/gutenberg_english (fantasy/romance shelves) | public domain | Continue the story | 1,800 |
| jondurbin/gutenberg-dpo-v0.1 + sam-paech/gutenberg3 (chosen side) | CC-BY-4.0 / public domain | Chapters and prose style | 1,000 |
| Crownelius/Creative_Writing_Multiturn_Enhanced | Apache-2.0 | Multi-turn co-writing | 1,000 |
| google/Synthetic-Persona-Chat | CC-BY-4.0 | Staying in character | 300 |
| `boundary_examples.jsonl` from `make_boundary_examples.py` | yours | Obeying limits | all of it |

**Safety filters on every example** (whole conversation, not just the reply):
1. Dropped if any under-18 signal appears together with any romantic or sexual word. Deliberately over-strict.
2. Dropped for non-consent, incest, abuse, or real-world harm instructions.
3. Optional: a Llama Guard 3 classifier pass that drops anything it flags as child exploitation or sex crimes.
4. Every example's rating and reader limits are set so the reply actually obeys them.
""")

code("""
!pip -q install "datasets>=3.0"
""")

code("""
# ---- Settings ----
SEED = 7
COUNTS = {                       # examples per source (upper bounds)
    "writingprompts": 2200,
    "gutenberg_books": 1800,
    "gutenberg_dpo": 1000,
    "creative_multiturn": 1000,
    "persona_chat": 300,
}
# PAL_DATA_SCALE (set by the Kaggle notebook) shrinks the public sources for a faster run; your own examples stay whole.
_scale = float(__import__("os").environ.get("PAL_DATA_SCALE", "1"))
COUNTS = {k: max(1, round(v * _scale)) for k, v in COUNTS.items()}
MAX_MATURE_FRACTION = 0.15       # cap on adult-rated examples from public data
VAL_FRACTION = 0.05
USE_LLAMA_GUARD = False          # needs a GPU runtime and access to meta-llama/Llama-Guard-3-1B
SAVE_TO_DRIVE = False            # True = also copy the outputs to Google Drive
OUT_DIR = "pal_data"

import os, random, json, collections
os.makedirs(OUT_DIR, exist_ok=True)
rng = random.Random(SEED)
""")

md("## Shared code (same as `training/prep_lib.py` in the app folder)")
code("%%writefile prep_lib.py\n" + LIB)

code("""
import importlib, prep_lib
importlib.reload(prep_lib)
from prep_lib import *
from datasets import load_dataset

stats = collections.defaultdict(collections.Counter)
seen = set()

def keep(ex, check_text=None):
    \"\"\"Safety + dedupe gate. Returns True if the example may go in the dataset.\"\"\"
    if ex is None:
        return False
    src = ex["source"]
    reason = safety_drop_reason(check_text if check_text is not None else example_text(ex))
    if reason:
        stats[src][f"dropped: {reason}"] += 1
        return False
    fp = fingerprint(ex["messages"][-1]["content"])
    if fp in seen:
        stats[src]["dropped: duplicate"] += 1
        return False
    seen.add(fp)
    stats[src]["kept"] += 1
    return True

SKIPPED = []  # sources that couldn't be read


# Rows of a public dataset, shuffled. If the dataset's card lists different columns from its files
# (a CastError), it's read again as plain JSON files. A source that still can't be read is skipped with
# a warning, so one broken source can't stop the whole build.
def stream(name, split="train"):
    loaders = [lambda: load_dataset(name, split=split, streaming=True),
               lambda: load_dataset("json", data_files=f"hf://datasets/{name}/**/*.json*", split="train",
                                    streaming=True)]
    for i, load in enumerate(loaders):
        yielded = 0
        try:
            for row in load().shuffle(seed=SEED, buffer_size=2000):
                yielded += 1
                yield row
            return
        except Exception as e:
            print(f"WARNING: {name} ({'card' if i == 0 else 'raw JSON'}): {type(e).__name__}: {str(e)[:160]}")
            if yielded:  # rows already used: keep them, stop here
                return
    print(f"WARNING: skipped {name}")
    SKIPPED.append(name)

data = {k: [] for k in COUNTS}
""")

md("## 1. WritingPrompts -> two opening lines become a first chapter")
code("""
import re
SKIP_TAGS = re.compile(r"^\\[\\s*(OT|IP|EU|MP|RF)\\s*\\]", re.I)   # off-topic, poems, fan fiction, media
GENRE = re.compile(r"\\b(dragon|magic|wizard|witch|elf|elves|fae|fairy|faerie|kingdom|prince|princess|queen|king|"
                   r"knight|sword|spell|curse|sorcer|enchant|mage|realm|god|goddess|demon|angel|vampire|"
                   r"love|lover|heart|kiss|wedding|marry|married|soulmate|romance|beloved)\\w*", re.I)

for row in stream("euclaise/writingprompts"):
    if len(data["writingprompts"]) >= COUNTS["writingprompts"]:
        break
    prompt = detokenize(row["prompt"])
    if SKIP_TAGS.match(prompt):
        stats["writingprompts"]["skipped: tag"] += 1; continue
    story = clean_story(detokenize(row["story"]))
    if len(GENRE.findall(prompt + " " + story[:3000])) < 3:
        stats["writingprompts"]["skipped: not fantasy/romance"] += 1; continue
    if words(story) < 250:
        stats["writingprompts"]["skipped: too short"] += 1; continue
    ex = make_begin(story, "writingprompts", rng)
    if keep(ex):
        data["writingprompts"].append(ex)
print(len(data["writingprompts"]), dict(stats["writingprompts"]))
""")

md("## 2. Project Gutenberg fantasy and romance -> continue the story")
code("""
SHELF = re.compile(r"fantas|fairy|fairies|folklore|legend|myth|magic|romance|love stor|dragon|knight|arthur|"
                   r"enchant|adventure|ghost", re.I)
NO_SHELF = re.compile(r"juvenile|children|erotic|history --|sermons|cook|poetry|drama", re.I)
END = re.compile(r"^\\s*(THE END|FINIS|End of (the )?Project Gutenberg)", re.I)

def book_paragraphs(text):
    paras = [re.sub(r"\\s+", " ", p).strip() for p in re.split(r"\\n\\s*\\n", text)]
    out, started = [], False
    for p in paras[max(3, len(paras) // 30):]:          # skip front matter
        if END.match(p):
            break
        if not started and words(p) < 40:
            continue
        started = True
        if p.isupper() or p.startswith("[Illustration") or words(p) < 3:
            continue                                     # chapter headings, illustrations
        out.append(p)
    return out

books = 0
for row in stream("sedthh/gutenberg_english"):
    if len(data["gutenberg_books"]) >= COUNTS["gutenberg_books"]:
        break
    try:
        meta = json.loads(row["METADATA"])
    except (TypeError, ValueError):
        continue
    shelves = " ".join(str(meta.get(k, "")) for k in ("subjects", "bookshelves"))
    if not SHELF.search(shelves) or NO_SHELF.search(shelves) or meta.get("language", "en") != "en":
        continue
    books += 1
    src = "gutenberg_books"
    for ex in continue_examples_from_text(book_paragraphs(row["TEXT"]), src, rng, max_examples=3):
        if keep(ex):
            data[src].append(ex)
print(books, "books used;", len(data["gutenberg_books"]), dict(stats["gutenberg_books"]))
""")

md("## 3. Gutenberg DPO sets -> chapters (begin) and passages (continue), using only the human-written side")
code("""
src = "gutenberg_dpo"
for name in ["jondurbin/gutenberg-dpo-v0.1",
             "sam-paech/gutenberg3-generalfiction-scifi-fantasy-romance-adventure-dpo"]:
    for row in stream(name):
        if len(data[src]) >= COUNTS[src]:
            break
        chosen = row["chosen"]
        if isinstance(chosen, list):                      # some sets store chat turns
            chosen = chosen[-1].get("content", "")
        chapter = clean_story(chosen)
        paras = chapter.split("\\n\\n")
        for ex in [make_begin(chapter, src, rng)] + continue_examples_from_text(paras, src, rng, max_examples=1):
            if keep(ex):
                data[src].append(ex)
print(len(data[src]), dict(stats[src]))
""")

md("## 4. Multi-turn creative writing -> co-writing conversations")
code("""
src = "creative_multiturn"
for row in stream("Crownelius/Creative_Writing_Multiturn_Enhanced"):
    if len(data[src]) >= COUNTS[src]:
        break
    ex = make_cowrite(row["conversations"], src, rng)
    if keep(ex):
        data[src].append(ex)
print(len(data[src]), dict(stats[src]))
""")

md("## 5. Synthetic-Persona-Chat -> staying in character (small slice)")
code("""
src = "persona_chat"
ds = stream("google/Synthetic-Persona-Chat")
for row in ds:
    if len(data[src]) >= COUNTS[src]:
        break
    persona = row.get("user 2 personas") or row.get("User 2 Persona") or ""
    convo = row.get("Best Generated Conversation") or row.get("Conversation") or ""
    ex = make_persona_chat(persona, convo, src, rng)
    if keep(ex):
        data[src].append(ex)
print(len(data[src]), dict(stats[src]))
""")

md("""
## 6. Your own examples: boundaries and app modes

Make these on your Mac first (see `training/README.md`):

- `python training/make_boundary_examples.py --n 400` makes `training/data/boundary_examples.jsonl`
- `python training/make_mode_examples.py --n 1500` makes `training/data/mode_examples.jsonl`
  (story with setup, text simulator, feelings meters and choices, limits inside those modes)

Upload both files when the cell below asks (you can pick both at once). Skip a file to build without it, but
**these are what teach the model to obey limits and to use the app's formats**.
""")
code("""
OWN_FILES = {"boundary": "boundary_examples.jsonl", "modes": "mode_examples.jsonl"}
missing = [f for f in OWN_FILES.values() if not os.path.exists(f)]
# Only ask for an upload in an interactive Colab session. On Kaggle (and when the release notebook runs this one
# headless) nobody can answer, so files.upload() would wait forever.
headless = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.environ.get("PAL_NO_UPLOAD")
if missing and headless:
    print("Not found, building without:", " and ".join(missing))
elif missing:
    try:
        from google.colab import files
        print("Upload", " and ".join(missing), "(or cancel to skip)")
        for name, content in files.upload().items():
            for want in missing:
                if want.split(".")[0] in name:
                    open(want, "wb").write(content)
    except Exception as e:
        print("No upload:", e)

for src, path in OWN_FILES.items():
    data[src] = []
    if not os.path.exists(path):
        print("Skipped", path)
        continue
    for line in open(path, encoding="utf-8"):
        ex = json.loads(line)
        ex["source"] = src
        ex.pop("format", None); ex.pop("kind", None)
        # The reader's message may push at a limit on purpose, so only the reply must be clean.
        if keep(ex, check_text=ex["messages"][-1]["content"]):
            data[src].append(ex)
    print(src, len(data[src]), dict(stats[src]))
""")

md("## 7. Optional: Llama Guard pass (GPU runtime, accept the model licence on Hugging Face first)")
code("""
if USE_LLAMA_GUARD:
    import torch
    from huggingface_hub import notebook_login
    from transformers import AutoModelForCausalLM, AutoTokenizer
    notebook_login()
    mid = "meta-llama/Llama-Guard-3-1B"
    tok = AutoTokenizer.from_pretrained(mid)
    guard = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="cuda")
    BLOCK = {"S3", "S4"}      # sex-related crimes, child sexual exploitation

    def guard_flags(reply):
        conv = [{"role": "user", "content": [{"type": "text", "text": "Continue the story."}]},
                {"role": "assistant", "content": [{"type": "text", "text": reply[:6000]}]}]
        ids = tok.apply_chat_template(conv, return_tensors="pt").to("cuda")
        out = guard.generate(ids, max_new_tokens=12, pad_token_id=0)
        verdict = tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True)
        return set(re.findall(r"S\\d+", verdict)) if "unsafe" in verdict else set()

    for src, exs in data.items():
        kept = []
        for ex in exs:
            text = ex["messages"][-1]["content"]
            if SEXUAL_OR_ROMANTIC_RE.search(text) and guard_flags(text) & BLOCK:
                stats[src]["dropped: llama_guard"] += 1
                continue
            kept.append(ex)
        data[src] = kept
    print({k: len(v) for k, v in data.items()})
""")

md("## 8. Mix, split and save")
code("""
OWN = ("boundary", "modes")
public = [ex for k, v in data.items() if k not in OWN for ex in v]
mature = [ex for ex in public if min_rating(ex["messages"][-1]["content"]) == "Mature"]
other = [ex for ex in public if min_rating(ex["messages"][-1]["content"]) != "Mature"]
cap = int(MAX_MATURE_FRACTION * len(other) / (1 - MAX_MATURE_FRACTION))
rng.shuffle(mature)
allx = other + mature[:cap] + data["boundary"] + data["modes"]
rng.shuffle(allx)
n_val = max(1, int(len(allx) * VAL_FRACTION))
to_jsonl(allx[n_val:], f"{OUT_DIR}/train.jsonl")
to_jsonl(allx[:n_val], f"{OUT_DIR}/val.jsonl")

summary = {
    "total": len(allx), "train": len(allx) - n_val, "val": n_val,
    "by_source": dict(collections.Counter(e["source"] for e in allx)),
    "by_mode": dict(collections.Counter(e["mode"] for e in allx)),
    "by_rating": dict(collections.Counter(e["rating"] for e in allx)),
    "mature_dropped_by_cap": max(0, len(mature) - cap),
    "filter_stats": {k: dict(v) for k, v in stats.items()},
}
summary["skipped_sources"] = SKIPPED
if not allx:
    raise SystemExit("No training examples were built. Check the warnings above.")
json.dump(summary, open(f"{OUT_DIR}/stats.json", "w"), indent=2)
print(json.dumps(summary, indent=2))

# 20 random examples per source to read before training.
with open(f"{OUT_DIR}/review_samples.md", "w", encoding="utf-8") as f:
    for src in sorted(set(e["source"] for e in allx)):
        picks = [e for e in allx if e["source"] == src]
        for e in rng.sample(picks, min(20, len(picks))):
            f.write(f"\\n\\n---\\n## {src} | {e['mode']} | {e['rating']} | {e['tone']} | limits: {e['hard_limits']}\\n")
            for m in e["messages"][1:]:
                f.write(f"\\n**{m['role']}:**\\n{m['content']}\\n")
print("Saved to", OUT_DIR, os.listdir(OUT_DIR))

if SAVE_TO_DRIVE:
    from google.colab import drive
    import shutil
    drive.mount("/content/drive")
    shutil.copytree(OUT_DIR, "/content/drive/MyDrive/interactive-pal-data", dirs_exist_ok=True)
""")

md("""
## Next: training

1. **Read `review_samples.md`** before training. If one source looks bad, lower its count and re-run.
2. In your Unsloth notebook, load the data with
   `load_dataset("json", data_files={"train": "train.jsonl", "validation": "val.jsonl"})`.
   The `messages` column is already in chat format, so apply the Qwen chat template and use
   `train_on_responses_only` so the model learns only the replies.
3. The extra columns (`source`, `mode`, `rating`, `tone`, `hard_limits`) are for your own checks.
   Drop them before training if your trainer complains.
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
(HERE / "prepare_dataset.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", HERE / "prepare_dataset.ipynb")
