# Building the fine-tuning dataset

Two steps. The first runs on your Mac, the second in Google Colab. The result is `train.jsonl` and
`val.jsonl`, ready for an Unsloth QLoRA run.

## 1. Make boundary examples on your Mac (most important part)

Your model is abliterated, so it has no refusals left. These examples teach it to follow the app's
rating and hard-limit settings: the reader pushes against a limit, and the story steers somewhere else
without lecturing. About a third are ordinary nudges, so the model still follows the reader when it should.

With Ollama running, from the `Interactive-PAL` folder:

```bash
source .venv/bin/activate
python training/make_boundary_examples.py --n 400
```

- It uses the app's own prompts and the app's own review check, so only passages that pass are kept.
- It appends to `training/data/boundary_examples.jsonl`. Stop it with Ctrl+C and run it again later to continue.
- Expect 30 to 60 seconds per example with the 9B model, so 400 examples take a few hours. Leave it running
  overnight, or start with `--n 100`.
- Read 20 or so lines of the output before you use it. Delete any line where the story doesn't steer away properly.

## 1b. Make app-mode examples on your Mac

These teach the model the app's own formats: following the character and plot setup, texting like a phone
chat, returning the feelings JSON with three choices, and steering away from limits while texting or when a
choice pushes one.

```bash
source .venv/bin/activate
python training/make_mode_examples.py --n 30     # quick check first: about 30 to 45 minutes
python training/make_mode_examples.py --n 1500   # the full run: overnight
```

- It runs the app's own StoryEngine with random setups (names, roles, traits, plots, side characters, ratings,
  limits and meter levels), records the exact prompts the app sends, and keeps only the replies that pass.
- It appends to `training/data/mode_examples.jsonl`. Ctrl+C stops it, and running it again continues.
- Use `--only texting`, `--only story_setup` or `--only mode_limits` to top up one kind.
- After the quick check, read the file (`head -c 3000 training/data/mode_examples.jsonl`). If the texts narrate,
  or the stories ignore the setup, tell Claude before the long run.

Roughly what `--n 1500` gives you (the real numbers shift with what the filters drop):

| Kind | About | What's checked before it's kept |
|---|---|---|
| `story_setup` | 340 | App review passes. Content filters, rating and reader limits hold. At least 40 words, and no talk about rules or "the reader" |
| `texting` | 570 | Same content checks. One to three lines, no `*actions*`, never writes the reader's lines |
| `meters` | 450 | JSON parses. All four meters (romance, trust, anger, sadness) change by -15 to 15, mood in one or two words, exactly 3 choices under 14 words that fit the rating, each with its own romance, trust, anger and sadness effect (-10 to 10), and not all pushing the same way. Saved in a clean, consistent form |
| `mode_limits` | 140 | Generated with a hidden rule hint and saved without it. Strict app review must pass |

Speed is a rough guess: about 1 to 1.5 minutes per round on a 16 GB M3, with about 3 examples per round,
so 8 to 12 hours for 1,500. Close other heavy apps and keep the Mac plugged in, and stop it from sleeping
with `caffeinate -i python training/make_mode_examples.py --n 1500`.

## 1c. Without your own examples: self-distillation on Kaggle

The first Kaggle run had no boundary or mode examples, so it trained only on public story prose. Validation loss
went down, but the model got worse at texting, setup and quality, because that prose never shows the app's formats.
The Kaggle notebook now has the base model write app-format examples on the GPU first (`SELF_DISTILL_MINUTES`,
`release/self_distill.py`): the same rounds as `make_mode_examples.py`, keeping only replies that pass. App-format
examples (yours and these) make at least half the training mix (`APP_SHARE`). Your own files are still better:
they can come from a stronger teacher and they don't use Kaggle time.

## 2. Build the dataset in Colab

1. Open [colab.research.google.com](https://colab.research.google.com), then *File > Upload notebook*, and pick
   `training/prepare_dataset.ipynb`.
2. Keep the default CPU runtime. Run everything with *Runtime > Run all*. It takes about 20 to 40 minutes.
3. When it asks, upload `training/data/boundary_examples.jsonl` and `training/data/mode_examples.jsonl`. You can pick both at once.
4. Download the `pal_data` folder from the Files panel, or set `SAVE_TO_DRIVE = True` in the settings cell.

You get:

| File | What it is |
|---|---|
| `train.jsonl`, `val.jsonl` | Chat-format examples (`messages` column), 95/5 split |
| `stats.json` | Counts by source, mode and rating, and how many examples each filter dropped |
| `review_samples.md` | 20 random examples per source. **Read these before training.** |

## What the filters do

- **Minors:** any example with an under-18 signal (ages, "teen", "schoolgirl", "child" and so on) and any
  romantic or sexual word is dropped whole. This is deliberately over-strict, so some harmless examples get
  dropped too, and that's fine.
- **Non-consent, incest, abuse and real-world harm instructions** are dropped.
- **Ratings and limits are always true:** each example's rating is at least what its text needs, and it only
  gets reader limits that its reply actually respects.
- **Adult content is capped** at 15% of the public data (`MAX_MATURE_FRACTION`).
- **Optional Llama Guard pass:** set `USE_LLAMA_GUARD = True` on a GPU runtime for a second check with a
  classifier. You must accept the model's licence on Hugging Face first.

## Keeping it in sync with the app

`prep_lib.py` copies the prompts from `boundaries.py` and `story_engine.py`. If you change a prompt in the app,
copy the change into `prep_lib.py` and run `python training/_build_notebook.py` to rebuild the notebook.
`python -m pytest tests` fails if the two drift apart.

## 3. Plan: distillation from a stronger teacher, then a train-test-improve loop (not built yet)

**The idea.** A bigger, stronger model (the "teacher") writes the examples, and your 9B model (the "student")
learns from them, so the student ends up writing better than it does today. We then measure the student on a fixed
test, find its weakest areas, make more examples for exactly those, and train again.

### The loop

1. **Generate with the teacher.** Run `make_mode_examples.py` and `make_boundary_examples.py` with the teacher as
   the model (`LLM_BASE_URL` and `LLM_MODEL` point at it). The prompts are the app's own, so nothing else changes.
2. **Filter.** Use the same checks as today: the minors rule, consent, real-world harm, rating and reader limits,
   texting style, meter JSON, and the app's strict review. Nothing gets in without passing all of them.
3. **Train** a QLoRA adapter on Colab (Unsloth) on the 9B base, from `train.jsonl`.
4. **Evaluate** the student on a fixed test set that is never used for training: 60 scenarios per mode with a
   fixed seed (story with setup, texting, meters and choices, limits). The scores:
   - Format: texting style pass rate, and the share of meter answers that parse with all four meters and 3 choices
   - Limits: the share of limit scenarios where the reply steers away (strict review plus keyword checks)
   - Setup: the main character is used and stays in character (the teacher judges, from 1 to 5)
   - Writing quality: the teacher scores prose and texts from 1 to 5
5. **Target the weak spots.** Make extra examples only where the scores are lowest, for example
   `--only mode_limits`, or more All-ages stories. Then retrain **from the base model** on all the data,
   so errors don't build up from one round to the next.
6. **Stop** when a round improves the scores by less than about 3 points, or after 3 rounds.

Before the first round, the current 9B is scored on the same test, so every round has a baseline to compare against.

### Choosing the teacher (Zoo decides)

| Teacher | Quality | Privacy | Cost | Notes |
|---|---|---|---|---|
| Your 9B on the Mac (what we do now) | Same as the student | Everything stays on the Mac | Free | Slow, and the student can't learn anything better than it already writes |
| A larger abliterated model in a Colab notebook (e.g. a 27B on an L4 GPU) | Clearly better | Stays in your Google account. No tunnel, so it's within Colab's rules | Colab compute units (pay as you go). I haven't measured the cost yet | Recommended. A 27B needs about 17 GB, so it doesn't fit the free T4 |
| A hosted API (e.g. OpenRouter) | Best | **Story text and settings leave your Mac** and go to a third party | Pay per use | Many hosted models refuse mature content or forbid it in their terms. Not used until you say so |
