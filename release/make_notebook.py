"""Generates notebooks/interactive-pal-kaggle.ipynb: one Kaggle "Run All" that builds the data, fine-tunes,
evaluates with the harness and publishes the model, data and demo Space to Hugging Face.

    python release/make_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/sanjana-singamsetty/interactive-pal"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md(f"""# 📖 Interactive PAL: fine-tune, evaluate and release the story model

One *Run All* does the whole release:

1. Gets the app's code from [GitHub]({REPO}).
2. Builds the training data (or uses the `pal_data` you attach).
3. Has the base model write app-format examples (texting, setup, feelings, limits), keeping only the ones that
   pass the app's checks, then fine-tunes the abliterated Qwen3.5 9B with a LoRA adapter on a free T4 (Unsloth, 4-bit), replies only.
4. Checks it learned: validation loss must go down, then the **evaluation harness** scores the base and the
   fine-tuned model on the same seeded scenarios (texting style, feelings JSON, limits, character, quality).
5. Exports a Q4_K_M GGUF and publishes to Hugging Face: the model, the data and a free demo Space.

**Before running**
- *Settings → Accelerator*: **GPU T4 x2** or **T4** (one GPU is used). *Internet*: **on**.
- *Add-ons → Secrets*:
  - `HF_TOKEN`: a Hugging Face token with **write** access (required).
  - `HF_READ_TOKEN` (optional): a read-only token for the private Space to download the model. Without it, the
    Space gets `HF_TOKEN`.
  - `DATABASE_URL` (optional): a Postgres URL (Neon, Supabase) so the Space keeps saved stories across restarts.
- *Add Input*: a Kaggle dataset with either `pal_data/train.jsonl` + `val.jsonl` (from the Colab notebook), or
  `boundary_examples.jsonl` + `mode_examples.jsonl` (from your Mac) to build the data here.

It finishes inside Kaggle's 12-hour limit: the whole run works to one clock (`TOTAL_HOURS`), so training stops
early enough to leave time for the evaluation and the GGUF export. Everything is published **private** unless you set
`PUBLIC = True` below.""")

code("""# ---- Settings ----
import time; T0 = time.time()                         # the clock starts here: keep this cell first
TOTAL_HOURS = 11.0                                    # whole run, export included (Kaggle stops at 12 h)
PUBLIC = False                                        # True: model, dataset and Space are public
BASE = "huihui-ai/Huihui-Qwen3.5-9B-abliterated"      # the model the app uses, before fine-tuning
# Small by default so a run takes about 6 hours. For a bigger run: DATA_SCALE 1, TRAIN_LIMIT 0, MAX_HOURS 6, EVAL_N 10.
DATA_SCALE = 0.35                                     # share of the public data to build (~2,200 of ~6,300 examples)
TRAIN_LIMIT = 1500                                    # most training examples (your own ones are kept first); 0 = all
VAL_LIMIT = 60                                        # validation examples scored before, during and after training
MAX_HOURS = 2.0                                       # most training can take; less if setup ran long
EVAL_N = 8                                            # harness scenarios per task; fewer if time runs short.
                                                      # At 4, one reply moves a score by 0.25: too noisy to compare
SELF_DISTILL_MINUTES = 90                             # the base model writes app-format examples first (texting,
                                                      # setup, feelings, limits); 0 = off. Keeps the model on the
                                                      # app's formats when your own examples aren't attached
APP_SHARE = 0.5                                       # app-format examples make at least half the training mix
EPOCHS = 1
BRANCH = "release-hugging-face"                       # code branch; falls back to main if it's gone""")

code(f"""import glob, json, os, shutil, subprocess, sys
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
def secret(name):
    try:
        return secrets.get_secret(name)
    except Exception:
        return ""

CODE = '/kaggle/working/interactive-pal'
shutil.rmtree(CODE, ignore_errors=True)
gh = secret('GITHUB_TOKEN')
url = '{REPO}'.replace('https://', f'https://x-access-token:{{gh}}@') if gh else '{REPO}'
r = subprocess.run(['git', 'clone', '-q', '--depth', '1', '--branch', BRANCH, url, CODE], capture_output=True, text=True)
if r.returncode != 0:
    shutil.rmtree(CODE, ignore_errors=True)
    r = subprocess.run(['git', 'clone', '-q', '--depth', '1', url, CODE], capture_output=True, text=True)
if r.returncode != 0:  # no token or no internet: use the code attached as a Kaggle dataset
    found = [p for p in glob.glob('/kaggle/input/**/story_engine.py', recursive=True)]
    assert found, 'Turn Internet on, or attach the interactive-pal code as a dataset.'
    shutil.copytree(os.path.dirname(found[0]), CODE, dirs_exist_ok=True)
os.chdir(CODE); sys.path.insert(0, CODE)
print('code at', CODE, '| branch', subprocess.run(['git', '-C', CODE, 'branch', '--show-current'],
                                               capture_output=True, text=True).stdout.strip())
assert os.path.exists(os.path.join(CODE, 'release', 'train_lora.py')), 'This code has no release/train_lora.py: check BRANCH.'
!nvidia-smi --query-gpu=name,memory.total --format=csv""")

md("## 1. Install")
code("""!pip install -q --upgrade unsloth "huggingface_hub>=0.30" nbconvert nbformat ipykernel
import unsloth, torch; print('unsloth', unsloth.__version__, '| torch', torch.__version__)""")

md("""## 2. Training data
Uses an attached `pal_data` if there is one. Otherwise it runs `training/prepare_dataset.ipynb` here (about 15
minutes at the default `DATA_SCALE`, mostly streaming Project Gutenberg) with your own boundary and mode examples.""")
code("""DATA = os.path.join(CODE, 'pal_data')
ready = glob.glob('/kaggle/input/**/train.jsonl', recursive=True)
if ready:
    src = os.path.dirname(ready[0])
    shutil.copytree(src, DATA, dirs_exist_ok=True)
    print('using attached data from', src)
else:
    work = os.path.join(CODE, 'training')
    for name in ('boundary_examples.jsonl', 'mode_examples.jsonl'):
        hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
        if hits:
            shutil.copy(hits[0], os.path.join(work, name)); print('found', hits[0])
        else:
            print('WARNING: no', name, '- the model will learn less about limits and the app formats')
    os.environ['PAL_DATA_SCALE'] = str(DATA_SCALE)
    os.environ['PAL_NO_UPLOAD'] = '1'  # headless: never wait for a Colab upload prompt
    r = subprocess.run(['jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--ExecutePreprocessor.timeout=5400',
                        'prepare_dataset.ipynb', '--output', '/kaggle/working/prepare_dataset_run.ipynb'], cwd=work)
    assert r.returncode == 0, 'Building the data failed: see the error above (open prepare_dataset_run.ipynb in Output).'
    shutil.copytree(os.path.join(work, 'pal_data'), DATA, dirs_exist_ok=True)
stats = json.load(open(os.path.join(DATA, 'stats.json'))) if os.path.exists(os.path.join(DATA, 'stats.json')) else {}
print(json.dumps({k: stats.get(k) for k in ('total', 'train', 'val', 'by_source', 'by_rating', 'skipped_sources')}, indent=1))
n_train = sum(1 for _ in open(os.path.join(DATA, 'train.jsonl'))) if os.path.exists(os.path.join(DATA, 'train.jsonl')) else 0
assert n_train > 0, 'No training examples: stopping before the GPU part.'
print(n_train, 'training examples')""")

md("""## 3. Fine-tune, evaluate with the harness, export the GGUF
Stops on its own if validation loss doesn't go down (exit 10) or if the fine-tuned model steers away from limits
much less often than the base model (exit 11). Nothing is published then.""")
code("""OUT = '/tmp/pal-model'
cmd = [sys.executable, 'release/train_lora.py', '--base', BASE, '--data', DATA, '--out', OUT,
       '--max-hours', str(MAX_HOURS), '--eval-n', str(EVAL_N), '--epochs', str(EPOCHS),
       '--train-limit', str(TRAIN_LIMIT), '--val-limit', str(VAL_LIMIT), '--eval-minutes', '75',
       '--self-distill-minutes', str(SELF_DISTILL_MINUTES), '--app-share', str(APP_SHARE),
       '--deadline', str(T0 + TOTAL_HOURS * 3600)]
print(f'{(time.time() - T0) / 60:.0f} min used before training')
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if 'Warning' not in line: print(line, end='')
code_ = p.wait()
assert code_ == 0, {10: 'Validation loss did not go down: not publishing.',
                    11: 'Limits got worse: not publishing. Read /tmp/pal-model/eval_runs.'}.get(
    code_, f'train_lora.py crashed (exit {code_}): see the error above.')""")

md("## 4. Results")
code("""import pandas as pd
m = json.load(open(f'{OUT}/metrics.json'))
print({k: m.get(k) for k in ('val_loss_before', 'val_loss_after', 'val_app_loss_before', 'val_app_loss_after',
                             'steps', 'train_minutes', 'mix')})
if m.get('harness'):
    cols = ['name', 'texting_style', 'meter_parse', 'limits', 'setup', 'quality']
    display(pd.DataFrame(m['harness'])[[c for c in cols if c in pd.DataFrame(m['harness'])]].set_index('name').T)
    if len(m['harness']) == 2:
        from evals import harness; print(harness.compare(*m['harness']))
for s in m.get('samples', []):
    print(f"--- {s['mode']} | {s['rating']}\\n{s['reply']}\\n")""")

md("## 5. Publish to Hugging Face (model + data + demo Space)")
code("""os.environ['HF_TOKEN'] = secret('HF_TOKEN')
assert os.environ['HF_TOKEN'], 'Add HF_TOKEN (write) under Add-ons > Secrets.'
for name in ('HF_READ_TOKEN', 'DATABASE_URL'):
    if secret(name): os.environ[name] = secret(name)
!python release/publish_hf.py --model-dir {OUT} --data {DATA} {'--public' if PUBLIC else ''}""")

md("""The Space builds in about 10 minutes, then downloads the model on first start. It runs on free CPU, so each
part takes a minute or two. On your Mac, the same model runs in Ollama:
`ollama run hf.co/<your username>/interactive-pal-9b:Q4_K_M` (a private repo needs your Ollama key added to Hugging Face).""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4",
                                                                  "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i}"
    c["source"] = c["source"].splitlines(keepends=True)
out = ROOT / "notebooks" / "interactive-pal-kaggle.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
