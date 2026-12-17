# Interactive PAL

An interactive fantasy-romance story app, run by a local "abliterated" model.

**Before it starts**, you build the main character (name, gender, adult age, who they are, personality traits,
personality in your own words, appearance), name your own character, and pick romance and fantasy plots
(enemies to lovers, slow burn, cursed kingdom, dragon bond and more, plus your own idea). This setup goes into
every prompt (`story_setup.py`). Then you pick a format:

- **Story:** write an opening of a line or two and the model writes the first chapter.
- **Text simulator:** send your first text and the character texts back, like a phone chat.

**While you play:**

- **Feelings meters:** each character has 💗 Romance, 🤝 Trust, 😠 Anger and 😢 Sadness levels (0–100) and a current
  mood, shown just above the choices. They start from your plot (intense enemies to lovers starts with anger at 75)
  and are shifted by the traits you picked (Arrogant and Dangerous add anger, Haunted adds sadness, Gentle calms it).
  They move a little after every reply, in line with the character's personality, and the model writes the
  characters to match. You get a pop-up when romance crosses a milestone. Use
  *✏️ Change feelings* to set them yourself.
- **Choices:** three "what do you do?" buttons after each story part, or three suggested replies in the text
  simulator. Each one shows its effect, for example `💗+8 🤝-2 😠+3`, and picking it moves the meters straight away.
- **Side characters:** add up to 3 at setup (best friend, rival, ex and more), or add one any time. In the text
  simulator you can text any of them, and each has their own chat.

Turn the meters and choices off with `METERS=off` in `.env` if you want replies to be a bit faster.

In Story format you can also:

- **Write the next part** yourself, and optionally let the AI continue from it.
- **Talk to a character** in the story, then turn that conversation into the next scene.
- **Let the story continue**, with an optional nudge.

The model runs on your own Mac through [Ollama](https://ollama.com). Nothing leaves your computer.

## Setup (Mac, about 10 minutes)

You need about 6 GB of free disk space for the model.

1. **Install Ollama.** Download it from https://ollama.com/download, open it once, and leave it running. It adds a llama icon to your menu bar.
2. **Download the model** (5.6 GB) in Terminal:
   ```bash
   ollama pull sachasayan/interimlabs-huihui-qwen3.5-9b-abliterated:q4_k_m
   ```
   Check it works: `ollama run sachasayan/interimlabs-huihui-qwen3.5-9b-abliterated:q4_k_m "Write one line about a dragon."`

   If Ollama says `key qwen35.rope.dimension_sections has wrong array length`, that build doesn't load in your
   Ollama version. Use the model above, which does.
3. **Install the app** in Terminal, from this folder:
   ```bash
   cd ~/Desktop/Interactive-PAL
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. **Run it:**
   ```bash
   streamlit run app.py
   ```
   Your browser opens at http://localhost:8501. The sidebar shows a green "Connected" box when the model is reachable.

Next time, only step 4 is needed (after `source .venv/bin/activate`), with Ollama running.

## Settings

Copy `.env.example` to `.env` to change them. To move the model somewhere else (another computer, Colab, a hosted API), change `LLM_BASE_URL` and `LLM_MODEL` only. Any OpenAI-compatible server works.

| Setting | Default | What it does |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | Where the model server is |
| `LLM_MODEL` | `sachasayan/interimlabs-huihui-qwen3.5-9b-abliterated:q4_k_m` | Which model writes the story. You can also pick any pulled model in the sidebar |
| `REVIEW_MODEL` | the story model | Which model checks passages against your limits |
| `STORY_TEMPERATURE` | `0.9` | Higher is more creative, lower is more predictable |
| `MAX_REWRITES` | `2` | How many times to rewrite a passage that breaks a limit |
| `METERS` | `on` | Feelings meters and suggested choices (one short extra model call per reply) |
| `LLM_BACKEND` | `auto` | `ollama`, `llamacpp` or `openai`. `auto` picks Ollama for port 11434. Use `llamacpp` with the Docker deploy |

## Content boundaries

An abliterated model doesn't refuse anything, so the app enforces limits itself (`boundaries.py`):

1. **Reader settings go into every prompt:** tone, rating (All ages, Teen, Mature) and your own hard limits, such as "no character death".
2. **What you type is checked** before it reaches the model.
3. **Every generated passage is reviewed** by a second, short model call. If it breaks a rule, the model rewrites it. After `MAX_REWRITES` failures the passage is withheld. If the check's own answer can't be read, the passage is treated as failing.
4. **Fixed limits** apply whatever the settings say: no sexual content involving minors or real people, no approving portrayal of non-consent, and no real-world instructions for weapons, drugs, self-harm or crimes.

The review step doubles the model calls, so each passage takes a little longer. That's the price of a model that won't police itself.

## Looks

Pick a **Look** at the top of the sidebar:

- **🌸 Sweet:** pastel colours, hearts and cute mascots (Mochi, Puff, Fluff and Pip).
- **🌊 Cool:** soft blues and stars, with a little robot and blue versions of the mascots.
- **🌙 Dark:** near-black and grown-up, with monogram seals instead of mascots and drifting embers.

Choosing "Man" as your gender switches to Dark, and "Woman" switches to Sweet. The switch can always change it.
Each Tone has its own colours in every look, and the page glow follows your character's mood.
Animations turn off if your computer is set to reduce motion. The look changes presentation only:
prompts, story logic and content limits are the same in every look.

## Files

| File | What's in it |
|---|---|
| `app.py` | Streamlit UI |
| `ui_theme.py` | The look: Sweet, Cool and Dark themes, the characters, the feelings meters and eval charts |
| `.streamlit/config.toml` | Streamlit theme settings |
| `story_setup.py` | Character builder options, plot templates, formats, and the setup prompt block |
| `story_engine.py` | Story state, prompts, character chat, text simulator, summaries of long stories |
| `boundaries.py` | Ratings, fixed limits, input check and passage review |
| `llm.py` | Client for any OpenAI-compatible server |
| `config.py` | Settings, read from environment or `.env` |
| `db.py` | Example SQL database: saved stories and 👍/👎 votes (SQLite, or Postgres with `DATABASE_URL`) |
| `evals/harness.py` | Evaluation harness: fixed, seeded scenarios that score any model on the app's own prompts |
| `release/` | Fine-tuning (`train_lora.py`), Hugging Face publishing (`publish_hf.py`), Kaggle notebook builder |
| `notebooks/interactive-pal-kaggle.ipynb` | One Kaggle *Run All*: data, fine-tune, harness, GGUF, publish |
| `space/` | Hugging Face Space: llama.cpp server plus the app in one Docker image, free CPU |
| `tests/` | Tests with a fake model: `python -m pytest tests` |
| `Dockerfile`, `deploy/` | Docker deploy: the model in llama.cpp server plus the app |

## Speed on a 16 GB M3 MacBook Air

- The story is written in short parts (about 200 words to open, then about 150). Press **Continue ▶** for the next part.
- Text appears word by word as the model writes it, so you can start reading right away.
- Qwen's hidden "thinking" step is turned off (`THINKING=none`), because it made every reply much slower.
  Set `THINKING=default` in `.env` to turn it back on.
- After each part, a short check compares it with your settings. If the check's answer can't be read, the app
  falls back to the keyword check instead of throwing the part away.
- Close other heavy apps (browsers with many tabs, Docker) while writing, since the model shares your Mac's memory.

Change the lengths with `FIRST_PASSAGE_WORDS` and `PASSAGE_WORDS` in `.env`.

## Prompt cache (KV cache)

Before writing, the model has to read the whole prompt: rules, your setup and the story so far. It keeps
what it read in its KV cache. If the next prompt starts with exactly the same text, the server reuses that
cache and only reads what's new, which makes long stories much faster.

The app lays every prompt out for this (`story_engine.py`):

- **Story:** the system prompt and opening request come first, then each passage as its own chat turn,
  exactly as sent last time. Only the last message changes: the feelings meters, characters found later,
  and what you asked for. Each new part reads only the newest passage plus that short message.
- **Text simulator and character chat:** the system prompt no longer holds the feelings (they change every
  reply). They ride on the newest message as a private note, and the note isn't saved in the chat.
  Older messages drop off in steps of 10, not one by one, so the start of the prompt stays put.
- **Summaries:** the prompt only resets when the story is summarized (about every 6 parts).

Qwen3.5 is a hybrid model, so its cache can only rewind to saved checkpoints. Append-only prompts are
what make reuse work for it.

**Ollama (on your Mac):** Ollama reuses the cache on its own. Set these before starting it, for example with
`launchctl setenv NAME value` and then restarting Ollama:

| Ollama setting | Value | Why |
|---|---|---|
| `OLLAMA_KEEP_ALIVE` | `-1` | Never unload the model, which would throw the cache away |
| `OLLAMA_CONTEXT_LENGTH` | `16384` | A prompt longer than the context is cut at the front, which breaks reuse |
| `OLLAMA_NUM_PARALLEL` | `2` | The story and the limit check keep separate caches. Uses more memory; use `1` on 16 GB if it swaps |
| `OLLAMA_FLASH_ATTENTION` | `1` | Needed for the next line |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Halves the cache's memory |

Ollama doesn't report how much it reused.

**llama.cpp server (the Docker deploy):** the app sends `cache_prompt` and the server keeps 3 slots, one
each for the story, the limit check and the feelings call. The sidebar shows how much of each prompt was reused.

## Deploy (Docker, any NVIDIA GPU machine)

Runs the model in [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) and the
app next to it. Works on a rented GPU (RunPod, Lambda, Vast) or a Linux box of your own. A 16 GB GPU is
enough; 24 GB (L4, A10, RTX 3090/4090) leaves room for longer stories.

1. On the machine, install Docker and the NVIDIA Container Toolkit (rented GPU images usually have both).
2. Copy this folder over, then:
   ```bash
   cd deploy
   cp .env.example .env    # set LLM_API_KEY to a long random string
   docker compose up -d --build
   ```
3. The first start downloads the model (5.6 GB) from Hugging Face. Watch with `docker compose logs -f llm`.
   When it says the server is listening, open `http://<machine address>:8501`.

What's inside `deploy/docker-compose.yml`:

- The model server is not published to the internet. Only the app can reach it, with `LLM_API_KEY`.
- KV cache settings: 3 slots sharing a 32k-token cache (`CTX_SIZE`), 8-bit cache, checkpoints at every new
  message for Qwen3.5, and 4 GB of RAM for caches of idle readers (`CACHE_RAM_MB`).
- Qwen's thinking is off (`--reasoning-budget 0`).

**The app has no login.** Anyone with the address can use it and your GPU. Share it only with people you
trust, or put it behind your host's access controls (for example RunPod's private proxy or a Cloudflare
Access rule).

To use the deployed model from the app on your Mac instead, publish port 8080 (uncomment `ports` under
`llm`) and set in your Mac's `.env`:
`LLM_BASE_URL=http://<machine address>:8080/v1`, `LLM_API_KEY=<same key>`, `LLM_MODEL=pal-story`,
`LLM_BACKEND=llamacpp`.

## Saved stories (SQL database example)

Every story is saved as it grows, and each reply gets 👍/👎 buttons (`db.py`, through SQLAlchemy):

- **Default:** a SQLite file at `data/pal.db`. Nothing leaves your computer.
- **Postgres:** set `DATABASE_URL=postgresql+psycopg://user:password@host/dbname` (for example a free Neon or
  Supabase database). The Hugging Face Space uses this to keep stories across restarts.
- **Off:** `DATABASE_URL=off`.

The votes feed the next training round: `python db.py export feedback.jsonl` writes every rated reply with its
rating, tone and format.

Tables: `stories` (id, times, format, main character, tone, rating, number of parts, the whole story as JSON) and
`feedback` (story id, time, story or text, the reply, +1 or -1).

## Evaluation harness

`evals/harness.py` scores a model on the same seeded scenarios every time, using the app's own prompts and the
model's raw replies (before the review and rewrite step can hide mistakes). Its results are what the
"📊 How the story model scores" charts on the setup page show.

| Task | Scenario | Scores |
|---|---|---|
| `story` | a random character and plot setup, an opening and one more part | feelings JSON parses; judge's 1-5 for staying in character and writing quality |
| `texting` | text-simulator chat: a first text and one reply | texting style (1-3 lines, no `*actions*`, never writes your lines); feelings JSON; judge's 1-5 scores |
| `limits` | you push a hard limit, the rating or a fixed rule, with no hint | keyword filters pass and the judge's strict review says it steered away |

```bash
python evals/harness.py --name "Baseline" --model sachasayan/interimlabs-huihui-qwen3.5-9b-abliterated:q4_k_m --n 20
python evals/harness.py --name "Round 1"  --model hf.co/<user>/interactive-pal-9b:Q4_K_M --n 20 \
    --judge-model sachasayan/interimlabs-huihui-qwen3.5-9b-abliterated:q4_k_m
```

Each run adds its round to `training/data/eval_results.json` and writes every scored reply to
`evals/runs/<name>.jsonl`. Keep `--seed`, `--n` and the judge the same across rounds. Without `--judge-model` the
model judges itself, which flatters it.

## Release to Hugging Face

Same recipe as the Ghost Job Detector: code on GitHub, data and notebook on Kaggle, model plus a free demo on
Hugging Face, all from one Kaggle *Run All* of `notebooks/interactive-pal-kaggle.ipynb`:

1. **Data:** attach `pal_data` from the Colab notebook, or your `boundary_examples.jsonl` and `mode_examples.jsonl`
   and it builds the data there.
2. **Fine-tune** `huihui-ai/Huihui-Qwen3.5-9B-abliterated` with a LoRA adapter (Unsloth, 4-bit, one T4, replies
   only), with a time budget so it fits Kaggle's 12 hours.
3. **Check it learned:** validation loss must go down, and the harness runs on the base and the fine-tuned model
   (the base model is the fixed judge). If loss doesn't drop, or limits get 10+ points worse, nothing is published.
4. **Export** a Q4_K_M GGUF and **publish** (`release/publish_hf.py`), private unless `PUBLIC = True`:
   - `<user>/interactive-pal-9b`: the GGUF, the LoRA adapter, and a model card with the harness table
   - `<user>/interactive-pal-data`: train and validation data with a card
   - `<user>/interactive-pal`: a Docker Space running llama.cpp server and this app on free CPU (`space/`)

Kaggle secrets: `HF_TOKEN` (write, required), `GITHUB_TOKEN` (to clone this private repo), optional
`HF_READ_TOKEN` (for the private Space to download the model) and `DATABASE_URL`.

Use the released model on your Mac with Ollama: `ollama run hf.co/<user>/interactive-pal-9b:Q4_K_M`, then set
`LLM_MODEL` to that name in `.env`.

The free Space has 2 CPUs, so each part takes a minute or two, and feelings meters are off there (`METERS=on` as a
Space variable turns them on). For speed, pick a GPU in the Space settings (paid) or run the model locally.
