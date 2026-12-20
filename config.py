"""All settings in one place. Override any of them with environment variables or a .env file.

To switch where the model runs (your Mac, Colab, a hosted API), change LLM_BASE_URL only.
"""
import os
from pathlib import Path


def _load_dotenv(path: Path = Path(__file__).with_name(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# Any OpenAI-compatible server. Ollama on this machine is the default.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")  # Ollama ignores it, but the client needs a value
LLM_MODEL = os.getenv("LLM_MODEL", "sachasayan/interimlabs-huihui-qwen3.5-9b-abliterated:q4_k_m")
# What kind of server LLM_BASE_URL is: auto, ollama, llamacpp or openai. "auto" means Ollama when
# the URL uses port 11434, otherwise a plain OpenAI-style server. Set llamacpp for the Docker deploy,
# so the app asks llama-server to keep and reuse its KV cache (see README, "Prompt cache").
LLM_BACKEND = os.getenv("LLM_BACKEND", "auto").lower()

# Model used to check replies against the reader's boundaries. Empty means the story model.
REVIEW_MODEL = os.getenv("REVIEW_MODEL") or None

# Story generation knobs
STORY_TEMPERATURE = float(os.getenv("STORY_TEMPERATURE", "0.9"))
MAX_PASSAGE_TOKENS = int(os.getenv("MAX_PASSAGE_TOKENS", "450"))
FIRST_PASSAGE_WORDS = int(os.getenv("FIRST_PASSAGE_WORDS", "200"))  # opening scene
PASSAGE_WORDS = int(os.getenv("PASSAGE_WORDS", "150"))  # each later part

# Qwen 3.x "thinks" silently before writing, which makes every reply much slower.
# "none" turns it off on Ollama. Set THINKING=default to leave the model's own setting.
THINKING = os.getenv("THINKING", "none")
RECENT_PASSAGES_IN_PROMPT = int(os.getenv("RECENT_PASSAGES_IN_PROMPT", "6"))
SUMMARIZE_EVERY = int(os.getenv("SUMMARIZE_EVERY", "6"))
MAX_REWRITES = int(os.getenv("MAX_REWRITES", "2"))
REVIEW_MAX_TOKENS = int(os.getenv("REVIEW_MAX_TOKENS", "80"))

# Romance / trust / mood meters and suggested choices: one short extra call per reply.
METERS = os.getenv("METERS", "on").lower() not in ("off", "0", "false", "no")
METERS_MAX_TOKENS = int(os.getenv("METERS_MAX_TOKENS", "500"))  # four meters for each person plus three choices

# Example SQL database for saved stories and 👍/👎 feedback (db.py). SQLite file by default;
# set a Postgres URL to keep them across restarts of a hosted app, or "off" to save nothing.
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{Path(__file__).with_name('data') / 'pal.db'}"
