"""App-format training examples made on the GPU by the base model itself, and the training mix.

Why: the first Kaggle run trained only on public story prose (Gutenberg, WritingPrompts, co-writing chats),
because no boundary or mode examples were attached. That prose never shows the app's texting prompt, the
character-setup block or the feelings JSON, so the adapter pulled the model away from those formats: validation
loss went down (the validation set was the same prose) while texting style, setup and quality scores fell.

`generate` fixes the missing half without anything from the Mac: it runs the same rounds as
training/make_mode_examples.py (story with setup, texting, feelings meters, limits inside a mode) with the base
model, and keeps only replies that pass every filter and the app's own review. Training on the base model's own
passing replies (rejection sampling) reinforces what it already does right in the app's formats, instead of
teaching it a different style.

`mix` then makes sure these app-format examples are a real share of what the adapter sees.
"""
from __future__ import annotations

import collections
import random
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

APP_SOURCES = ("boundary", "modes", "self_distill")  # examples written in the app's exact prompts


def generate(client, *, minutes: float, until: float | None = None, seed: int = 99, max_examples: int = 0,
             log: Callable[[str], None] = print) -> tuple[list[dict], dict]:
    """Make app-format examples with `client` (anything with .chat) for at most `minutes`, or until `until`
    (a time.time() value), whichever comes first. Returns (examples, counts of what was kept and dropped)."""
    import config
    import make_mode_examples as mm

    end = time.time() + minutes * 60
    if until is not None:
        end = min(end, until)
    saved = (config.METERS, config.METERS_MAX_TOKENS, config.MAX_REWRITES)
    config.METERS = True
    config.METERS_MAX_TOKENS = max(config.METERS_MAX_TOKENS, 500)
    config.MAX_REWRITES = 0  # keep the model's first reply: a rewrite would train on text the review had to fix
    rng = random.Random(seed)
    counts: collections.Counter = collections.Counter()
    out: list[dict] = []
    rounds = 0
    try:
        while time.time() < end and not (max_examples and len(out) >= max_examples):
            rounds += 1
            kind = rng.choices(list(mm.WEIGHTS), weights=list(mm.WEIGHTS.values()))[0]
            try:
                examples = mm.ROUNDS[kind](client, rng, counts)
            except Exception as exc:  # one bad round shouldn't end the step
                counts[f"error: {type(exc).__name__}"] += 1
                continue
            for ex in examples:
                ex["source"] = "self_distill"
                ex.pop("format", None)
                ex.pop("kind", None)
                counts[ex["mode"]] += 1
            out += examples
            if rounds % 5 == 0:
                log(f"self-distill: {len(out)} examples after {rounds} rounds "
                    f"({sum(v for k, v in counts.items() if k.startswith(('dropped', 'error')))} dropped)")
    finally:
        config.METERS, config.METERS_MAX_TOKENS, config.MAX_REWRITES = saved
    if max_examples:
        out = out[:max_examples]
    counts["rounds"] = rounds
    return out, dict(counts)


def mix(sources: list[str], *, train_limit: int = 0, app_share: float = 0.5, max_repeat: int = 4,
        seed: int = 7) -> tuple[list[int], dict]:
    """Which training rows to use, as indices into `sources` (one source name per row). Repeats are allowed.

    App-format rows (APP_SOURCES) are always kept. Public rows fill up to `train_limit` (0: no limit). If the
    app-format rows are then less than `app_share` of the mix, they are repeated (at most `max_repeat` times
    each) and public rows are dropped, until they are. Returns (indices, a summary for the logs)."""
    app = [i for i, s in enumerate(sources) if s in APP_SOURCES]
    public = [i for i, s in enumerate(sources) if s not in APP_SOURCES]
    rng = random.Random(seed)
    rng.shuffle(public)
    total = train_limit or len(sources)
    if train_limit:
        public = public[:max(0, train_limit - len(app))]
    repeat = 1
    if app and app_share > 0:
        # smallest repeat r with r*A / (r*A + P) >= share, with P the public rows that still fit beside them
        while repeat < max_repeat:
            pub = min(len(public), max(0, total - repeat * len(app))) if train_limit else len(public)
            if repeat * len(app) >= app_share * (repeat * len(app) + pub):
                break
            repeat += 1
        if train_limit:
            public = public[:max(0, total - repeat * len(app))]
        # still short after the most repeats: drop public rows to reach the share
        max_public = int(repeat * len(app) * (1 - app_share) / app_share) if app_share < 1 else 0
        public = public[:max_public]
    keep = app * repeat + public
    rng.shuffle(keep)
    summary = {"app_examples": len(app), "app_repeat": repeat, "public_examples": len(public), "total": len(keep),
               "app_share": round(len(app) * repeat / len(keep), 3) if keep else 0.0}
    return keep, summary
