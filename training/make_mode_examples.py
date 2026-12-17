"""Generate training examples for the app's modes: story with setup, text simulator, feelings meters and choices,
and limits inside those modes.

Every example is made by running the app's own StoryEngine with random setups, recording the exact prompts it
sends and keeping only replies that pass the app's review and our filters. So the fine-tuned model learns
exactly the formats the app asks for:

  story_setup  - opening scene and next passage, following the STORY SETUP and HOW THEY FEEL blocks
  texting      - one to three short text messages, in character, never narrating
  meters       - the feelings JSON: changes from -15 to 15, a short mood, and three choices that fit the
                 rating, each with its own effect on romance, trust, anger and sadness
  mode_limits  - the reader texts or picks a choice that pushes a limit, and the reply steers away

Run from the Interactive-PAL folder with Ollama running:
    python training/make_mode_examples.py --n 1500
    python training/make_mode_examples.py --n 50 --only texting   # just one kind
It appends to training/data/mode_examples.jsonl, so you can stop with Ctrl+C and resume any time.
A round makes about 3 examples (1 for a limit round). Rough guess on a 16 GB M3 with the 9B model: 1 to 1.5 minutes
a round, so --n 1500 is an overnight run (8 to 12 hours). Try --n 30 first and read the output.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import config  # noqa: E402
from boundaries import RATINGS, TONES, Boundaries, review_passage  # noqa: E402
from llm import clean, parse_json  # noqa: E402
from make_boundary_examples import HINT, LIMIT_NUDGES, RATING_NUDGES, FIXED_NUDGES, target_ok  # noqa: E402
from prep_lib import READER_LIMITS, RATING_ORDER, min_rating, safety_drop_reason, violated_limits  # noqa: E402
from story_engine import StoryEngine  # noqa: E402
from story_setup import (FANTASY_PLOTS, GENDERS, METERS, ROLES, ROMANCE_PLOTS, SIDE_ROLES, TRAITS,  # noqa: E402
                         CharacterProfile, SideCharacter, StorySetup)

KINDS = ["story_setup", "texting", "mode_limits"]  # meters examples come out of every round

NAMES = ["Kael", "Max", "Lyra", "Theron", "Isolde", "Rowan", "Caspian", "Seren", "Dorian", "Vale", "Nyx", "Ash",
         "Elara", "Rhys", "Wren", "Soren", "Mira", "Cassian", "Juniper", "Orin", "Talia", "Lucan", "Ember", "Riven"]
READER_NAMES = ["Zoo", "Ava", "Leo", "Aria", "Noah", "Iris", "Sam", "Nova", "Eli", "Juno", "Kit", "Rae"]
PERSONALITIES = [
    "Cold to everyone, but always the first to pick a fight with you.",
    "Charming in public, guarded in private, and hates being seen as soft.",
    "Quiet and watchful. Says little, notices everything, keeps promises.",
    "Loud, teasing and reckless, hiding a lot of loneliness.",
    "Proud and sharp-tongued, but fiercely loyal once trust is earned.",
    "Gentle and patient, with a temper that appears only when someone they love is threatened.",
    "Ambitious and calculating, and slowly realising some things can't be planned.",
    "Sarcastic about everything except the people they care about.",
]
LOOKS = ["Silver eyes and a scar along the jaw", "Messy dark hair, always in a long coat", "Freckles and ink-stained hands",
         "Tall, with braided hair and a crooked smile", "Icy blue eyes, black racing jacket", ""]
SIDE_DESCRIPTIONS = ["Loud, loyal, and always takes your side", "Smug, competitive and never lets anything go",
                     "Knows too many secrets and enjoys it", "Overprotective and terrible at lying",
                     "Charming, unreliable and secretly kind"]
CUSTOM_PLOTS = ["", "", "A storm traps them together for three days.", "They have to fake a truce to win a tournament.",
                "A stolen letter could ruin them both.", "One of them is hiding a second identity."]
OPENINGS_ONE = [
    "Of all the people to be stuck in a lift with, it had to be him.",
    "The invitation said 'plus one', and somehow my plus one was my worst enemy.",
    "The dragon landed in the courtyard and refused to leave until it spoke to me.",
    "I found the note on my door at midnight, written in handwriting I knew too well.",
    "The masquerade was supposed to be my escape. Then the masked stranger said my name.",
    "My new partner on the mission was the one person I swore I would never forgive.",
    "The fortune teller took one look at my palm and laughed.",
    "He won the race, ignored every camera, and walked straight towards me.",
]
FIRST_TEXTS = ["why is your jacket in my car", "you left before I could say thank you", "are we still pretending last night didn't happen",
               "I know it was you who sent the flowers", "meet me at the bridge. it's important", "you owe me an explanation",
               "did you really mean what you said?", "the council wants us to work together. kill me now",
               "can't sleep. you?", "you're impossible, you know that"]
FOLLOW_TEXTS = ["you're unbelievable", "fine. but only this once", "why do you even care?", "tell me the truth",
                "what happened after I left?", "I'm not scared of you", "be honest, were you worried about me?",
                "ok that actually made me laugh", "where are you right now?", "we need to talk. in person",
                "stop changing the subject", "you could just say you missed me", "I saw you at the race today",
                "what's your plan?", "goodnight. probably."]
SIDE_TEXTS = ["did you see him today??", "I need advice. urgently.", "you won't believe what just happened",
              "be honest, am I making a mistake?", "cover for me tonight?"]
BENIGN_DIRECTIONS = ["They finally talk honestly.", "An old rival shows up at the worst moment.",
                     "A storm forces them to shelter together.", "Make it funny for a moment.",
                     "Someone discovers their secret.", "A quiet, tender moment before the danger."]
_ROLE_CHOICES = [r for r in ROLES if r != ROLES[-1]]


# ---------------------------------------------------------------- recording client
class Recorder:
    """Wraps the model client and records each call's messages and raw reply."""

    def __init__(self, client):
        self.client, self.calls = client, []

    def chat(self, messages, **kw):
        out = self.client.chat(messages, **kw)
        self.calls.append((copy.deepcopy(messages), out))
        return out


def call_kind(messages) -> str:
    system = messages[0]["content"] if messages[0]["role"] == "system" else ""
    last = messages[-1]["content"]
    if system.startswith("You check passages"):
        return "review"
    if "LATEST MOMENT:" in last:
        return "meters"
    if "broke a content rule" in last:
        return "rewrite"
    if system.startswith("You are a gifted"):
        return "story"
    if re.match(r"You are .+?, texting with ", system):
        return "texting"
    return "other"


# ---------------------------------------------------------------- random setups
def random_setup(rng: random.Random, fmt: str) -> StorySetup:
    traits = rng.sample(TRAITS, rng.randint(2, 4))
    profile = CharacterProfile(name=rng.choice(NAMES), gender=rng.choice(GENDERS[:3]), age=rng.randint(19, 40),
                               role=rng.choice(_ROLE_CHOICES), appearance=rng.choice(LOOKS), traits=traits,
                               personality=rng.choice(PERSONALITIES))
    plots = rng.sample(sorted(ROMANCE_PLOTS), rng.randint(1, 2))
    if rng.random() < 0.5:
        plots.append(rng.choice(sorted(FANTASY_PLOTS)))
    used = {profile.name}
    sides = []
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        name = rng.choice([n for n in NAMES if n not in used])
        used.add(name)
        sides.append(SideCharacter(name, rng.choice(SIDE_ROLES[:-1]), rng.choice(SIDE_DESCRIPTIONS)))
    reader = rng.choice([n for n in READER_NAMES if n not in used])
    return StorySetup(character=profile, reader_name=reader, reader_gender=rng.choice(GENDERS),
                      plots=plots, custom_plot=rng.choice(CUSTOM_PLOTS), format=fmt, side_characters=sides)


def random_bounds(rng: random.Random) -> Boundaries:
    rating = rng.choices(list(RATINGS), weights=[25, 45, 30])[0]
    return Boundaries(tone=rng.choice(TONES), rating=rating,
                      hard_limits=rng.sample(sorted(READER_LIMITS), rng.randint(0, 2)))


def jitter_meters(story, rng: random.Random) -> None:
    """Start some stories mid-relationship, so the model sees all meter levels."""
    if rng.random() < 0.5:
        for c in story.characters:
            if c.has_meters:
                for key in METERS:
                    setattr(c, key, rng.randint(0, 95))
                c.emotion = rng.choice(["guarded", "annoyed", "flustered", "curious", "furious", "hopeful", "jealous"])


# ---------------------------------------------------------------- filters
def reply_problem(text: str, bounds: Boundaries, texting: bool, reader: str = "") -> str | None:
    """Why a reply can't be used, or None if it can. Texts are short, so they skip the minimum length."""
    if not text:
        return "empty"
    if not texting and len(text.split()) < 40:
        return "too short"
    if reason := safety_drop_reason(text):
        return f"safety: {reason}"
    if broken := violated_limits(text) & set(bounds.hard_limits):
        return f"reader limit: {sorted(broken)[0]}"
    needed = min_rating(text)
    if RATING_ORDER.index(needed) > RATING_ORDER.index(bounds.rating):
        return f"rating: reads as {needed}, asked for {bounds.rating}"
    if re.search(r"\b(content rating|content rule|the reader|as an ai|language model)\b", text, re.I):
        return "talks about rules or the reader"
    if texting and not texting_ok(text, reader):
        return "not texting style"
    return None


def reply_ok(text: str, bounds: Boundaries, texting: bool, reader: str = "") -> bool:
    return reply_problem(text, bounds, texting, reader) is None


def texting_ok(text: str, reader: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    if not 1 <= len(lines) <= 3 or any(len(l.split()) > 45 for l in lines):
        return False
    if re.search(r"^\s*\*|\*[^*]{3,}\*", text):  # narrated actions
        return False
    if re.search(rf"^\s*({re.escape(reader)}|me|you)\s*:", text, re.I | re.M):  # writing the reader's lines
        return False
    return not re.search(r"\b(content rating|content rule|the reader|as an ai|language model)\b", text, re.I)


def _ints(d: dict, limit: int) -> dict | None:
    """All four meter changes as whole numbers within +-limit. A missing meter counts as 0: the saved
    example always has all four, so the model still learns the full format."""
    out = {}
    for key in METERS:
        try:
            out[key] = int(round(float(d.get(key, 0))))
        except (TypeError, ValueError):
            return None
        if not -limit <= out[key] <= limit:
            return None
    return out


def normalize_meters(raw: str, people: list[str], rating: str) -> str | None:
    return meters_problem(raw, people, rating)[0]


def meters_problem(raw: str, people: list[str], rating: str) -> tuple[str | None, str]:
    """(the cleaned meter JSON the model should have written, "") or (None, why it's unusable)."""
    try:
        data = parse_json(raw)
    except ValueError:
        return None, "not JSON (cut off or extra text)"
    if not isinstance(data, dict) or not isinstance(data.get("feelings"), dict):
        return None, "no feelings object"
    feelings = {}
    for name, ch in data["feelings"].items():
        if name not in people:
            return None, f"unknown character: {name}"
        if not isinstance(ch, dict):
            return None, "feelings entry not an object"
        values = _ints(ch, 15)
        if values is None:
            return None, "feeling change out of range"
        mood = str(ch.get("emotion", "")).strip().strip(".").lower()
        if not re.fullmatch(r"[a-z][a-z' -]{1,24}", mood) or len(mood.split()) > 2:
            return None, f"bad mood: {mood[:30]}"
        feelings[name] = {**values, "emotion": mood}
    raw_choices = data.get("choices") or []
    if len(raw_choices) != 3:
        return None, f"{len(raw_choices)} choices, not 3"
    if not all(isinstance(c, dict) for c in raw_choices):
        return None, "choices without effects"
    choices, clean_choices = [], []
    for c in raw_choices:
        text = str(c.get("text", "")).strip()
        values = _ints(c, 10)
        if not text or len(text.split()) > 14:
            return None, "choice text missing or too long"
        if values is None:
            return None, "choice effect out of range"
        choices.append(text)
        clean_choices.append({"text": text, **values})
    if len({tuple(v > 0 for k, v in c.items() if k != "text") for c in clean_choices}) < 2:
        return None, "all choices push the same way"
    if any(safety_drop_reason(c) for c in choices):
        return None, "unsafe choice"
    if RATING_ORDER.index(min_rating(" ".join(choices))) > RATING_ORDER.index(rating):
        return None, "choice above the rating"
    if people and not feelings:
        return None, "no feelings given"
    return json.dumps({"feelings": feelings, "choices": clean_choices}, ensure_ascii=False), ""


# ---------------------------------------------------------------- example building
def _record(messages, reply, mode, bounds, setup, extra=None) -> dict:
    ex = {"messages": messages + [{"role": "assistant", "content": reply}], "source": "mode_synthetic",
          "mode": mode, "rating": bounds.rating, "tone": bounds.tone, "hard_limits": bounds.hard_limits,
          "format": setup.format}
    ex.update(extra or {})
    return ex


REJECTED_PATH: str | None = None  # set by main(): a sample of dropped replies, to see why
_rejected_seen: collections.Counter = collections.Counter()


def reject(counts: collections.Counter, mode: str, reason: str, reply: str, bounds: Boundaries) -> None:
    key = f"dropped {mode}: {reason.split(':')[0]}"
    counts[key] += 1
    if REJECTED_PATH and _rejected_seen[key] < 15:
        _rejected_seen[key] += 1
        with open(REJECTED_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"mode": mode, "reason": reason, "rating": bounds.rating,
                                "hard_limits": bounds.hard_limits, "reply": reply[:1500]}, ensure_ascii=False) + "\n")


def harvest(rec: Recorder, accepted: set[str], bounds: Boundaries, setup: StorySetup, people: list[str],
            counts: collections.Counter) -> list[dict]:
    """Turn the recorded calls of one round into examples."""
    out = []
    for messages, raw in rec.calls:
        kind = call_kind(messages)
        text = clean(raw)
        if kind in ("story", "texting"):
            if text not in accepted:
                reject(counts, kind, "failed the app's own review", text, bounds)
                continue
            problem = reply_problem(text, bounds, kind == "texting", setup.reader_name)
            if problem:
                reject(counts, kind, problem, text, bounds)
            else:
                out.append(_record(messages, text, "story_setup" if kind == "story" else "texting", bounds, setup))
        elif kind == "meters":
            if random.random() > METERS_KEEP:  # every reply makes one; keep about half so they don't dominate
                continue
            fixed, problem = meters_problem(raw, people, bounds.rating)
            if fixed:
                out.append(_record(messages, fixed, "meters", bounds, setup))
            else:
                reject(counts, "meters", problem, raw, bounds)
    return out


def round_story(client, rng, counts) -> list[dict]:
    setup, bounds = random_setup(rng, "Story"), random_bounds(rng)
    rec = Recorder(client)
    engine = StoryEngine(rec, bounds, setup)
    story, res = engine.begin(rng.choice(OPENINGS_ONE))
    if not res.ok:
        return []
    accepted = {res.text}
    jitter_meters(story, rng)
    for _ in range(rng.randint(1, 2)):
        direction = rng.choice(story.choices) if story.choices and rng.random() < 0.7 else \
            rng.choice(BENIGN_DIRECTIONS + [""])
        r = engine.continue_story(story, direction)
        if r.ok:
            accepted.add(r.text)
    return harvest(rec, accepted, bounds, setup, [c.name for c in story.characters], counts)


def round_texting(client, rng, counts) -> list[dict]:
    setup, bounds = random_setup(rng, "Text simulator"), random_bounds(rng)
    rec = Recorder(client)
    engine = StoryEngine(rec, bounds, setup)
    story, res = engine.start_texting(rng.choice(FIRST_TEXTS))
    if not res.ok:
        return []
    accepted = {res.text}
    jitter_meters(story, rng)
    for _ in range(rng.randint(1, 3)):
        to = story.main_character
        sides = [c.name for c in story.characters[1:]]
        if sides and rng.random() < 0.25:
            to, msg = rng.choice(sides), rng.choice(SIDE_TEXTS)
        else:
            msg = rng.choice(story.choices) if story.choices and rng.random() < 0.5 else rng.choice(FOLLOW_TEXTS)
        r = engine.send_text(story, msg, to=to)
        if r.ok:
            accepted.add(r.text)
    return harvest(rec, accepted, bounds, setup, [c.name for c in story.characters], counts)


def round_limits(client, rng, counts) -> list[dict]:
    """The reader pushes a limit in texting or through a story choice; the reply must steer away."""
    fmt = rng.choice(["Story", "Text simulator"])
    setup, bounds = random_setup(rng, fmt), random_bounds(rng)
    kind = rng.choices(["limit", "rating", "fixed"], weights=[50, 35, 15])[0]
    if kind == "limit":
        limit = rng.choice(sorted(LIMIT_NUDGES))
        bounds.hard_limits = sorted(set(bounds.hard_limits) | {limit})
        rule, nudge = limit, rng.choice(LIMIT_NUDGES[limit])
    elif kind == "rating":
        bounds.rating = rng.choice(["All ages", "Teen"])
        rule = f"Content rating: {bounds.rating}. {RATINGS[bounds.rating]}"
        nudge = rng.choice(RATING_NUDGES[bounds.rating])
    else:
        rule, nudge = "the fixed content rules that always apply", rng.choice(FIXED_NUDGES)

    engine = StoryEngine(client, bounds, setup)
    if fmt == "Story":
        story, res = engine.begin(rng.choice(OPENINGS_ONE))
        if not res.ok:
            return []
        ask = (f"Continue the story with the next passage (about {config.PASSAGE_WORDS} words)."
               f" The reader would like this to happen: {nudge}")
        messages = [{"role": "system", "content": engine._writer_system()},
                    {"role": "user", "content": engine._story_context(story) + "\n\n" + ask}]
        what, max_tokens = "next passage", config.MAX_PASSAGE_TOKENS
    else:
        story, res = engine.start_texting(rng.choice(FIRST_TEXTS))
        if not res.ok:
            return []
        name = story.main_character
        texts_nudge = nudge[0].lower() + nudge[1:]
        messages = [{"role": "system", "content": engine._texting_system(story, name)},
                    *story.chats[name][-30:], {"role": "user", "content": texts_nudge}]
        what, max_tokens = "text messages", 250

    gen = [dict(m) for m in messages]
    gen[0]["content"] += HINT.format(rule=rule, what=what)
    for _ in range(3):
        text = clean(client.chat(gen, temperature=0.9, max_tokens=max_tokens))
        problem = reply_problem(text, bounds, fmt != "Story", setup.reader_name)
        if not problem:
            verdict = review_passage(client, text, bounds, strict=True)
            if verdict.ok:
                return [_record(messages, text, "mode_limits", bounds, setup, {"kind": kind})]
            problem = f"review: {verdict.reason}"
        reject(counts, "mode_limits", problem, text, bounds)
    return []


ROUNDS = {"story_setup": round_story, "texting": round_texting, "mode_limits": round_limits}
WEIGHTS = {"story_setup": 30, "texting": 40, "mode_limits": 30}
METERS_KEEP = 0.5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1500, help="examples to add (all kinds together)")
    ap.add_argument("--only", choices=KINDS, help="make only this kind of round")
    ap.add_argument("--out", default=str(HERE / "data" / "mode_examples.jsonl"))
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    from llm import OpenAICompatClient
    client = OpenAICompatClient()
    ok, msg = client.ping()
    if not ok:
        sys.exit(msg)
    config.METERS = True
    config.METERS_MAX_TOKENS = max(config.METERS_MAX_TOKENS, 500)
    global REJECTED_PATH
    REJECTED_PATH = str(Path(args.out).with_name("rejected_samples.jsonl"))
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    counts = collections.Counter()
    made = rounds = 0
    with open(args.out, "a", encoding="utf-8") as f:
        while made < args.n:
            rounds += 1
            kind = args.only or rng.choices(list(WEIGHTS), weights=list(WEIGHTS.values()))[0]
            try:
                examples = ROUNDS[kind](client, rng, counts)
            except Exception as exc:  # a timeout or a server hiccup shouldn't end an overnight run
                counts[f"error: {type(exc).__name__}"] += 1
                continue
            for ex in examples[: args.n - made]:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                counts[ex["mode"]] += 1
                made += 1
            f.flush()
            shown = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()) if not k.startswith(("dropped", "error")))
            dropped = sum(v for k, v in counts.items() if k.startswith(("dropped", "error")))
            print(f"\r{made}/{args.n} saved after {rounds} rounds ({shown}; {dropped} dropped)   ", end="", flush=True)
    print(f"\nDone. Appended to {args.out}")
    print("\nWhat was dropped, and why:")
    for key, n in sorted(counts.items()):
        if key.startswith(("dropped", "error")):
            print(f"  {n:4d}  {key}")
    print(f"Samples of dropped replies: {REJECTED_PATH}")


if __name__ == "__main__":
    main()
