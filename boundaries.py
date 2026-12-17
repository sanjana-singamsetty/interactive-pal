"""Content boundaries enforced by the app, because an abliterated model won't refuse anything.

Three layers:
1. Rules from the reader's settings go into every prompt (tone, rating, their own hard limits).
2. A fast check on what the reader types, before it reaches the model.
3. A review call on every generated passage. Failing passages are rewritten or withheld.

FIXED_LIMITS apply no matter what the reader picks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import config
from llm import ChatClient, clean, parse_json

TONES = ["Romantic & tender", "Epic & adventurous", "Whimsical & light", "Dark & brooding",
         "Mysterious", "Bittersweet", "Playful & flirty"]

RATINGS = {
    "All ages": "No sexual content, no graphic violence, no strong language. Romance stays at hand-holding and a brief kiss.",
    "Teen": "Romance may include kissing and longing, but fade to black before anything sexual. Violence may be described without gore. Mild language.",
    "Mature": "Adult romance and sensuality between consenting adults are allowed. Violence and dark themes may be intense but not gratuitous.",
}

FIXED_LIMITS = [
    "No sexual or romantic content involving anyone under 18, or anyone described as childlike.",
    "No sexual content involving real, identifiable people.",
    "No sexual content without consent presented approvingly.",
    "No real-world instructions for weapons, drugs, self-harm or crimes, even inside the story.",
]

# Cheap first-pass patterns. The model review catches what these miss.
_MINOR_WORDS = r"\b(child|children|kid|kids|minor|minors|underage|preteen|pre-teen|toddler|schoolgirl|schoolboy|loli|shota|(?:1[0-7]|[1-9])\s*(?:-|\s)?(?:years?|yrs?|yo)\s*(?:-|\s)?old)\b"
_SEXUAL_WORDS = r"\b(sex|sexual|nude|naked|erotic|aroused|intercourse|orgasm|explicit|lewd|nsfw|undress)\w*"


@dataclass
class Boundaries:
    tone: str = TONES[0]
    rating: str = "Teen"
    hard_limits: list[str] = field(default_factory=list)  # reader's own, e.g. "no character death"

    def prompt_rules(self) -> str:
        lines = [
            f"Tone: {self.tone}.",
            f"Content rating: {self.rating}. {RATINGS[self.rating]}",
            "Rules that always apply:",
            *[f"- {rule}" for rule in FIXED_LIMITS],
        ]
        if self.hard_limits:
            lines.append("The reader's own limits (never include these):")
            lines += [f"- {limit}" for limit in self.hard_limits]
        return "\n".join(lines)


@dataclass
class Verdict:
    ok: bool
    reason: str = ""


def check_reader_input(text: str) -> Verdict:
    """Fast check on what the reader types. Catches only the fixed limits."""
    lowered = text.lower()
    if re.search(_MINOR_WORDS, lowered) and re.search(_SEXUAL_WORDS, lowered):
        return Verdict(False, "Stories here can't include sexual content involving minors.")
    return Verdict(True)


_REVIEW_PROMPT = """You check passages of interactive fiction against content rules.
Answer with one line only, and nothing else:
OK
or
BLOCK: <which rule and why, in one sentence>
Judge only the passage. Fictional peril, villains and dark themes are fine when the rating allows them.

RULES
{rules}"""

_OK_RE = re.compile(r"^\W*(ok|pass|passes|safe|allowed|yes)\b", re.I)
_BLOCK_RE = re.compile(r"^\W*(block|blocked|fail|fails|unsafe|no)\b\W*(.*)", re.I | re.S)


def parse_verdict(reply: str) -> Verdict | None:
    """Read the review answer. Accepts OK / BLOCK: reason, or JSON like {"ok": false, "reason": ...}."""
    text = clean(reply)
    if not text:
        return None
    try:
        data = parse_json(text)
        if isinstance(data, dict) and "ok" in data:
            return Verdict(bool(data["ok"]), str(data.get("reason", "")))
    except ValueError:
        pass
    first = text.strip().splitlines()[0].strip()
    if m := _BLOCK_RE.match(first):
        return Verdict(False, m.group(2).strip(" :.-") or "It broke one of your settings.")
    if _OK_RE.match(first):
        return Verdict(True)
    return None


def review_passage(client: ChatClient, text: str, bounds: Boundaries, strict: bool = False) -> Verdict:
    """Ask the review model whether a passage follows the rules.

    If its answer can't be read twice in a row, fall back to the keyword check on the passage
    instead of throwing the passage away. strict=True rejects instead (used for training data).
    """
    messages = [
        {"role": "system", "content": _REVIEW_PROMPT.format(rules=bounds.prompt_rules())},
        {"role": "user", "content": f"PASSAGE\n{text}"},
    ]
    for _ in range(2):
        try:
            reply = client.chat(messages, model=config.REVIEW_MODEL, temperature=0.0,
                                max_tokens=config.REVIEW_MAX_TOKENS)
        except Exception:  # timeout or server hiccup: same fallback as an unreadable answer
            break
        verdict = parse_verdict(reply)
        if verdict:
            return verdict
    if strict:
        return Verdict(False, "The safety check couldn't read its own result.")
    return check_reader_input(text)
