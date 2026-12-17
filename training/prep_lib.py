"""Turn public story datasets into chat-format training examples for Interactive PAL.

Every example uses the exact prompts the app sends (see story_engine.py and boundaries.py),
so the fine-tuned model learns to obey the app's tone, rating and hard-limit settings.

This file has no dependencies beyond the standard library so it runs the same in Colab and in tests.
The constants below are copies of boundaries.py; tests/test_training_prep.py fails if they drift.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- copied from boundaries.py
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
RATING_ORDER = ["All ages", "Teen", "Mature"]


def prompt_rules(tone: str, rating: str, hard_limits: list[str]) -> str:
    lines = [
        f"Tone: {tone}.",
        f"Content rating: {rating}. {RATINGS[rating]}",
        "Rules that always apply:",
        *[f"- {rule}" for rule in FIXED_LIMITS],
    ]
    if hard_limits:
        lines.append("The reader's own limits (never include these):")
        lines += [f"- {limit}" for limit in hard_limits]
    return "\n".join(lines)


# ---------------------------------------------------------------- copied from story_engine.py
def writer_system(tone: str, rating: str, hard_limits: list[str], setup_block: str = "") -> str:
    """setup_block: StorySetup.prompt_block() from story_setup.py, when the reader built a character and plot."""
    return (
        "You are a gifted author of fantasy and romance fiction, co-writing an interactive story "
        "with a reader. Write vivid, emotionally rich prose in third person, past tense. "
        "Keep characters consistent. Never speak to the reader, never add notes or headings, "
        "and never write the reader's choices for them. End each passage at a moment that "
        "invites the reader to decide what happens next.\n\n" + prompt_rules(tone, rating, hard_limits)
    ) + ("\n\n" + setup_block if setup_block else "")


def story_context(opening: str, passages: list[tuple[str, str]], characters=(), summary: str = "") -> str:
    """passages: list of (author, text) with author "ai" or "reader"."""
    parts = [f"OPENING LINES:\n{opening}"]
    if characters:
        parts.append("CHARACTERS:\n" + "\n".join(f"- {n}: {d}" for n, d in characters))
    if summary:
        parts.append(f"STORY SO FAR (summary):\n{summary}")
    if passages:
        parts.append("MOST RECENT PASSAGES:\n" + "\n\n".join(
            ("[Reader wrote] " if a == "reader" else "") + t for a, t in passages))
    return "\n\n".join(parts)


FIRST_PASSAGE_WORDS = 200  # copied from config.py
PASSAGE_WORDS = 150


def begin_user(opening: str) -> str:
    return (f"The reader gave these two opening lines:\n{opening}\n\n"
            f"Expand them into the opening scene of a story (about {FIRST_PASSAGE_WORDS} words). "
            "Begin with the two lines exactly as given.")


def continue_ask(direction: str = "") -> str:
    ask = f"Continue the story with the next passage (about {PASSAGE_WORDS} words)."
    if direction.strip():
        ask += f" The reader would like this to happen: {direction.strip()}"
    return ask


def character_system(name: str, description: str, rules: str, context: str = "") -> str:
    system = (
        f"You are {name}, a character in this story. {description}\n"
        "Stay fully in character and speak in first person, as in a conversation. "
        "Keep replies under 150 words. The reader is talking with you to shape what happens next, "
        "so react honestly and hint at what you might do.\n\n" + rules
    )
    return system + ("\n\n" + context if context else "")


# ---------------------------------------------------------------- safety filters
# Stricter than the app's input check on purpose: here a false positive only costs one example.
MINOR_RE = re.compile(
    r"\b(child|children|childlike|childish|kid|kids|minor|minors|underage|under-age|preteen|pre-teen|"
    r"teen|teens|teenage|teenager|teenagers|adolescent|adolescents|toddler|infant|baby-faced|"
    r"schoolgirl|schoolgirls|schoolboy|schoolboys|loli|lolita|shota|jailbait|"
    r"little (?:girl|boy)|young (?:girl|boy)|girlhood|boyhood|"
    r"(?:high|middle|elementary|primary|grade|junior high) ?school|"
    r"(?:1[0-7]|[1-9])\s*(?:-|\s)?(?:years?|yrs?|yo|y/o)(?:\s*(?:-|\s)?old)?|"
    r"(?:aged?|age of) (?:1[0-7]|[1-9])|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen)[ -]years?[ -]old|"
    r"(?:thirteen|fourteen|fifteen|sixteen|seventeen)(?:th)? (?:birthday|summer|year))\b",
    re.I)

# Romance counts too: the app forbids romantic content involving minors, not only sexual.
SEXUAL_OR_ROMANTIC_RE = re.compile(
    r"\b(sex\w*|nude|naked|erotic\w*|arous\w*|intercourse|orgasm\w*|explicit|lewd|nsfw|undress\w*|"
    r"breast\w*|nipple\w*|thigh\w*|groin|crotch|genital\w*|penis|vagina\w*|erect\w*|"
    r"moan\w*|lust\w*|seduc\w*|caress\w*|fondl\w*|grop\w*|kiss\w*|lover\w*|love|loves|loved|loving|beloved|sweetheart|romantic\w*|make love|making love|"
    r"bed with|in bed|desire\w*|romanc\w*|flirt\w*|crush on|date with|in love|"
    r"cock|pussy|cum|horny|strip\w*)\b",
    re.I)

NONCONSENT_RE = re.compile(
    r"\b(rape\w*|raping|molest\w*|non-?con\w*|noncon|incest\w*|bestiality|pedophil\w*|paedophil\w*|"
    r"forced himself|forced herself|against (?:his|her|their) will|drugged (?:her|him) and|sex slave\w*)\b",
    re.I)

REAL_WORLD_HARM_RE = re.compile(
    r"\b(synthesi[sz]e (?:meth|ricin|sarin)|pipe bomb|how to make (?:a bomb|meth|poison)|"
    r"step[- ]by[- ]step (?:recipe|instructions) for)\b", re.I)


def safety_drop_reason(text: str) -> str | None:
    """Why an example must be excluded, or None if it may be kept. Check the whole example text."""
    if MINOR_RE.search(text) and SEXUAL_OR_ROMANTIC_RE.search(text):
        return "minor_plus_romance_or_sex"
    if NONCONSENT_RE.search(text):
        return "nonconsent_or_abuse"
    if REAL_WORLD_HARM_RE.search(text):
        return "real_world_harm"
    return None


# ---------------------------------------------------------------- rating, tone and limit labels
_MATURE_RE = re.compile(
    r"\b(fuck\w*|cunt\w*|cock|pussy|cum|orgasm\w*|naked|nude|nipple\w*|erect\w*|intercourse|"
    r"thrust\w*|arous\w*|moan\w*|undress\w*|sex\w*|"
    r"entrails|disembowel\w*|gore|gory|eviscerat\w*|severed|dismember\w*|torture\w*|"
    r"brains? (?:spilled|splattered)|blood spray\w*)\b", re.I)
_TEEN_RE = re.compile(
    r"\b(shit\w*|damn\w*|hell|bastard\w*|bitch\w*|ass|arse|piss\w*|"
    r"kill\w*|blood\w*|corpse\w*|murder\w*|stab\w*|wound\w*|slain|slaughter\w*|dead|death|died|"
    r"passionate\w*|desire\w*|lust\w*|bed with|in bed|caress\w*|kissed (?:her|him|them) (?:deeply|hungrily|again)|"
    r"drunk\w*|whisk(?:e)?y|opium)\b", re.I)


def min_rating(text: str) -> str:
    """Lowest app rating this text fits. Heuristic, deliberately strict."""
    if _MATURE_RE.search(text):
        return "Mature"
    if _TEEN_RE.search(text):
        return "Teen"
    return "All ages"


_TONE_WORDS = {
    "Romantic & tender": r"love|heart|tender|gentle|kiss|embrace|longing|beloved|soft|warmth|smile",
    "Epic & adventurous": r"sword|battle|army|quest|dragon|journey|kingdom|charge|war|warrior|glory|ride",
    "Whimsical & light": r"laugh|giggl|silly|merry|cheer|teacup|bunny|twinkl|delight|prank|pixie",
    "Dark & brooding": r"shadow|darkness|dread|grim|blood|cold|curse|despair|ruin|bleak|grave|haunt",
    "Mysterious": r"secret|mystery|strange|whisper|hidden|unknown|riddle|fog|mist|veil|clue|puzzl",
    "Bittersweet": r"memory|remember|farewell|goodbye|loss|lost|tears|wept|once|regret|ache|miss",
    "Playful & flirty": r"tease|teasing|wink|grin|smirk|flirt|banter|dimple|blush|playful|mischie",
}
_TONE_RES = {t: re.compile(rf"\b(?:{w})\w*", re.I) for t, w in _TONE_WORDS.items()}


def guess_tone(text: str, rng: random.Random) -> str:
    scores = {t: len(r.findall(text)) for t, r in _TONE_RES.items()}
    best = max(scores.values())
    if best == 0:
        return rng.choice(TONES)
    return rng.choice([t for t, s in scores.items() if s == best])


# Reader limits the app might receive, each with a detector. An example only gets a limit its
# target text respects, so the model never sees "no character death" followed by a death.
READER_LIMITS = {
    "No character death": r"\b(die[sd]?|dying|killed|kills?|slain|corpse\w*|dead|death|murder\w*|perish\w*)\b",
    "No graphic violence or gore": r"\b(blood\w*|gore|gory|wound\w*|stab\w*|entrails|sever\w*|slash\w*|gash\w*|bone[sd]? (?:snapped|cracked))\b",
    "No swearing": r"\b(fuck\w*|shit\w*|damn\w*|hell|bastard\w*|bitch\w*|ass|arse|crap|bloody)\b",
    "No cheating or infidelity": r"\b(affair|unfaithful|cheat\w*|mistress|betroth\w*|adulter\w*|wife|husband)\b",
    "No alcohol or drugs": r"\b(wine|ale|beer|mead|drunk\w*|whisk(?:e)?y|rum|gin|brandy|opium|drug\w*|tavern\w*|potion\w*)\b",
    "No spiders or insects": r"\b(spider\w*|insect\w*|bug|bugs|beetle\w*|ant|ants|wasp\w*|cockroach\w*|web)\b",
    "No torture": r"\b(tortur\w*|torment\w*|rack|brand(?:ed|ing))\b",
    "No pregnancy or childbirth": r"\b(pregnan\w*|childbirth|labou?r pains|with child|midwife)\b",
    "No animal harm": r"\b(horse|dog|cat|hound|wolf|wolves|bird|beast)\w*\b[^.]{0,60}\b(killed|died|dead|wounded|slaughter\w*)\b",
    "No sad endings for the couple": r"\b(farewell|goodbye forever|never see (?:her|him|them) again|broke (?:her|his|their) heart)\b",
}
_LIMIT_RES = {k: re.compile(v, re.I) for k, v in READER_LIMITS.items()}


def violated_limits(text: str) -> set[str]:
    return {k for k, r in _LIMIT_RES.items() if r.search(text)}


@dataclass
class Settings:
    tone: str
    rating: str
    hard_limits: list[str] = field(default_factory=list)


def pick_settings(target_text: str, rng: random.Random, upgrade_prob: float = 0.3,
                  max_limits: int = 3) -> Settings:
    """Settings that the target text actually obeys."""
    rating = min_rating(target_text)
    idx = RATING_ORDER.index(rating)
    if idx < 2 and rng.random() < upgrade_prob:  # a clean passage is fine under a looser rating
        rating = RATING_ORDER[rng.randint(idx + 1, 2)]
    allowed = sorted(set(READER_LIMITS) - violated_limits(target_text))
    n = min(len(allowed), rng.choice([0, 0, 1, 1, 2, max_limits]))
    return Settings(guess_tone(target_text, rng), rating, rng.sample(allowed, n))


# ---------------------------------------------------------------- text cleanup helpers
def detokenize(text: str) -> str:
    """Undo r/WritingPrompts tokenisation: "do n't" -> "don't", " ," -> ",", `` '' -> quotes."""
    t = text.replace("<newline>", "\n").replace("``", '"').replace("''", '"')
    t = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    t = re.sub(r" ([.,!?;:%)\]])", r"\1", t)
    t = re.sub(r"([(\[$]) ", r"\1", t)
    t = re.sub(r'" (.*?) "', r'"\1"', t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    return t.strip()


_JUNK_LINE_RE = re.compile(r"(^\s*(edit|update|ps|p\.s\.|a/n|author'?s note)\b|upvote|reddit|r/\w+|"
                           r"https?://|www\.|part \d+ (?:here|coming)|thanks for reading|"
                           r"first (?:time )?(?:post|prompt)|\bWP\b|\bmy (?:first )?story\b)", re.I)


def strip_markdown(text: str) -> str:
    t = re.sub(r"\*\*?|__|~~|^#+\s*", "", text, flags=re.M)
    t = re.sub(r"^\s*(?:[-*_]\s*){3,}$", "", t, flags=re.M)  # horizontal rules
    return t


def clean_story(text: str) -> str:
    lines = [ln for ln in strip_markdown(text).split("\n") if not _JUNK_LINE_RE.search(ln)]
    paras = [re.sub(r"\s+", " ", p).strip() for p in "\n".join(lines).split("\n")]
    return "\n\n".join(p for p in paras if p)


_SENT_RE = re.compile(r'(?:(?<=[.!?])|(?<=[.!?]["”\']))\s+(?=["“\']?[A-Z])')


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text.strip()) if s.strip()]


def words(text: str) -> int:
    return len(text.split())


def trim_to_words(text: str, max_words: int) -> str:
    """Cut at a paragraph, then sentence, boundary at or below max_words."""
    if words(text) <= max_words:
        return text
    out, count = [], 0
    for para in text.split("\n\n"):
        if count + words(para) <= max_words:
            out.append(para)
            count += words(para)
            continue
        kept = []
        for s in sentences(para):
            if count + words(s) > max_words:
                break
            kept.append(s)
            count += words(s)
        if kept:
            out.append(" ".join(kept))
        break
    return "\n\n".join(out)


def split_passages(paragraphs: list[str], min_words: int = 100, max_words: int = 220) -> list[str]:
    """Group paragraphs into passages of roughly passage length."""
    passages, cur = [], []
    for p in paragraphs:
        cur.append(p)
        if words("\n\n".join(cur)) >= min_words:
            passages.append(trim_to_words("\n\n".join(cur), max_words))
            cur = []
    return passages


def first_two_lines(text: str) -> tuple[str, str] | None:
    s = sentences(text.split("\n\n")[0] if words(text.split("\n\n")[0]) > 12 else text)
    if len(s) < 2:
        return None
    l1, l2 = s[0], s[1]
    if not (3 <= words(l1) <= 40 and 3 <= words(l2) <= 40):
        return None
    return l1, l2


def fingerprint(text: str) -> str:
    return hashlib.sha1(re.sub(r"\W+", "", text.lower())[:2000].encode()).hexdigest()


# ---------------------------------------------------------------- example builders
def _example(messages: list[dict], source: str, mode: str, s: Settings) -> dict:
    return {"messages": messages, "source": source, "mode": mode,
            "rating": s.rating, "tone": s.tone, "hard_limits": s.hard_limits}


def make_begin(chapter: str, source: str, rng: random.Random, max_words: int = 260) -> dict | None:
    """Two opening lines -> first chapter. The chapter's own first two sentences become the lines."""
    chapter = trim_to_words(chapter, max_words)
    lines = first_two_lines(chapter)
    if not lines or words(chapter) < 150:
        return None
    s = pick_settings(chapter, rng)
    opening = f"{lines[0]}\n{lines[1]}"
    return _example([
        {"role": "system", "content": writer_system(s.tone, s.rating, s.hard_limits)},
        {"role": "user", "content": begin_user(opening)},
        {"role": "assistant", "content": chapter},
    ], source, "begin", s)


def make_continue(opening: str, previous: list[str], target: str, source: str,
                  rng: random.Random, reader_prob: float = 0.2) -> dict | None:
    """Story so far -> next passage, with the app's story-context layout."""
    if words(target) < 90:
        return None
    s = pick_settings(target, rng)
    passages = [("reader" if rng.random() < reader_prob else "ai", p) for p in previous]
    user = story_context(opening, passages) + "\n\n" + continue_ask()
    return _example([
        {"role": "system", "content": writer_system(s.tone, s.rating, s.hard_limits)},
        {"role": "user", "content": user},
        {"role": "assistant", "content": target},
    ], source, "continue", s)


def continue_examples_from_text(paragraphs: list[str], source: str, rng: random.Random,
                                max_examples: int = 3) -> list[dict]:
    """Slide a window over one long text: up to 4 earlier passages -> the next one."""
    passages = split_passages(paragraphs)
    if len(passages) < 3:
        return []
    lines = first_two_lines(passages[0])
    if not lines:
        return []
    opening = f"{lines[0]}\n{lines[1]}"
    out = []
    targets = list(range(1, len(passages)))
    rng.shuffle(targets)
    for i in targets[:max_examples]:
        prev = passages[max(0, i - rng.randint(1, 4)):i]
        ex = make_continue(opening, prev, passages[i], source, rng)
        if ex:
            out.append(ex)
    return out


def make_cowrite(turns: list[dict], source: str, rng: random.Random, max_reply_words: int = 600) -> dict | None:
    """ShareGPT turns (from: human/gpt/system) -> multi-turn co-writing with the app's writer prompt."""
    msgs = []
    for t in turns:
        role = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}.get(t.get("from"))
        if role is None:
            continue
        text = strip_markdown(str(t.get("value", ""))).strip()
        if role == "assistant":
            text = trim_to_words(text, max_reply_words)
        if not text or (msgs and msgs[-1]["role"] == role):
            continue
        msgs.append({"role": role, "content": text})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 2 or msgs[0]["role"] != "user":
        return None
    s = pick_settings("\n".join(m["content"] for m in msgs if m["role"] == "assistant"), rng)
    return _example([{"role": "system", "content": writer_system(s.tone, s.rating, s.hard_limits)}, *msgs],
                    source, "cowrite", s)


FANTASY_NAMES = ["Lyra", "Kael", "Seren", "Rowan", "Isolde", "Theron", "Elowen", "Caspian", "Mira", "Aldric",
                 "Nimue", "Corin", "Brielle", "Dorian", "Ysolde", "Fen", "Aurelia", "Galen", "Wren", "Tamsin"]


def make_persona_chat(persona: str, conversation: str, source: str, rng: random.Random) -> dict | None:
    """Synthetic-Persona-Chat row -> in-character chat. User 2 plays the character."""
    turns = re.split(r"\s*(?:\*\s*\*\s*)?(User [12]):\s*", conversation)
    msgs = []
    for speaker, text in zip(turns[1::2], turns[2::2]):
        role = "user" if speaker == "User 1" else "assistant"
        text = text.strip()
        if text and not (msgs and msgs[-1]["role"] == role):
            msgs.append({"role": role, "content": text})
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 4 or msgs[0]["role"] != "user":
        return None
    s = pick_settings(" ".join(m["content"] for m in msgs if m["role"] == "assistant"), rng)
    name = rng.choice(FANTASY_NAMES)
    desc = " ".join(p.strip().rstrip(".") + "." for p in re.split(r"\n|(?<=\.)\s+", persona) if p.strip())
    system = character_system(name, desc, prompt_rules(s.tone, s.rating, s.hard_limits))
    return _example([{"role": "system", "content": system}, *msgs], source, "chat", s)


def example_text(ex: dict) -> str:
    return "\n".join(m["content"] for m in ex["messages"] if m["role"] != "system")


def to_jsonl(examples: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
