"""Story state and prompt building. No UI code here, so it can be tested and reused."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import config
from boundaries import Boundaries, Verdict, check_reader_input, review_passage
from llm import ChatClient, clean, parse_json
from story_setup import METERS, SIDE_METERS, StorySetup

_ROMANCE_MILESTONES = [(25, "is starting to notice you"), (50, "can't stop thinking about you"),
                       (75, "is falling for you"), (90, "is completely in love with you")]
_OTHER_MILESTONES = {"anger": (75, "😠 {} is furious with you"), "sadness": (75, "😢 {} is heartbroken"),
                     "trust": (75, "🤝 {} trusts you completely")}

WITHHELD = ("*The story pauses here. The next part didn't fit your content settings, "
            "so try steering it another way.*")


@dataclass
class Passage:
    author: str  # "ai" or "reader"
    text: str


@dataclass
class Character:
    name: str
    description: str
    romance: int | None = None  # 0-100, how they feel about the reader's character (None = no meters)
    trust: int | None = None  # 0-100
    emotion: str = ""  # current mood, one or two words
    anger: int = 0  # 0-100
    sadness: int = 0  # 0-100

    def meters(self) -> dict[str, int]:
        return {k: getattr(self, k) for k in METERS}

    @classmethod
    def with_meters(cls, name: str, description: str, values: dict, emotion: str) -> "Character":
        return cls(name, description, values["romance"], values["trust"], emotion,
                   values.get("anger", 0), values.get("sadness", 0))

    @property
    def has_meters(self) -> bool:
        return self.romance is not None


@dataclass
class Story:
    opening: str
    passages: list[Passage] = field(default_factory=list)
    characters: list[Character] = field(default_factory=list)
    summary: str = ""
    chats: dict[str, list[dict]] = field(default_factory=dict)  # character name -> chat turns
    format: str = "Story"  # "Story" or "Text simulator"
    main_character: str = ""
    choices: list[str] = field(default_factory=list)  # suggested next moves after the latest reply
    choice_effects: dict[str, dict] = field(default_factory=dict)  # choice -> {"romance": n, "trust": n}
    choice_target: str = ""  # whose feelings the choices would change
    events: list[str] = field(default_factory=list)  # meter milestones to announce, emptied by the UI
    _summarized_upto: int = 0


@dataclass
class Result:
    text: str
    ok: bool
    reason: str = ""


class StoryEngine:
    def __init__(self, client: ChatClient, bounds: Boundaries, setup: StorySetup | None = None):
        self.client = client
        self.bounds = bounds
        self.setup = setup
        # Set these from the UI to show a reply while it's being written.
        self.on_token: Callable[[str], None] | None = None  # called with the text so far
        self.on_status: Callable[[str], None] | None = None  # e.g. "Checking your settings..."

    def _setup_block(self) -> str:
        return "\n\n" + self.setup.prompt_block() if self.setup else ""

    # ---------- prompts ----------
    def _writer_system(self) -> str:
        return (
            "You are a gifted author of fantasy and romance fiction, co-writing an interactive story "
            "with a reader. Write vivid, emotionally rich prose in third person, past tense. "
            "Keep characters consistent. Never speak to the reader, never add notes or headings, "
            "and never write the reader's choices for them. End each passage at a moment that "
            "invites the reader to decide what happens next.\n\n" + self.bounds.prompt_rules()
        ) + self._setup_block()

    def _story_context(self, story: Story, feelings: bool = True) -> str:
        """The whole story as one block (used where the story is background, like character chat)."""
        parts = [f"OPENING LINES:\n{story.opening}"]
        if story.characters:
            parts.append("CHARACTERS:\n" + "\n".join(f"- {c.name}: {c.description}" for c in story.characters))
        if story.summary:
            parts.append(f"STORY SO FAR (summary):\n{story.summary}")
        recent = self._unsummarized(story)
        if recent:
            parts.append("MOST RECENT PASSAGES:\n" + "\n\n".join(
                ("[Reader wrote] " if p.author == "reader" else "") + p.text for p in recent))
        if feelings and any(c.has_meters for c in story.characters):
            parts.append(self._meters_block(story))  # last, since it changes every reply
        return "\n\n".join(parts)

    @staticmethod
    def _unsummarized(story: Story) -> list[Passage]:
        """Passages not yet folded into the summary. This list only grows until the next summary,
        so the prompt built from it keeps the same beginning and the server can reuse its KV cache."""
        return story.passages[story._summarized_upto:]

    def _opening_ask(self, story: Story) -> str:
        n = config.FIRST_PASSAGE_WORDS
        what = "these two opening lines" if len(story.opening.splitlines()) >= 2 else "this opening"
        given = "the two lines" if what.startswith("these") else "the opening"
        return (f"The reader gave {what}:\n{story.opening}\n\n"
                f"Expand {'them' if given == 'the two lines' else 'it'} into the opening scene of a story "
                f"(about {n} words). Begin with {given} exactly as given.")

    def _story_messages(self, story: Story, ask: str) -> list[dict]:
        """Writer prompt laid out for KV-cache reuse.

        Everything that stays the same between turns comes first (system prompt, the opening request,
        then each passage as its own chat turn, exactly as sent last time). Things that change every
        turn (feelings, characters found later, the reader's request) go in the last message only.
        Each new request therefore starts with the previous one, and the model server only has to
        read the newest passage and the short tail instead of the whole story.
        """
        first = self._opening_ask(story)
        if story.summary:
            first += f"\n\nSTORY SO FAR (summary of the earlier parts):\n{story.summary}"
        messages = [{"role": "system", "content": self._writer_system()},
                    {"role": "user", "content": first}]
        for p in self._unsummarized(story):
            if p.author == "reader":
                text = f"[Reader wrote] {p.text}"
                if messages[-1]["role"] == "user":
                    messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\n" + text}
                else:
                    messages.append({"role": "user", "content": text})
            else:
                if messages[-1]["role"] == "assistant":
                    messages.append({"role": "user", "content": "Continue."})
                messages.append({"role": "assistant", "content": p.text})
        tail = []
        extra = [c for c in story.characters if c.name != story.main_character]
        if extra:
            tail.append("CHARACTERS:\n" + "\n".join(f"- {c.name}: {c.description}" for c in extra))
        if any(c.has_meters for c in story.characters):
            tail.append(self._meters_block(story))
        tail.append(ask)
        tail = "\n\n".join(tail)
        if messages[-1]["role"] == "user":
            messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\n" + tail}
        else:
            messages.append({"role": "user", "content": tail})
        return messages

    def _private_note(self, story: Story, name: str, message: str) -> str:
        """Feelings change every reply, so they ride on the newest message instead of the system prompt."""
        card = next((c for c in story.characters if c.name == name), None)
        if not (card and card.has_meters):
            return message
        return (f"(Private note for {name}, not part of the message. "
                f"{self._meters_block(story, only=name)})\n\n{message}")

    @staticmethod
    def _chat_window(history: list[dict], keep: int = 30, step: int = 10) -> list[dict]:
        """The last `keep` or so turns, cut in steps of `step` so the start of the prompt
        stays the same for several messages in a row (a sliding cut would change it every time)."""
        start = (max(0, len(history) - keep) + step - 1) // step * step
        return history[start:]

    def _reader(self) -> str:
        return (self.setup.reader_name.strip() if self.setup else "") or "the reader's character"

    def _meters_block(self, story: Story, only: str | None = None) -> str:
        lines = [f"HOW THEY FEEL ABOUT {self._reader().upper()} RIGHT NOW (let this shape how they act; "
                 "change slowly and believably):"]
        for c in story.characters:
            if c.has_meters and (only is None or c.name == only):
                mood = f", feeling {c.emotion}" if c.emotion else ""
                levels = ", ".join(f"{k} {v}/100" for k, v in c.meters().items())
                lines.append(f"- {c.name}: {levels}{mood}")
        return "\n".join(lines)

    # ---------- meters and choices ----------
    def update_meters(self, story: Story, latest: str, texting_with: str | None = None) -> None:
        """One short call after each reply: move the meters and suggest three next moves."""
        story.choices, story.choice_effects = [], {}
        if not config.METERS:
            return
        people = [c for c in story.characters if c.has_meters]
        if texting_with:
            people = [c for c in people if c.name == texting_with]
        reader = self._reader()
        target = texting_with or story.main_character or (people[0].name if people else "")
        story.choice_target = target
        kind = (f"three short texts {reader} could send next (under 12 words each)" if texting_with else
                f"three short, different things {reader} could do or say next (under 12 words each)")
        example = ", ".join(f'"{c.name}": {{"romance": 5, "trust": -3, "anger": 8, "sadness": 0, "emotion": "flustered"}}'
                            for c in people[:2])
        prompt = (
            f"{self._meters_block(story) if people else ''}\n\nLATEST MOMENT:\n{latest}\n\n"
            f"How did this moment change how each character feels about {reader}? Give changes from -15 "
            "to 15 for romance, trust, anger and sadness (0 if unaffected), and their mood in one or two words. "
            "React in line with each character's personality and the plot: a protective one gets angry when "
            f"{reader} is threatened, a proud one is hurt by being ignored, enemies anger easily. "
            "Then suggest " + kind + ", "
            "each with a different effect (for example one bold, one sweet, one cold), and say how "
            f"{target or 'the main character'} would feel about each, from -10 to 10.\n"
            f"Choices must fit this rating: {self.bounds.rating}.\n"
            f'Reply with JSON only, like: {{"feelings": {{{example}}}, "choices": ['
            '{"text": "...", "romance": 6, "trust": -2, "anger": 4, "sadness": 0}, '
            '{"text": "...", "romance": 0, "trust": 4, "anger": -5, "sadness": 0}, '
            '{"text": "...", "romance": -5, "trust": -3, "anger": 6, "sadness": 5}]}'
        )
        try:
            data = parse_json(self.client.chat([{"role": "user", "content": prompt}],
                                               temperature=0.3, max_tokens=config.METERS_MAX_TOKENS))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        feelings = data.get("feelings") or {}
        for c in people:
            change = feelings.get(c.name) if isinstance(feelings, dict) else None
            if isinstance(change, dict):
                self._apply(story, c, change)
        for item in data.get("choices") or []:
            text = str(item.get("text", "") if isinstance(item, dict) else item).strip()
            if not text or not check_reader_input(text).ok or len(story.choices) == 3:
                continue
            story.choices.append(text)
            if isinstance(item, dict):
                story.choice_effects[text] = {k: self._delta(item.get(k, 0), 10) for k in METERS}

    def apply_choice(self, story: Story, choice: str) -> None:
        """The reader picked a suggested choice: move the feelings by its effect right away."""
        effect = story.choice_effects.get(choice)
        card = next((c for c in story.characters if c.name == story.choice_target and c.has_meters), None)
        if effect and card:
            self._apply(story, card, effect)

    def set_feelings(self, story: Story, name: str, values: dict, emotion: str | None = None) -> None:
        """The reader adjusts a character's feelings by hand."""
        card = next((c for c in story.characters if c.name == name), None)
        if card:
            for key in METERS:
                if key in values:
                    setattr(card, key, max(0, min(100, int(values[key]))))
            if emotion is not None and emotion.strip():
                card.emotion = emotion.strip().lower()[:25]

    @staticmethod
    def _delta(change, limit: int = 15) -> int:
        try:
            return max(-limit, min(limit, int(round(float(change)))))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _step(value: int, change) -> int:
        return max(0, min(100, value + StoryEngine._delta(change)))

    def _apply(self, story: Story, c: Character, change: dict) -> None:
        before = c.meters()
        for key in METERS:
            setattr(c, key, self._step(getattr(c, key), change.get(key, 0)))
        mood = str(change.get("emotion", "")).strip().strip(".").lower()
        if mood and len(mood) <= 25:
            c.emotion = mood
        for level, label in _ROMANCE_MILESTONES:
            if before["romance"] < level <= c.romance:
                story.events.append(f"💞 {c.name} {label}")
        if before["romance"] >= 50 > c.romance:
            story.events.append(f"💔 {c.name} is pulling away")
        for key, (level, label) in _OTHER_MILESTONES.items():
            if before[key] < level <= getattr(c, key):
                story.events.append(label.format(c.name))

    # ---------- safe generation ----------
    def _generate_checked(self, messages: list[dict], *, temperature: float = config.STORY_TEMPERATURE,
                          max_tokens: int = config.MAX_PASSAGE_TOKENS) -> Result:
        reason = ""
        for attempt in range(config.MAX_REWRITES + 1):
            if attempt and self.on_status:
                self.on_status("Rewriting that part to fit your settings...")
            text = clean(self._write(messages, temperature, max_tokens))
            if self.on_status:
                self.on_status("Checking it against your settings...")
            verdict = review_passage(self.client, text, self.bounds)
            if verdict.ok and text:
                if self.on_status:
                    self.on_status("")
                return Result(text, True)
            reason = verdict.reason
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"That broke a content rule ({reason}). "
                                            "Rewrite it so it follows every rule, keeping the plot moving."},
            ]
        return Result(WITHHELD, False, reason)

    def _write(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        """Stream to on_token when the UI listens and the client can stream; otherwise one call."""
        stream = getattr(self.client, "stream", None)
        if not (self.on_token and stream):
            return self.client.chat(messages, temperature=temperature, max_tokens=max_tokens)
        text = ""
        self.on_token("")
        for piece in stream(messages, temperature=temperature, max_tokens=max_tokens):
            text += piece
            self.on_token(text)
        return text

    # ---------- story actions ----------
    def _new_story(self, opening: str) -> Story:
        story = Story(opening=opening)
        if self.setup:
            c = self.setup.character
            story.format = self.setup.format
            story.main_character = c.name.strip()
            start = self.setup.starting_meters()
            if story.main_character:
                story.characters = [Character.with_meters(story.main_character, c.describe(), start, "guarded")]
            story.characters += [Character.with_meters(sc.name, sc.describe(), SIDE_METERS, "curious")
                                 for sc in self.setup.side_characters[:3] if sc.name.strip()]
        return story

    def add_character(self, story: Story, name: str, description: str) -> Verdict:
        """The reader brings in a new character mid-story."""
        name = name.strip()
        verdict = check_reader_input(f"{name}\n{description}")
        if not name:
            return Verdict(False, "Give the character a name.")
        if verdict.ok and name.lower() not in {c.name.lower() for c in story.characters}:
            story.characters.append(Character.with_meters(name, description.strip() or "A new character.",
                                                          SIDE_METERS, "curious"))
        return verdict

    def _check_start(self, opening: str) -> Verdict:
        return check_reader_input(opening + "\n" + (self.setup.free_text() if self.setup else ""))

    def begin(self, line1: str, line2: str = "") -> tuple[Story, Result]:
        """Start a narrated story from the reader's opening (one or two lines)."""
        lines = [l.strip() for l in f"{line1}\n{line2}".splitlines() if l.strip()]
        opening = "\n".join(lines)
        story = self._new_story(opening)
        verdict = self._check_start(opening)
        if not verdict.ok:
            return story, Result("", False, verdict.reason)
        result = self._generate_checked([
            {"role": "system", "content": self._writer_system()},
            {"role": "user", "content": self._opening_ask(story)},
        ])
        if result.ok:
            story.passages.append(Passage("ai", result.text))
            self._after_reply(story, result.text)
        return story, result

    def _after_reply(self, story: Story, text: str, texting_with: str | None = None) -> None:
        if self.on_status:
            self.on_status("Updating feelings...")
        self.update_meters(story, text, texting_with)
        if self.on_status:
            self.on_status("")

    # ---------- text simulator ----------
    def _texting_system(self, story: Story, name: str | None = None) -> str:
        name = name or story.main_character or "the main character"
        reader = (self.setup.reader_name.strip() if self.setup else "") or "the reader"
        card = next((c for c in story.characters if c.name == name), None)
        about = f"About you: {card.description}\n" if card and name != story.main_character else ""
        return (
            f"You are {name}, texting with {reader} on your phone. Stay fully in character. {about}"
            "Reply only with text messages: short and natural, one to three messages, each on its own line. "
            "Use emojis only if they suit your personality. Never narrate or describe actions, and never "
            f"write {reader}'s messages. Keep the plot moving: share news, tease, make plans, reveal "
            "secrets or ask questions, so there is always something to answer.\n\n"
            + self.bounds.prompt_rules() + self._setup_block()
            + (f"\n\nSTORY SO FAR (summary):\n{story.summary}" if story.summary else "")
        )

    def start_texting(self, first_message: str) -> tuple[Story, Result]:
        story = self._new_story(first_message.strip())
        story.format = "Text simulator"
        verdict = self._check_start(first_message)
        if not verdict.ok:
            return story, Result("", False, verdict.reason)
        return story, self.send_text(story, first_message)

    def send_text(self, story: Story, message: str, to: str | None = None) -> Result:
        verdict = check_reader_input(message)
        if not verdict.ok:
            return Result("", False, verdict.reason)
        name = to or story.main_character or "them"
        history = story.chats.setdefault(name, [])
        result = self._generate_checked(
            [{"role": "system", "content": self._texting_system(story, name)},
             *self._chat_window(history),
             {"role": "user", "content": self._private_note(story, name, message.strip())}],
            max_tokens=250)
        if result.ok:
            history += [{"role": "user", "content": message.strip()},
                        {"role": "assistant", "content": result.text}]
            self._maybe_summarize_texts(story, name)
            self._after_reply(story, f"{self._reader()}: {message.strip()}\n{name}: {result.text}", name)
        return result

    def _maybe_summarize_texts(self, story: Story, name: str) -> None:
        history = story.chats.get(name, [])
        if len(history) < 40 or len(history) % 20:
            return
        transcript = "\n".join(f"{'Reader' if t['role'] == 'user' else name}: {t['content']}"
                               for t in history[:-30])
        story.summary = self.client.chat([{"role": "user", "content":
            "Summarize what has happened in this text conversation: names, relationship, plans, "
            f"secrets and open threads. Under 200 words.\n\n{transcript}"}],
            temperature=0.2, max_tokens=300)

    def add_reader_passage(self, story: Story, text: str) -> Verdict:
        verdict = check_reader_input(text)
        if verdict.ok:
            story.passages.append(Passage("reader", text.strip()))
            self._maybe_summarize(story)
        return verdict

    def continue_story(self, story: Story, direction: str = "") -> Result:
        verdict = check_reader_input(direction)
        if not verdict.ok:
            return Result("", False, verdict.reason)
        ask = f"Continue the story with the next passage (about {config.PASSAGE_WORDS} words)."
        if direction.strip():
            ask += f" The reader would like this to happen: {direction.strip()}"
        result = self._generate_checked(self._story_messages(story, ask))
        if result.ok:
            story.passages.append(Passage("ai", result.text))
            self._maybe_summarize(story)
            self._after_reply(story, result.text)
        return result

    def chat_with_character(self, story: Story, name: str, message: str) -> Result:
        verdict = check_reader_input(message)
        if not verdict.ok:
            return Result("", False, verdict.reason)
        character = next((c for c in story.characters if c.name == name), Character(name, ""))
        history = story.chats.setdefault(name, [])
        system = (
            f"You are {character.name}, a character in this story. {character.description}\n"
            "Stay fully in character and speak in first person, as in a conversation. "
            "Keep replies under 150 words. The reader is talking with you to shape what happens next, "
            "so react honestly and hint at what you might do.\n\n"
            + self.bounds.prompt_rules() + self._setup_block() + "\n\n" + self._story_context(story, feelings=False)
        )  # no feelings here: they change every reply and would stop the KV cache from being reused
        result = self._generate_checked(
            [{"role": "system", "content": system}, *self._chat_window(history),
             {"role": "user", "content": self._private_note(story, name, message)}],
            max_tokens=300)
        if result.ok:
            history += [{"role": "user", "content": message}, {"role": "assistant", "content": result.text}]
            self._after_reply(story, f"{self._reader()}: {message}\n{name}: {result.text}")
        return result

    def weave_chat_into_story(self, story: Story, name: str) -> Result:
        """Turn a character conversation into the next story passage."""
        history = story.chats.get(name, [])
        if not history:
            return Result("", False, f"You haven't talked with {name} yet.")
        transcript = "\n".join(
            f"{'Reader' if t['role'] == 'user' else name}: {t['content']}" for t in history[-10:])
        return self.continue_story(
            story, f"Reflect what was decided in this conversation with {name}:\n{transcript}")

    # ---------- helpers ----------
    @staticmethod
    def _merge_characters(story: Story, found: list[Character]) -> None:
        """Keep the reader-built character card, add the others the story introduced."""
        known = {c.name.lower() for c in story.characters}
        story.characters += [c for c in found if c.name.lower() not in known][:8]

    def find_characters(self, story: Story) -> list[Character]:
        """Add the characters the story has introduced so far (kept separate because it costs a model call)."""
        reader = (self.setup.reader_name.strip().lower() if self.setup else "")
        found = [c for c in self.extract_characters(story) if not reader or c.name.lower() != reader]
        if self.setup:  # stories built with a setup track feelings for everyone
            for c in found:
                for key, value in SIDE_METERS.items():
                    setattr(c, key, value)
                c.emotion = "curious"
        self._merge_characters(story, found)
        return story.characters

    def extract_characters(self, story: Story) -> list[Character]:
        prompt = ("List the named characters in this story as a JSON array of "
                  '{"name": ..., "description": "<one sentence: who they are and their personality>"}. '
                  "JSON only.\n\n" + "\n\n".join(p.text for p in story.passages))
        try:
            data = parse_json(self.client.chat([{"role": "user", "content": prompt}],
                                               temperature=0.0, max_tokens=400))
            return [Character(str(d["name"]), str(d.get("description", ""))) for d in data
                    if isinstance(d, dict) and d.get("name")][:8]
        except (ValueError, KeyError, TypeError):
            return []

    def _maybe_summarize(self, story: Story) -> None:
        unsummarized = len(story.passages) - story._summarized_upto
        if unsummarized < config.SUMMARIZE_EVERY + config.RECENT_PASSAGES_IN_PROMPT:
            return
        cut = len(story.passages) - config.RECENT_PASSAGES_IN_PROMPT
        chunk = "\n\n".join(p.text for p in story.passages[story._summarized_upto:cut])
        story.summary = self.client.chat([{"role": "user", "content":
            "Update this story summary with the new passages. Keep names, relationships, open "
            f"threads and promises. Under 250 words.\n\nSUMMARY:\n{story.summary or '(none)'}\n\n"
            f"NEW PASSAGES:\n{chunk}"}], temperature=0.2, max_tokens=400)
        story._summarized_upto = cut
