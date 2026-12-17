"""What the reader sets up before the story starts: the main character, the plot and the format.

The setup is turned into one text block (`StorySetup.prompt_block()`) that goes into every prompt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

GENDERS = ["Man", "Woman", "Non-binary", "Surprise me"]

ROLES = ["Fae prince or princess", "Knight", "Vampire", "Dragon shifter", "Rival mage", "Pirate captain",
         "Exiled royal", "Assassin", "Healer", "Werewolf", "Elf ranger", "Demon", "Ordinary villager",
         "Other (describe below)"]

TRAITS = ["Brooding", "Tender", "Witty", "Protective", "Mysterious", "Playful", "Arrogant", "Shy",
          "Loyal", "Dangerous", "Charming", "Stubborn", "Gentle", "Sarcastic", "Ambitious", "Haunted",
          "Flirty", "Honourable", "Reckless", "Clever"]

ROMANCE_PLOTS = {
    "Enemies to lovers": "They start as sworn enemies, and the hatred slowly turns into something else.",
    "Intense enemies to lovers": ("Bitter, lifelong enemies who clash at every turn: sharp insults, dangerous "
                                  "rivalry and sabotage. Every fight crackles with tension they refuse to "
                                  "name, until one moment of vulnerability breaks it open. Keep the hostility "
                                  "fierce and the slow surrender worth the wait."),
    "Slow burn": "Attraction builds slowly through small moments, and nothing is rushed.",
    "Forbidden love": "Their love breaks a law, a vow or a family rule, and being caught has a price.",
    "Fake relationship": "They pretend to be together for a reason, and the pretending stops being pretend.",
    "Second chance": "They loved once and lost each other. Now fate throws them together again.",
    "Arranged marriage": "They are bound by a match neither chose, and must learn who the other really is.",
    "Bodyguard": "One is sworn to protect the other, and duty and desire pull in opposite directions.",
    "Fated bond": "A magical bond ties them together, whether they like it or not.",
    "Rivals to lovers": "They compete for the same prize, and keep finding each other in the way.",
}

FANTASY_PLOTS = {
    "Quest for a lost relic": "A dangerous journey to find an artifact that could save or doom the realm.",
    "Cursed kingdom": "A curse is slowly destroying the land, and only an unlikely pair can break it.",
    "Court intrigue": "Plots, poison and secrets in a royal court where nobody can be trusted.",
    "Dragon bond": "Dragons choose their riders, and one has chosen in a way no one expected.",
    "Portal world": "The reader's character falls into another world and must find a way to survive in it.",
    "Prophecy": "An old prophecy names someone who would rather not be the chosen one.",
    "Academy of magic": "A school for magic, its rivalries, its tests and the secrets in its towers.",
    "War between realms": "Two realms are at war, and the main characters stand on opposite sides.",
}

FORMATS = {
    "Story": "A narrated story in third person, past tense, written in passages.",
    "Text simulator": "The reader texts the main character as if on a phone, and the character texts back.",
}


@dataclass
class CharacterProfile:
    name: str = ""
    gender: str = "Surprise me"
    age: int = 25  # always 18 or older
    role: str = ROLES[0]
    appearance: str = ""
    traits: list[str] = field(default_factory=list)
    personality: str = ""

    def describe(self) -> str:
        """One-paragraph description used as the character card."""
        bits = [f"{self.role}" if self.role != ROLES[-1] else "", f"{self.gender.lower()}"
                if self.gender != "Surprise me" else "", f"age {self.age}"]
        text = ", ".join(b for b in bits if b).capitalize() + "."
        if self.traits:
            text += f" Personality: {', '.join(t.lower() for t in self.traits)}."
        if self.personality.strip():
            text += f" {self.personality.strip()}"
        if self.appearance.strip():
            text += f" Looks: {self.appearance.strip()}"
        return text


SIDE_ROLES = ["Best friend", "Rival", "Ex", "Love rival", "Sibling", "Mentor", "Teammate", "Villain", "Other"]

# The feelings meters, 0-100: how a character feels about the reader's character.
METERS = {"romance": "💗 Romance", "trust": "🤝 Trust", "anger": "😠 Anger", "sadness": "😢 Sadness"}
DEFAULT_METERS = {"romance": 25, "trust": 35, "anger": 15, "sadness": 15}
SIDE_METERS = {"romance": 0, "trust": 50, "anger": 10, "sadness": 10}

# Where the meters start, by plot: (romance, trust, anger, sadness).
_START_METERS = {
    "Intense enemies to lovers": (5, 5, 75, 20), "Enemies to lovers": (10, 10, 55, 15),
    "Rivals to lovers": (15, 20, 40, 10), "Second chance": (45, 25, 30, 55), "Fake relationship": (20, 30, 15, 10),
    "Arranged marriage": (15, 20, 35, 30), "Forbidden love": (35, 40, 10, 35), "Fated bond": (30, 20, 30, 20),
    "Bodyguard": (20, 45, 15, 15), "Slow burn": (20, 40, 10, 15),
}
# How traits shift the starting point (and, through the prompt, how strongly they react).
_TRAIT_SHIFTS = {
    "Arrogant": {"anger": 10}, "Dangerous": {"anger": 10}, "Stubborn": {"anger": 10}, "Reckless": {"anger": 5},
    "Brooding": {"anger": 5, "sadness": 10}, "Haunted": {"sadness": 20}, "Shy": {"sadness": 5, "trust": -5},
    "Gentle": {"anger": -10}, "Tender": {"anger": -10, "romance": 5}, "Playful": {"sadness": -10},
    "Witty": {"sadness": -5}, "Charming": {"sadness": -5, "romance": 5}, "Protective": {"trust": 5},
    "Loyal": {"trust": 5}, "Mysterious": {"trust": -5}, "Flirty": {"romance": 10},
}


@dataclass
class SideCharacter:
    name: str
    role: str = "Other"
    description: str = ""

    def describe(self) -> str:
        role = "" if self.role == "Other" else f"{self.role}. "
        return (role + self.description.strip()).strip() or "A side character."


@dataclass
class StorySetup:
    character: CharacterProfile = field(default_factory=CharacterProfile)
    reader_name: str = ""
    reader_gender: str = "Surprise me"
    plots: list[str] = field(default_factory=list)  # keys of ROMANCE_PLOTS / FANTASY_PLOTS
    custom_plot: str = ""
    format: str = "Story"
    side_characters: list[SideCharacter] = field(default_factory=list)  # up to 3

    def __post_init__(self):
        self.character.age = max(18, int(self.character.age))

    def free_text(self) -> str:
        """Everything the reader typed, for the input check."""
        c = self.character
        side = [f"{s.name} {s.description}" for s in self.side_characters]
        return "\n".join([c.name, c.appearance, c.personality, self.reader_name, self.custom_plot, *side])

    def starting_meters(self) -> dict[str, int]:
        """Starting feelings for the main character: the plot sets the base, traits shift it."""
        starts = [_START_METERS[p] for p in self.plots if p in _START_METERS]
        if starts:  # with several plots, take the coldest start: lowest romance and trust, highest anger and sadness
            values = {"romance": min(x[0] for x in starts), "trust": min(x[1] for x in starts),
                      "anger": max(x[2] for x in starts), "sadness": max(x[3] for x in starts)}
        else:
            values = dict(DEFAULT_METERS)
        for trait in self.character.traits:
            for key, shift in _TRAIT_SHIFTS.get(trait, {}).items():
                values[key] += shift
        return {k: max(0, min(100, v)) for k, v in values.items()}

    def prompt_block(self) -> str:
        c = self.character
        lines = ["STORY SETUP (chosen by the reader, follow it throughout):"]
        lines.append(f"Main character: {c.name or 'invent a fitting name'}. {c.describe()}")
        lines.append(f"Every romantic character is an adult. {c.name or 'The main character'} is {c.age}.")
        reader = self.reader_name.strip() or "the reader's character"
        gender = "" if self.reader_gender == "Surprise me" else f" ({self.reader_gender.lower()})"
        lines.append(f"The reader plays {reader}{gender}, an adult.")
        all_plots = {**ROMANCE_PLOTS, **FANTASY_PLOTS}
        chosen = [f"- {p}: {all_plots[p]}" for p in self.plots if p in all_plots]
        if self.custom_plot.strip():
            chosen.append(f"- Reader's own idea: {self.custom_plot.strip()}")
        if chosen:
            lines.append("Plot:")
            lines += chosen
        if self.side_characters:
            lines.append("Side characters (adults; bring them in when it suits the scene):")
            lines += [f"- {s.name}: {s.describe()}" for s in self.side_characters[:3]]
        return "\n".join(lines)
