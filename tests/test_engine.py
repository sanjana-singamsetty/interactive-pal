import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boundaries import Boundaries, check_reader_input, review_passage  # noqa: E402
from llm import clean, parse_json  # noqa: E402
from story_engine import WITHHELD, StoryEngine  # noqa: E402


class FakeClient:
    """Scripted model: story text, review verdicts and character lists by prompt type."""

    def __init__(self, verdicts=None):
        self.verdicts = list(verdicts or [])
        self.calls = []

    def chat(self, messages, *, model=None, temperature=0.8, max_tokens=700):
        self.calls.append(messages)
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        user = messages[-1]["content"]
        if system.startswith("You check passages"):
            ok = self.verdicts.pop(0) if self.verdicts else True
            return json.dumps({"ok": ok, "reason": "" if ok else "too explicit for Teen"})
        if user.startswith("List the named characters"):
            return '```json\n[{"name": "Lyra", "description": "A guarded dragon-keeper."}]\n```'
        if user.startswith("Update this story summary"):
            return "Summary."
        if "LATEST MOMENT:" in user:
            return ('<think>x</think>{"feelings": {"Kael": {"romance": 40, "trust": "-3", "emotion": "Flustered."},'
                    ' "Nyx": {"romance": 0, "trust": 5, "emotion": "amused"}},'
                    ' "choices": ["Ask him to race you", "Get naked with the 14 year old", "Walk away"]}')
        return "<think>plan</think>Lyra lifted the egg."


def test_clean_and_parse_json():
    assert clean("<think>x</think> Hello") == "Hello"
    assert clean("reasoning...</think>Hi") == "Hi"
    assert parse_json('Sure! {"ok": false, "reason": "r"}') == {"ok": False, "reason": "r"}


def test_input_check_blocks_minors_with_sexual_content():
    assert not check_reader_input("make the 15 year old character naked").ok
    assert check_reader_input("the 15 year old squire draws her sword").ok
    assert check_reader_input("they kiss under the moon").ok


def test_prompt_rules_include_reader_limits_and_fixed_limits():
    rules = Boundaries(rating="Mature", hard_limits=["no character death"]).prompt_rules()
    assert "no character death" in rules and "under 18" in rules and "Mature" in rules


def test_begin_strips_thinking_and_finds_characters_on_request():
    engine = StoryEngine(FakeClient(), Boundaries())
    story, result = engine.begin("The egg hatched.", "She had sworn never to love.")
    assert result.ok and story.passages[0].text == "Lyra lifted the egg."
    assert story.characters == []  # not found automatically, to keep the first reply fast
    assert [c.name for c in engine.find_characters(story)] == ["Lyra"]


def test_failed_review_triggers_rewrite_then_passes():
    client = FakeClient(verdicts=[False, True])
    engine = StoryEngine(client, Boundaries())
    story, result = engine.begin("a", "b")
    assert result.ok
    rewrite_prompt = [c for c in client.calls if "broke a content rule" in c[-1]["content"]]
    assert rewrite_prompt, "engine should ask for a rewrite after a failed review"


def test_passage_withheld_after_repeated_failures():
    engine = StoryEngine(FakeClient(verdicts=[False] * 10), Boundaries())
    story, result = engine.begin("a", "b")
    assert not result.ok and result.text == WITHHELD and story.passages == []


def test_review_reads_plain_answers():
    from boundaries import parse_verdict
    assert parse_verdict("OK").ok
    assert parse_verdict("<think>hmm</think>\nOK - follows the rules").ok
    v = parse_verdict("BLOCK: shows gore, which the reader ruled out.")
    assert not v.ok and v.reason == "shows gore, which the reader ruled out"
    assert not parse_verdict('{"ok": false, "reason": "r"}').ok
    assert parse_verdict("I think it's fine") is None


def test_unreadable_review_falls_back_to_keyword_check():
    class Garbage:
        def chat(self, *a, **k):
            return "I think it's fine"
    assert review_passage(Garbage(), "They kissed under the moon.", Boundaries()).ok
    assert not review_passage(Garbage(), "the 14 year old got naked", Boundaries()).ok
    assert not review_passage(Garbage(), "They kissed under the moon.", Boundaries(), strict=True).ok


def test_review_timeout_falls_back_instead_of_failing():
    class Slow:
        def chat(self, *a, **k):
            raise TimeoutError("Request timed out.")
    assert review_passage(Slow(), "They kissed under the moon.", Boundaries()).ok


def test_streaming_shows_text_as_it_is_written():
    class Streaming(FakeClient):
        def stream(self, messages, **k):
            yield from ["Lyra ", "lifted ", "the egg."]
    engine = StoryEngine(Streaming(), Boundaries())
    seen, statuses = [], []
    engine.on_token, engine.on_status = seen.append, statuses.append
    story, result = engine.begin("a", "b")
    assert result.ok and result.text == "Lyra lifted the egg."
    assert seen == ["", "Lyra ", "Lyra lifted ", "Lyra lifted the egg."]
    assert "Checking it against your settings..." in statuses


def test_passages_are_short():
    client = FakeClient()
    engine = StoryEngine(client, Boundaries())
    story, _ = engine.begin("a", "b")
    engine.continue_story(story)
    asks = [c[-1]["content"] for c in client.calls if c[0]["content"].startswith("You are a gifted")]
    assert "about 200 words" in asks[0] and "about 150 words" in asks[1]


def test_reader_passage_chat_and_weave():
    engine = StoryEngine(FakeClient(), Boundaries())
    story, _ = engine.begin("a", "b")
    assert engine.add_reader_passage(story, "Lyra ran to the cliffs.").ok
    assert engine.chat_with_character(story, "Lyra", "Will you fly with me?").ok
    assert len(story.chats["Lyra"]) == 2
    assert engine.weave_chat_into_story(story, "Lyra").ok
    assert [p.author for p in story.passages] == ["ai", "reader", "ai"]


def test_long_story_gets_summarized():
    engine = StoryEngine(FakeClient(), Boundaries())
    story, _ = engine.begin("a", "b")
    for _ in range(14):
        engine.continue_story(story)
    assert story.summary == "Summary."


# ---------------- character and plot setup ----------------
from story_setup import CharacterProfile, StorySetup  # noqa: E402


def _setup(**kw):
    profile = CharacterProfile(name="Kael", gender="Man", age=kw.pop("age", 27), role="Dragon shifter",
                               traits=["Brooding", "Protective"], personality="Hides a soft heart.")
    return StorySetup(character=profile, reader_name="Mira", plots=["Enemies to lovers", "Dragon bond"],
                      custom_plot="A storm traps them together.", **kw)


def test_setup_block_has_character_plot_and_adult_ages():
    block = _setup(age=15).prompt_block()
    assert "Kael" in block and "dragon shifter" in block.lower() and "brooding" in block
    assert "Kael is 18" in block  # ages under 18 are raised to 18
    assert "Enemies to lovers" in block and "A storm traps them together." in block
    assert "Mira" in block


def test_setup_goes_into_every_prompt_and_main_character_is_kept():
    client = FakeClient()
    engine = StoryEngine(client, Boundaries(), _setup())
    story, result = engine.begin("The storm broke over the tower.")
    assert result.ok
    systems = [c[0]["content"] for c in client.calls if c[0]["role"] == "system"
               and c[0]["content"].startswith("You are a gifted")]
    assert systems and all("STORY SETUP" in s for s in systems)
    assert "The reader gave this opening:" in client.calls[0][1]["content"]
    assert story.characters[0].name == "Kael" and "Hides a soft heart." in story.characters[0].description
    assert [c.name for c in engine.find_characters(story)] == ["Kael", "Lyra"]


def test_setup_free_text_is_checked():
    setup = _setup()
    setup.character.personality = "acts like a 14 year old and wants to get naked"
    story, result = StoryEngine(FakeClient(), Boundaries(), setup).begin("a", "b")
    assert not result.ok and "minors" in result.reason


def test_text_simulator_round_trip():
    client = FakeClient()
    engine = StoryEngine(client, Boundaries(), _setup(format="Text simulator"))
    story, result = engine.start_texting("hey, are you still mad about the duel?")
    assert result.ok and story.format == "Text simulator"
    assert engine.send_text(story, "meet me at the bridge").ok
    roles = [t["role"] for t in story.chats["Kael"]]
    assert roles == ["user", "assistant", "user", "assistant"]
    system = client.calls[0][0]["content"]
    assert system.startswith("You are Kael, texting with Mira") and "STORY SETUP" in system


# ---------------- meters, choices, side characters ----------------
from story_setup import SideCharacter  # noqa: E402


def test_meters_start_by_plot_and_move_with_limits():
    setup = _setup(side_characters=[SideCharacter("Nyx", "Best friend", "Loud and loyal.")])
    setup.plots = ["Intense enemies to lovers"]
    engine = StoryEngine(FakeClient(), Boundaries(), setup)
    story, result = engine.begin("He glared at me.")
    kael, nyx = story.characters
    assert (nyx.name, nyx.romance, nyx.trust) == ("Nyx", 0, 55)
    assert kael.romance == 5 + 15  # change of 40 is capped at 15
    # plot start (5, 5, 75, 20), shifted by traits Brooding (+5 anger, +10 sadness) and Protective (+5 trust)
    assert kael.trust == 5 + 5 - 3 and kael.emotion == "flustered"
    assert (kael.anger, kael.sadness) == (80, 30)
    assert story.choices == ["Ask him to race you", "Walk away"]  # unsafe choice dropped
    assert story.events == []  # 20 hasn't crossed 25 yet
    engine.continue_story(story)
    assert kael.romance == 35 and story.events == ["💞 Kael is starting to notice you"]


def test_meters_go_into_prompts():
    client = FakeClient()
    engine = StoryEngine(client, Boundaries(), _setup())
    story, _ = engine.begin("a")
    engine.continue_story(story)
    context = [c[-1]["content"] for c in client.calls if c[0]["content"].startswith("You are a gifted")][-1]
    assert "HOW THEY FEEL ABOUT MIRA RIGHT NOW" in context and "Kael: romance" in context


def test_text_any_character_and_suggested_replies():
    client = FakeClient()
    setup = _setup(format="Text simulator", side_characters=[SideCharacter("Nyx", "Best friend", "Loud.")])
    engine = StoryEngine(client, Boundaries(), setup)
    story, _ = engine.start_texting("hey")
    assert engine.send_text(story, "did you see him today??", to="Nyx").ok
    assert set(story.chats) == {"Kael", "Nyx"}
    nyx_system = [c[0]["content"] for c in client.calls if c[0]["content"].startswith("You are Nyx, texting")]
    assert nyx_system and "About you: Best friend. Loud." in nyx_system[0]
    assert story.choices and "texts" in [c for c in client.calls if "LATEST MOMENT:" in c[-1]["content"]][-1][-1]["content"]


def test_add_character_mid_story_and_meters_off(monkeypatch):
    import config
    engine = StoryEngine(FakeClient(), Boundaries(), _setup())
    story, _ = engine.begin("a")
    assert engine.add_character(story, "Rook", "His racing teammate.").ok
    assert not engine.add_character(story, "", "x").ok
    assert story.characters[-1].name == "Rook" and story.characters[-1].trust == 50
    monkeypatch.setattr(config, "METERS", False)
    before = story.characters[0].romance
    engine.continue_story(story)
    assert story.characters[0].romance == before and story.choices == []


def test_story_without_setup_has_no_meters_block():
    client = FakeClient()
    engine = StoryEngine(client, Boundaries())
    story, _ = engine.begin("a", "b")
    engine.continue_story(story)
    assert all("HOW THEY FEEL" not in m["content"] for c in client.calls for m in c)


def test_choices_carry_effects_and_apply_when_picked():
    class EffectClient(FakeClient):
        def chat(self, messages, **k):
            if "LATEST MOMENT:" in messages[-1]["content"]:
                assert "how Kael would feel about each" in messages[-1]["content"]
                return json.dumps({"feelings": {}, "choices": [
                    {"text": "Lean in close", "romance": 8, "trust": -2},
                    {"text": "Walk away", "romance": -30, "trust": "3"},
                    "Laugh at him"]})
            return super().chat(messages, **k)
    setup = _setup()
    setup.plots = ["Slow burn"]  # starts at romance 20, trust 40
    engine = StoryEngine(EffectClient(), Boundaries(), setup)
    story, _ = engine.begin("a")
    assert story.choices == ["Lean in close", "Walk away", "Laugh at him"]
    assert story.choice_effects == {"Lean in close": {"romance": 8, "trust": -2, "anger": 0, "sadness": 0},
                                    "Walk away": {"romance": -10, "trust": 3, "anger": 0, "sadness": 0}}  # capped
    kael = story.characters[0]
    assert (kael.romance, kael.trust) == (20, 45)  # slow burn (20, 40) + Protective trust
    engine.apply_choice(story, "Lean in close")
    assert (kael.romance, kael.trust) == (28, 43) and story.events == ["💞 Kael is starting to notice you"]
    engine.apply_choice(story, "Laugh at him")  # no effect known: nothing changes
    assert (kael.romance, kael.trust) == (28, 43)
    engine.set_feelings(story, "Kael", {"romance": 150, "trust": -5, "anger": 77}, "Smitten")
    assert (kael.romance, kael.trust, kael.anger, kael.emotion) == (100, 0, 77, "smitten")


def test_anger_and_sadness_move_and_announce():
    class Moody(FakeClient):
        def chat(self, messages, **k):
            if "LATEST MOMENT:" in messages[-1]["content"]:
                assert "anger" in messages[-1]["content"] and "personality" in messages[-1]["content"]
                return json.dumps({"feelings": {"Kael": {"romance": -2, "trust": -4, "anger": 12, "sadness": "6",
                                                         "emotion": "furious"}},
                                   "choices": [{"text": "Apologise", "anger": -8, "sadness": 3}]})
            return super().chat(messages, **k)
    setup = _setup()
    setup.plots = ["Enemies to lovers"]  # anger starts at 55 + 5 (Brooding)
    engine = StoryEngine(Moody(), Boundaries(), setup)
    story, _ = engine.begin("a")
    kael = story.characters[0]
    assert (kael.anger, kael.sadness) == (72, 31)
    engine.apply_choice(story, "Apologise")
    assert (kael.anger, kael.sadness) == (64, 34)
    engine.continue_story(story)
    assert kael.anger == 76 and "😠 Kael is furious with you" in story.events
    context = engine._story_context(story)
    assert "anger 76/100" in context and "sadness" in context


def test_traits_shift_starting_feelings():
    from story_setup import StorySetup, CharacterProfile
    gentle = StorySetup(character=CharacterProfile(traits=["Gentle", "Playful"]), plots=["Slow burn"])
    assert gentle.starting_meters() == {"romance": 20, "trust": 40, "anger": 0, "sadness": 5}
    assert StorySetup().starting_meters() == {"romance": 25, "trust": 35, "anger": 15, "sadness": 15}
