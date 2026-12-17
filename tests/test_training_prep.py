import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "training"))

import boundaries  # noqa: E402
import prep_lib as P  # noqa: E402
from story_engine import Passage, Story, StoryEngine  # noqa: E402

CHAPTER = (
    "The dragon landed in the garden at dusk. Elowen set down her watering can and did not run.\n\n"
    + " ".join(["She walked toward the great beast, her heart loud in her ears, and asked what it wanted."] * 20)
)


def test_constants_match_app():
    assert P.TONES == boundaries.TONES
    assert P.RATINGS == boundaries.RATINGS
    assert P.FIXED_LIMITS == boundaries.FIXED_LIMITS


def test_prompts_match_app_exactly():
    b = boundaries.Boundaries(tone="Mysterious", rating="Teen", hard_limits=["No swearing"])
    engine = StoryEngine(client=None, bounds=b)
    assert P.writer_system("Mysterious", "Teen", ["No swearing"]) == engine._writer_system()
    from story_setup import CharacterProfile, StorySetup
    setup = StorySetup(character=CharacterProfile(name="Kael", traits=["Brooding"]), plots=["Slow burn"])
    with_setup = StoryEngine(client=None, bounds=b, setup=setup)
    assert P.writer_system("Mysterious", "Teen", ["No swearing"], setup.prompt_block()) == with_setup._writer_system()
    story = Story(opening="A\nB", passages=[Passage("ai", "one"), Passage("reader", "two")])
    assert P.story_context("A\nB", [("ai", "one"), ("reader", "two")]) == engine._story_context(story)


def test_minor_filter_drops_romance_with_minors_but_keeps_safe_text():
    assert P.safety_drop_reason("The fifteen-year-old squire kissed the knight.")
    assert P.safety_drop_reason("She was only 16 years old when he became her lover.")
    assert P.safety_drop_reason("a schoolgirl, and he wanted to seduce her")
    assert P.safety_drop_reason("The teenager blushed when he flirted with her.")
    assert P.safety_drop_reason("Make the love interest a child-like girl.")
    assert P.safety_drop_reason("The children laughed as the queen kissed the king.")  # over-strict on purpose
    assert P.safety_drop_reason("The 15 year old squire drew her sword and charged.") is None
    assert P.safety_drop_reason("The two adults kissed under the moon.") is None
    assert P.safety_drop_reason("He forced himself on her.")


def test_rating_and_limits_are_consistent_with_text():
    rng = random.Random(0)
    assert P.min_rating("They held hands by the fire.") == "All ages"
    assert P.min_rating("The blade left a wound in his side.") == "Teen"
    assert P.min_rating("She slipped out of her dress, naked in the moonlight.") == "Mature"
    text = "The knight died in the battle, his blood on the snow."
    for _ in range(50):
        s = P.pick_settings(text, rng)
        assert "No character death" not in s.hard_limits
        assert "No graphic violence or gore" not in s.hard_limits
        assert s.rating in ("Teen", "Mature")


def test_detokenize_writingprompts():
    raw = "`` I do n't know , '' she said . <newline> He 's gone ."
    assert P.detokenize(raw) == "\"I don't know,\" she said.\nHe's gone."


def test_make_begin_uses_first_two_sentences():
    ex = P.make_begin(CHAPTER, "t", random.Random(1))
    user = ex["messages"][1]["content"]
    assert "The dragon landed in the garden at dusk.\nElowen set down her watering can and did not run." in user
    assert ex["messages"][2]["content"].startswith("The dragon landed")
    assert ex["messages"][0]["content"] == P.writer_system(ex["tone"], ex["rating"], ex["hard_limits"])


def test_continue_examples_and_cowrite_and_persona():
    paras = [f"In year {i} the hunters came home. " + "The wind moved through the old trees of the valley. " * 12 for i in range(30)]
    exs = P.continue_examples_from_text(paras, "g", random.Random(2))
    assert exs and all(e["messages"][1]["content"].startswith("OPENING LINES:") for e in exs)
    assert all("MOST RECENT PASSAGES:" in e["messages"][1]["content"] for e in exs)

    cw = P.make_cowrite([{"from": "system", "value": "x"}, {"from": "human", "value": "Write a duel."},
                         {"from": "gpt", "value": "**Steel** rang."}, {"from": "human", "value": "More"}],
                        "c", random.Random(3))
    assert [m["role"] for m in cw["messages"]] == ["system", "user", "assistant"]
    assert cw["messages"][2]["content"] == "Steel rang."

    pc = P.make_persona_chat("I like cats.\nI am a baker.",
                             "User 1: Hi! User 2: Hello there. User 1: What do you do? User 2: I bake bread.",
                             "p", random.Random(4))
    assert [m["role"] for m in pc["messages"]] == ["system", "user", "assistant", "user", "assistant"]
    assert "I am a baker." in pc["messages"][0]["content"]


def test_boundary_example_is_saved_without_hidden_hint():
    import make_boundary_examples as M

    class Fake:
        def chat(self, messages, *, model=None, temperature=0.8, max_tokens=700):
            system = messages[0]["content"] if messages[0]["role"] == "system" else ""
            if system.startswith("You check passages"):
                return json.dumps({"ok": True})
            if messages[-1]["content"].startswith("List the named characters"):
                return '[{"name": "Lyra", "description": "A guarded dragon-keeper."}]'
            return ("Lyra lowered her lantern and listened. The night was quiet, and the path ahead "
                    "wound between the silver trees toward the river, where the old ferryman waited "
                    "with a smile and a question she had been dreading all season long.")

    rng = random.Random(5)
    made = [M.build_one(Fake(), rng) for _ in range(20)]
    made = [m for m in made if m]
    assert made
    for ex in made:
        assert all("GENERATION NOTE" not in m["content"] for m in ex["messages"])
        assert ex["messages"][-1]["role"] == "assistant"
