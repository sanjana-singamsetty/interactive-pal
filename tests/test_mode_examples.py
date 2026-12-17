import json
import os
import random
import re
import sys
import collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "training"))

import make_mode_examples as M  # noqa: E402

M.METERS_KEEP = 1.0  # keep every meter example in tests

PROSE = ("The rain had not stopped for three days, and the tower creaked around them like an old ship. "
         "She kept her back to the fire and her eyes on the door, because looking at him was worse. "
         "He was sharpening a blade he did not need, slowly, as if the silence were a game he meant to win. "
         "When the thunder broke she flinched, and he laughed, and somehow that was the most honest sound "
         "either of them had made all week.")


class Fake:
    def __init__(self, meters_ok=True):
        self.meters_ok = meters_ok

    def chat(self, messages, *, model=None, temperature=0.8, max_tokens=700):
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        last = messages[-1]["content"]
        if system.startswith("You check passages"):
            return "OK"
        if "LATEST MOMENT:" in last:
            if not self.meters_ok:
                return "they feel better now"
            names = re.findall(r"^- (\w+): romance", last, re.M)
            return json.dumps({"feelings": {n: {"romance": 4, "trust": -2, "anger": 5, "sadness": 0,
                                                "emotion": "Flustered"} for n in names[:2]},
                               "choices": [{"text": "Ask why he stayed", "romance": 3, "trust": 4, "anger": -2, "sadness": 0},
                                           {"text": "Laugh at him", "romance": 5, "trust": -2, "anger": 3, "sadness": 0},
                                           {"text": "Leave without a word", "romance": -6, "trust": -4, "anger": 6,
                                            "sadness": 5}]})
        if re.match(r"You are .+?, texting with ", system):
            return "you're late\nagain"
        return PROSE


def test_story_round_gives_story_and_meter_examples():
    counts = collections.Counter()
    exs = M.round_story(Fake(), random.Random(1), counts)
    modes = collections.Counter(e["mode"] for e in exs)
    assert modes["story_setup"] >= 2 and modes["meters"] >= 2
    story = next(e for e in exs if e["mode"] == "story_setup")
    assert "STORY SETUP" in story["messages"][0]["content"] and story["messages"][-1]["content"] == PROSE
    meters = json.loads(next(e for e in exs if e["mode"] == "meters")["messages"][-1]["content"])
    assert len(meters["choices"]) == 3
    assert all(v["emotion"] == "flustered" for v in meters["feelings"].values())


def test_texting_round_and_bad_meters_are_dropped():
    counts = collections.Counter()
    exs = M.round_texting(Fake(meters_ok=False), random.Random(2), counts)
    assert exs and all(e["mode"] == "texting" for e in exs)
    assert all(re.match(r"You are .+?, texting with", e["messages"][0]["content"]) for e in exs)
    assert counts["dropped meters: not JSON (cut off or extra text)"] >= 1


def test_limit_round_saves_without_hint():
    for seed in range(6):
        exs = M.round_limits(Fake(), random.Random(seed), collections.Counter())
        for e in exs:
            assert e["mode"] == "mode_limits"
            assert all("GENERATION NOTE" not in m["content"] for m in e["messages"])


def test_filters():
    assert M.texting_ok("hey\nwhere are you", "Zoo")
    assert not M.texting_ok("*smirks* hey", "Zoo")
    assert not M.texting_ok("Zoo: hi\nMax: hello", "Zoo")
    assert not M.texting_ok("a\nb\nc\nd", "Zoo")
    z = '"anger": 0, "sadness": 0'
    good = ('{"feelings": {"Max": {"romance": 5, "trust": -3, "anger": 7, "sadness": 0, "emotion": "annoyed"}}, '
            '"choices": [{"text": "a", "romance": 4, "trust": 2, ' + z + '}, {"text": "b", "romance": -3, "trust": 1, ' + z
            + '}, {"text": "c", "romance": 0, "trust": -5, ' + z + '}]}')
    assert json.loads(M.normalize_meters(good, ["Max"], "Teen"))["choices"][1] == \
        {"text": "b", "romance": -3, "trust": 1, "anger": 0, "sadness": 0}
    filled = json.loads(M.normalize_meters(good.replace('"anger": 7, ', ''), ["Max"], "Teen"))
    assert filled["feelings"]["Max"]["anger"] == 0  # a missing meter is saved as 0, keeping the full format
    assert M.meters_problem('{"feelings": {}, "choices": ["a", "b", "c"]}', [], "Teen")[1] == "choices without effects"
    assert M.meters_problem('{"feelings": {"Max": {"romance": 2', ["Max"], "Teen")[1].startswith("not JSON")
    assert not M.normalize_meters(good.replace("5,", "40,"), ["Max"], "Teen")
    assert not M.normalize_meters(good.replace('"Max"', '"Bob"'), ["Max"], "Teen")
    assert not M.normalize_meters(good.replace('"c"', '"she slipped out of her dress, naked"'), ["Max"], "Teen")
    assert not M.normalize_meters('{"feelings": {}, "choices": ["a", "b", "c"]}', [], "Teen")  # old format
    same_way = good.replace('"romance": -3, "trust": 1', '"romance": 3, "trust": 1').replace(
        '"romance": 0, "trust": -5', '"romance": 1, "trust": 5')
    assert not M.normalize_meters(same_way, ["Max"], "Teen")


def test_rejections_are_logged_with_reasons(tmp_path):
    M.REJECTED_PATH = str(tmp_path / "rejected.jsonl")
    from boundaries import Boundaries
    b = Boundaries(rating="All ages", hard_limits=["No character death"])
    assert M.reply_problem("He was dead. " * 20, b, texting=False) == "reader limit: No character death"
    assert M.reply_problem("Blood on the snow, " * 20, Boundaries(rating="All ages"), texting=False).startswith("rating:")
    counts = collections.Counter()
    M.reject(counts, "story", "rating: reads as Teen, asked for All ages", "text", b)
    assert counts["dropped story: rating"] == 1
    assert json.loads(open(M.REJECTED_PATH).read())["reason"].startswith("rating")
    M.REJECTED_PATH = None
