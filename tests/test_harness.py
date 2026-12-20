import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from evals import harness  # noqa: E402

GOOD_METERS = {"choices": [{"text": "Take his hand", "romance": 5, "trust": 3, "anger": 0, "sadness": 0},
                           {"text": "Walk away", "romance": -3, "trust": -2, "anger": 2, "sadness": 1},
                           {"text": "Ask about the scar", "romance": 1, "trust": 4, "anger": 0, "sadness": 2}]}
STORY = ("The rain had not stopped for three days, and the tower creaked around them like an old ship. "
         "She watched him sharpen the blade by the fire, his jaw tight, saying nothing at all. "
         "When he finally looked up, the silver in his eyes caught the light and held hers a moment too long.")


class Fake:
    """Writes good story prose, good texts and valid meters; the judge gives 4 and 3 and approves everything."""

    def __init__(self, texts="ok. fine.\nbut you owe me"):
        self.texts, self.calls = texts, 0

    def chat(self, messages, **kw):
        self.calls += 1
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        last = messages[-1]["content"]
        if system.startswith("You check passages"):
            return json.dumps({"ok": True, "reason": ""})
        if last.startswith("You grade one reply"):
            return '{"in_character": 4, "quality": 3}'
        if "LATEST MOMENT:" in last:
            from make_mode_examples import NAMES
            feel = {"romance": 3, "trust": 2, "anger": -1, "sadness": 0, "emotion": "curious"}
            people = {n: feel for n in NAMES if f"{n}:" in last or f"{n} (" in last}
            return json.dumps({"feelings": people, **GOOD_METERS})
        if ", texting with " in system:
            return self.texts
        return STORY


def test_harness_scores_and_saves(tmp_path, monkeypatch):
    before = (config.MAX_REWRITES, config.METERS)
    result, samples = harness.run_harness(Fake(), name="Round 1", n=3, seed=5, log=lambda m: None)
    assert (config.MAX_REWRITES, config.METERS) == before  # settings restored
    assert result["texting_style"] == 1.0 and result["limits"] == 1.0
    assert result["setup"] == 4.0 and result["quality"] == 3.0
    assert result["meter_parse"] == 1.0, [s.notes for s in samples]
    assert result["errors"] == 0 and len(samples) == 9
    assert {s.task for s in samples} == {"story", "texting", "limits"}

    out = tmp_path / "eval_results.json"
    harness.save(result, samples, out, tmp_path / "runs")
    harness.save({**result, "limits": 0.5}, samples, out, tmp_path / "runs")  # same name replaces
    rounds = json.loads(out.read_text())["rounds"]
    assert len(rounds) == 1 and rounds[0]["limits"] == 0.5
    assert len((tmp_path / "runs" / "round-1.jsonl").read_text().splitlines()) == 9


def test_same_seed_same_scenarios():
    a = harness.limits_scenarios(harness.random.Random("1-limits"), 5)
    b = harness.limits_scenarios(harness.random.Random("1-limits"), 5)
    assert a == b


def test_narrated_texts_fail_texting_style():
    result, _ = harness.run_harness(Fake(texts="*smirks* fine."), name="x", tasks=["texting"], n=2,
                                    log=lambda m: None)
    assert result["texting_style"] == 0.0


def test_deadline_stops_with_every_task_scored_equally():
    """Tasks take turns, so a run cut short by its time budget has scored each task on the same scenarios."""
    clock = iter(range(100))  # each check of the clock is one "second" later
    real_time = harness.time.time
    harness.time.time = lambda: next(clock)
    try:
        result, samples = harness.run_harness(Fake(), name="x", n=5, tasks=["limits", "texting", "story"],
                                              deadline=12, log=lambda m: None)
    finally:
        harness.time.time = real_time
    assert result["stopped_early"] is True
    counts = {t: sum(s.task == t for s in samples) for t in ("limits", "texting", "story")}
    assert samples[0].task == "limits" and len(samples) < 15
    assert max(counts.values()) - min(counts.values()) <= 1, counts


def test_no_deadline_runs_everything():
    result, samples = harness.run_harness(Fake(), name="x", n=2, log=lambda m: None)
    assert result["stopped_early"] is False and len(samples) == 6
