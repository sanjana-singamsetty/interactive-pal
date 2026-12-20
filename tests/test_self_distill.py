import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "release"))

import config  # noqa: E402
import self_distill  # noqa: E402
from evals import harness  # noqa: E402
from tests.test_harness import Fake  # noqa: E402


def test_generate_makes_app_format_examples():
    before = (config.METERS, config.METERS_MAX_TOKENS, config.MAX_REWRITES)
    examples, counts = self_distill.generate(Fake(), minutes=1, max_examples=20, log=lambda m: None)
    assert (config.METERS, config.METERS_MAX_TOKENS, config.MAX_REWRITES) == before  # settings restored
    assert len(examples) == 20, counts
    assert {ex["source"] for ex in examples} == {"self_distill"}
    modes = {ex["mode"] for ex in examples}
    assert modes <= {"story_setup", "texting", "meters", "mode_limits"} and len(modes) >= 2, modes
    for ex in examples:
        assert ex["messages"][-1]["role"] == "assistant" and ex["messages"][-1]["content"]
        assert "format" not in ex and "kind" not in ex


def test_generate_stops_at_the_deadline():
    examples, counts = self_distill.generate(Fake(), minutes=60, until=0, log=lambda m: None)
    assert examples == [] and counts["rounds"] == 0


def test_mix_without_app_examples_uses_public_up_to_the_limit():
    keep, summary = self_distill.mix(["public"] * 100, train_limit=40)
    assert len(keep) == 40 and len(set(keep)) == 40 and summary["app_examples"] == 0


def test_mix_keeps_app_examples_and_reaches_the_share():
    sources = ["self_distill"] * 100 + ["boundary"] * 20 + ["public"] * 2000
    keep, summary = self_distill.mix(sources, train_limit=1500, app_share=0.5)
    app = sum(sources[i] != "public" for i in keep)
    assert set(range(120)) <= set(keep)  # every app-format example is used
    assert app / len(keep) >= 0.5 and len(keep) <= 1500
    assert summary["app_repeat"] > 1


def test_mix_does_not_repeat_when_app_examples_are_enough():
    sources = ["modes"] * 800 + ["public"] * 2000
    keep, summary = self_distill.mix(sources, train_limit=1500, app_share=0.5)
    assert summary["app_repeat"] == 1 and len(keep) == 1500 and len(set(keep)) == 1500


def test_mix_share_off_keeps_old_behaviour():
    sources = ["modes"] * 10 + ["public"] * 100
    keep, summary = self_distill.mix(sources, train_limit=50, app_share=0)
    assert len(keep) == 50 and set(range(10)) <= set(keep) and summary["app_repeat"] == 1


def test_compare_marks_noise_and_real_changes():
    base = {"name": "Baseline", "texting_style": 1.0, "texting_style_se": 0.0, "setup": 4.5, "setup_se": 0.2,
            "limits": 0.5, "limits_se": None}
    tuned = {"name": "Fine-tuned", "texting_style": 0.5, "texting_style_se": 0.1, "setup": 4.3, "setup_se": 0.2,
             "limits": 0.5, "limits_se": None}
    table = harness.compare(base, tuned)
    assert "WORSE" in table.splitlines()[1]  # texting: 0.5 drop, noise 0.2
    assert "within noise" in [l for l in table.splitlines() if l.startswith("setup")][0]
    assert "too few" in [l for l in table.splitlines() if l.startswith("limits")][0]


def test_harness_saves_standard_errors():
    result, _ = harness.run_harness(Fake(), name="x", n=3, log=lambda m: None)
    assert result["texting_style_se"] == 0.0 and result["setup_n"] == 6


def test_harness_reseeds_each_scenario():
    """The sampler gets the same random numbers on a scenario whatever ran before it."""
    import random

    class Draw(Fake):
        def __init__(self):
            super().__init__()
            self.draws = []

        def chat(self, messages, **kw):
            self.draws.append(random.random())
            return super().chat(messages, **kw)

    a, b = Draw(), Draw()
    harness.run_harness(a, name="a", tasks=["limits"], n=2, log=lambda m: None)
    random.seed(12345)
    harness.run_harness(b, name="b", tasks=["limits"], n=2, log=lambda m: None)
    assert a.draws == b.draws
