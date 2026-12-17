"""The pastel theme is presentation only: these check it shows the right numbers and never trusts story text."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ui_theme  # noqa: E402
from story_setup import METERS  # noqa: E402


def test_every_meter_has_a_colour_and_a_name():
    assert set(ui_theme.METER_COLORS) == set(METERS) == set(ui_theme.METER_TRACKS) == set(ui_theme.METER_NAMES)


def test_mascot_is_stable_per_name():
    assert ui_theme.mascot_for("Kael") == ui_theme.mascot_for(" kael ")
    assert ui_theme.mascot_for("Kael") in ui_theme.MASCOTS


def test_mood_from_word_then_meters():
    assert ui_theme.mood_of("furious") == "angry"
    assert ui_theme.mood_of("flustered") == "shy"
    assert ui_theme.mood_of("", {"romance": 80, "trust": 10, "anger": 0, "sadness": 0}) == "love"
    assert ui_theme.mood_of("", {"romance": 10, "trust": 10, "anger": 0, "sadness": 70}) == "sad"
    assert ui_theme.mood_of("", {}) == "neutral"


def test_feelings_show_names_and_clamped_numbers():
    html = ui_theme.feelings_html([{"name": "Kael", "emotion": "smitten",
                                    "meters": {"romance": 130, "trust": 41, "anger": -5, "sadness": None}}])
    assert "Kael" in html and "Romance: 100 of 100" in html and "Trust: 41 of 100" in html
    assert "Anger: 0 of 100" in html and "Sadness: 0 of 100" in html
    assert "width:100%" in html


def test_story_text_is_escaped():
    evil = '<script>alert(1)</script>'
    for html in (ui_theme.feelings_html([{"name": evil, "emotion": evil, "meters": {}}]),
                 ui_theme.chat_header_html(evil, evil), ui_theme.hero_html(evil, evil),
                 ui_theme.eval_html([{"name": evil, "limits": .5}])):
        assert "<script>" not in html


def test_avatar_is_a_data_uri():
    assert ui_theme.character_avatar("Nyx", "sad").startswith("data:image/svg+xml;base64,")
    assert ui_theme.READER_AVATAR.startswith("data:image/svg+xml;base64,")


def test_eval_results_load_and_chart(tmp_path):
    assert ui_theme.load_eval_results(tmp_path / "missing.json") == []
    f = tmp_path / "eval_results.json"
    f.write_text(json.dumps({"rounds": [{"name": "Baseline", "limits": .88, "quality": 3.1},
                                        {"name": "Round 1", "limits": .93, "quality": 3.6}]}))
    rounds = ui_theme.load_eval_results(f)
    html = ui_theme.eval_html(rounds)
    assert "93%" in html and "+5 pts vs Baseline" in html and "+0.5 vs Baseline" in html
    assert "Show as a table" in html
    assert ui_theme.eval_html([{"name": "Baseline"}]) == ""


def test_every_tone_has_a_colour_theme():
    from boundaries import TONES
    assert set(TONES) <= set(ui_theme.TONE_THEMES)
    assert ui_theme.theme_for("not a tone")["label"] == ui_theme.DEFAULT_THEME["label"]


def test_mood_changes_glow_and_floaties():
    love, sad = ui_theme.theme_for("Mysterious", "love"), ui_theme.theme_for("Mysterious", "sad")
    assert love["label"] == sad["label"] == "Moonlit"
    assert love["glow"] != sad["glow"] and "♥" in love["floaties"]
    assert ui_theme.floaties_html(love) == ui_theme.floaties_html(love)  # no jumping on rerun
    assert "--pal-glow:" + love["glow"] in ui_theme.theme_vars_css(love)


def test_three_looks_cover_every_tone():
    from boundaries import TONES
    for look in ui_theme.LOOKS:
        labels = {ui_theme.theme_for(t, look=look)["label"] for t in TONES}
        assert len(labels) == len(TONES)
    assert ui_theme.theme_for(look="dark")["base"] == "#0d0e13"
    assert ui_theme.DARK_CSS in ui_theme.theme_vars_css(ui_theme.theme_for(look="dark"))
    assert ui_theme.DARK_CSS not in ui_theme.theme_vars_css(ui_theme.theme_for(look="cool"))


def test_dark_look_uses_emblems_not_mascots():
    html = ui_theme.feelings_html([{"name": "Kael", "emotion": "furious", "meters": {"anger": 80}}], look="dark")
    assert ">K</text>" in html and ui_theme.METER_COLORS_DARK["anger"] in html
    assert ui_theme.mascot_for("Kael", "cool") in ui_theme.COOL_MASCOTS
    assert ui_theme.reader_avatar("dark") != ui_theme.reader_avatar("sweet")
    assert "<script>" not in ui_theme.emblem_svg("<script>")
