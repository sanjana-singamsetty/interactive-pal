import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from db import StoryDB, new_story_id  # noqa: E402
from story_engine import Character, Passage, Story  # noqa: E402


def make_story():
    story = Story(opening="The egg hatched.", main_character="Kael", format="Story")
    story.passages = [Passage("ai", "Lyra lifted the egg."), Passage("reader", "I reach for it.")]
    story.characters = [Character("Kael", "A dragon rider", 40, 50, "wary")]
    return story


def test_save_update_feedback_and_export(tmp_path):
    db = StoryDB(f"sqlite:///{tmp_path / 'sub' / 'pal.db'}")
    sid = new_story_id()
    story = make_story()
    db.save_story(sid, story, tone="Cozy", rating="Teen")
    story.passages.append(Passage("ai", "Kael smiled."))
    db.save_story(sid, story, tone="Cozy", rating="Teen")  # updates, no second row
    rows = db.recent_stories()
    assert len(rows) == 1 and rows[0]["parts"] == 3 and rows[0]["main_character"] == "Kael"

    db.add_feedback(sid, "story", "Kael smiled.", 1)
    db.add_feedback(sid, "story", "Lyra lifted the egg.", -5)
    assert db.feedback_counts() == {"up": 1, "down": 1}

    out = tmp_path / "fb.jsonl"
    assert db.export_feedback(str(out)) == 2
    first = json.loads(out.read_text().splitlines()[0])
    assert first["vote"] == 1 and first["reply"] == "Kael smiled." and first["rating"] == "Teen"


def test_off_saves_nothing(tmp_path):
    db = StoryDB("off")
    assert not db.enabled and db.label == "off"
    db.save_story("x", make_story())
    db.add_feedback("x", "story", "r", 1)
    assert db.recent_stories() == [] and db.export_feedback(str(tmp_path / "f")) == 0


def test_bad_url_raises_so_the_app_can_fall_back():
    import pytest
    with pytest.raises(Exception):
        StoryDB("notadb://nowhere")
