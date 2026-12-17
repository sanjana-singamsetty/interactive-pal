"""Prompts must grow by appending, so the model server can reuse the KV cache of the last request."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boundaries import Boundaries  # noqa: E402
from llm import CacheStats, cache_usage, detect_backend, request_extras  # noqa: E402
from story_engine import StoryEngine  # noqa: E402
from story_setup import SideCharacter  # noqa: E402
from test_engine import FakeClient, _setup  # noqa: E402


def _writer_calls(client):
    return [c for c in client.calls if c[0]["content"].startswith("You are a gifted")]


def _keeps_prefix(before, after):
    """Everything but the last message of `before` is sent again, unchanged, at the start of `after`."""
    return after[:len(before) - 1] == before[:-1]


def test_story_prompts_only_append():
    client = FakeClient()
    engine = StoryEngine(client, Boundaries(), _setup())
    story, _ = engine.begin("The storm broke.", "She ran.")
    engine.continue_story(story)
    engine.add_reader_passage(story, "Mira slammed the door.")
    engine.continue_story(story, "Kael follows her")
    engine.continue_story(story)
    calls = _writer_calls(client)
    assert len(calls) == 4
    for before, after in zip(calls, calls[1:]):
        assert _keeps_prefix(before, after)
    # feelings change every turn, so they are only in the newest message
    assert all("HOW THEY FEEL" not in m["content"] for m in calls[-1][:-1])
    assert "HOW THEY FEEL" in calls[-1][-1]["content"]
    assert "[Reader wrote] Mira slammed the door." in calls[-1][-3]["content"]


def test_story_prompt_restarts_cleanly_after_summary(monkeypatch):
    import config
    monkeypatch.setattr(config, "SUMMARIZE_EVERY", 1)
    monkeypatch.setattr(config, "RECENT_PASSAGES_IN_PROMPT", 1)
    client = FakeClient()
    engine = StoryEngine(client, Boundaries(), _setup())
    story, _ = engine.begin("a")
    engine.continue_story(story)
    engine.continue_story(story)
    assert story.summary == "Summary."
    last = _writer_calls(client)[-1]
    assert "STORY SO FAR (summary of the earlier parts):\nSummary." in last[1]["content"]
    assert len(last) == 4  # system, opening + summary, one recent passage, request


def test_texting_system_prompt_stays_the_same():
    client = FakeClient()
    engine = StoryEngine(client, Boundaries(), _setup(format="Text simulator"))
    story, _ = engine.start_texting("hey")
    engine.send_text(story, "meet me at the bridge")
    texts = [c for c in client.calls if c[0]["content"].startswith("You are Kael, texting")]
    assert texts[0][0] == texts[1][0]  # feelings moved, the system prompt didn't
    assert "HOW THEY FEEL" not in texts[0][0]["content"]
    assert texts[1][-1]["content"].startswith("(Private note for Kael")
    assert texts[1][-1]["content"].endswith("meet me at the bridge")
    assert story.chats["Kael"][-2]["content"] == "meet me at the bridge"  # the note isn't saved
    assert _keeps_prefix(texts[0], texts[1])


def test_character_chat_keeps_prefix():
    client = FakeClient()
    setup = _setup(side_characters=[SideCharacter("Nyx", "Best friend", "Loud.")])
    engine = StoryEngine(client, Boundaries(), setup)
    story, _ = engine.begin("a")
    engine.chat_with_character(story, "Kael", "Why did you save me?")
    engine.chat_with_character(story, "Kael", "Tell me the truth.")
    chats = [c for c in client.calls if c[0]["content"].startswith("You are Kael, a character")]
    assert len(chats) == 2 and _keeps_prefix(chats[0], chats[1])
    assert "HOW THEY FEEL" not in chats[0][0]["content"]


def test_chat_window_moves_in_steps():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(60)]
    starts = {StoryEngine._chat_window(history[:n])[0]["content"] for n in range(31, 41)}
    assert starts == {"10"}  # same start for ten messages in a row
    assert len(StoryEngine._chat_window(history[:30])) == 30
    assert StoryEngine._chat_window(history[:41])[0]["content"] == "20"


def test_backend_and_request_extras():
    assert detect_backend("http://localhost:11434/v1") == "ollama"
    assert detect_backend("http://llm:8080/v1") == "openai"
    assert detect_backend("http://llm:8080/v1", "llamacpp") == "llamacpp"
    assert request_extras("llamacpp", "none") == {
        "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
    assert request_extras("ollama", "none") == {"reasoning_effort": "none"}
    assert request_extras("openai", "default") == {}


def test_cache_usage_from_llamacpp_and_openai_replies():
    llamacpp = SimpleNamespace(model_extra={"timings": {"cache_n": 1800, "prompt_n": 200}}, usage=None)
    assert cache_usage(llamacpp) == (2000, 1800)
    usage = SimpleNamespace(prompt_tokens=1000, prompt_tokens_details=SimpleNamespace(cached_tokens=640))
    assert cache_usage(SimpleNamespace(model_extra={}, usage=usage)) == (1000, 640)
    ollama = SimpleNamespace(model_extra={}, usage=SimpleNamespace(prompt_tokens=10, prompt_tokens_details=None))
    assert cache_usage(ollama) is None
    stats = CacheStats()
    stats.add(cache_usage(llamacpp))
    stats.add(None)
    assert stats.calls == 1 and "90%" in stats.summary()
