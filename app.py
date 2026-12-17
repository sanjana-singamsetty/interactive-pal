"""Streamlit UI. Run with:  streamlit run app.py"""
import streamlit as st

import config
import ui_theme
from boundaries import RATINGS, TONES, Boundaries
from db import StoryDB, new_story_id
from llm import OpenAICompatClient
from story_engine import StoryEngine
from story_setup import (FANTASY_PLOTS, FORMATS, GENDERS, METERS, ROLES, ROMANCE_PLOTS, SIDE_ROLES, TRAITS,
                         CharacterProfile, SideCharacter, StorySetup)

st.set_page_config(page_title="Interactive PAL", page_icon="📖", layout="wide")
ui_theme.inject_css(st)


@st.cache_resource
def get_client() -> OpenAICompatClient:
    return OpenAICompatClient()


@st.cache_resource
def get_db() -> tuple[StoryDB, str]:
    """The example SQL database (db.py). If it can't be reached, the app still runs and saves nothing."""
    try:
        return StoryDB(), ""
    except Exception as e:  # e.g. a wrong DATABASE_URL
        return StoryDB("off"), f"{type(e).__name__}: {e}"


client = get_client()
db, db_error = get_db()
ss = st.session_state
ss.setdefault("story", None)

# ---------------- Sidebar: model status and boundaries ----------------
with st.sidebar:
    st.header("Story settings")
    try:
        available = client.list_models()
    except Exception:
        available = []
    if available:
        default = config.LLM_MODEL if config.LLM_MODEL in available else available[0]
        client.model = st.selectbox("Model", available, index=available.index(default),
                                    help="Models you've pulled in Ollama. Set LLM_MODEL in .env to change the default.")
    ok, status = client.ping()
    (st.success if ok else st.error)(f"{status}\n\n`{client.model}` at `{config.LLM_BASE_URL}`")
    if client.cache_stats.summary():
        st.caption("⚡ " + client.cache_stats.summary())

    ss.setdefault("look", "sweet")
    look = st.radio("Look", list(ui_theme.LOOKS), format_func=ui_theme.LOOKS.get, key="look", horizontal=True,
                    help="Sweet: pastel and cute. Cool: blues and stars. Dark: grown-up and moody.")
    tone = st.selectbox("Tone", TONES)
    st.caption(f"Colours: {ui_theme.theme_for(tone, look=look)['label']}, and they shift with your character's mood")
    rating = st.radio("Content rating", list(RATINGS), index=1, help="\n\n".join(
        f"**{k}**: {v}" for k, v in RATINGS.items()))
    limits_text = st.text_area("Your hard limits (one per line)",
                               placeholder="no character death\nno cheating\nno gore")
    bounds = Boundaries(tone=tone, rating=rating,
                        hard_limits=[l.strip() for l in limits_text.splitlines() if l.strip()])
    st.caption("Some limits always apply, whatever you choose here, such as no sexual content involving minors.")
    if db_error:
        st.warning(f"Stories aren't being saved: {db_error}")
    elif db.enabled:
        votes = db.feedback_counts()
        st.caption(f"💾 Stories are saved to `{db.label}` · 👍 {votes['up']} · 👎 {votes['down']}")

    if ss.story and st.button("Start a new story"):
        ss.story = None
        ss.pop("setup", None)
        ss.pop("texting_with", None)
        ss.pop("story_id", None)
        ss.pop("saved_sig", None)
        st.rerun()

# The page colours follow the tone, and the glow follows the mood of whoever you're with.
_lead = None
if ss.story:
    _with = ss.get("texting_with") or ss.story.main_character
    _lead = (next((c for c in ss.story.characters if c.name == _with and c.has_meters), None)
             or next((c for c in ss.story.characters if c.has_meters), None))
theme = ui_theme.apply_theme(st, tone, _lead.emotion if _lead else "", _lead.meters() if _lead else None, look)


def match_look_to_gender() -> None:
    """Picking your gender suggests a look. The Look switch in the sidebar can always change it."""
    ss.look = {"Man": "dark", "Woman": "sweet"}.get(ss.reader_gender, ss.look)


def show_result(result) -> None:
    """Keep the warning across st.rerun() so the reader sees it."""
    if not result.ok:
        ss.notice = result.reason or "That didn't work. Try again."
        st.warning(ss.notice)


if ss.get("notice"):
    st.warning(ss.pop("notice"))


def effect_tag(effect: dict | None) -> str:
    if not effect:
        return ""
    bits = [f"{METERS[k].split()[0]}{effect[k]:+d}" for k in METERS if effect.get(k)]
    return "  ·  " + " ".join(bits) if bits else ""


def feelings_panel(engine: StoryEngine, story, only: str | None = None) -> None:
    """Meters for the characters, right where the choices are, plus a way to change them by hand."""
    cards = [c for c in story.characters if c.has_meters and (only is None or c.name == only)]
    if not cards:
        return
    with st.container():
        ui_theme.render(st, ui_theme.feelings_html(
            [{"name": c.name, "emotion": c.emotion, "meters": c.meters()} for c in cards[:4]], look=look))
        with st.expander("✏️ Change feelings"):
            who = st.selectbox("Character", [c.name for c in cards], key=f"adj_who_{only}")
            card = next(c for c in cards if c.name == who)
            with st.form(f"adjust_{only}_{who}"):
                values = {key: st.slider(label, 0, 100, getattr(card, key)) for key, label in METERS.items()}
                mood = st.text_input("Mood", value=card.emotion)
                if st.form_submit_button("Save"):
                    engine.set_feelings(story, who, values, mood)
                    st.rerun()


def choice_buttons(story, key: str) -> str | None:
    """Suggested choices, one per row so the whole text shows, each with its effect on the feelings."""
    picked = None
    for i, choice in enumerate(story.choices):
        label = choice + effect_tag(story.choice_effects.get(choice))
        if st.button(label, key=f"{key}_{i}", use_container_width=True):
            picked = choice
    return picked


def feedback_buttons(kind: str, reply: str, key: str) -> None:
    """👍/👎 on the latest reply, saved in the database for the next round of training."""
    if not db.enabled or not reply:
        return
    votes = ss.setdefault("votes", {})
    if key in votes:
        st.caption("Thanks, saved 👍" if votes[key] > 0 else "Thanks, saved 👎")
        return
    up, down, _ = st.columns([1, 1, 10])
    for col, vote, icon in ((up, 1, "👍"), (down, -1, "👎")):
        if col.button(icon, key=f"fb_{key}_{vote}", help="Rate this reply. It helps train the next model."):
            db.add_feedback(ss.story_id, kind, reply, vote)
            votes[key] = vote
            st.rerun()


def stream_into(engine: StoryEngine, container) -> None:
    """Show the reply word by word in `container` while the model writes it."""
    box, status = container.empty(), container.empty()
    engine.on_token = lambda text: box.markdown(text + " ▌" if text else "*...*")
    engine.on_status = lambda msg: status.caption(msg) if msg else status.empty()


# ---------------- Setup: character, plot, format, opening ----------------
if ss.story is None:
    ui_theme.render(st, ui_theme.hero_html("Interactive PAL",
                               "Build your main character, pick a plot, then write how it begins.",
                               theme_label=theme["label"], look=look))

    who, plot = st.columns(2)
    with who:
        st.subheader("Main character")
        name = st.text_input("Name", placeholder="Kael")
        g, a = st.columns(2)
        gender = g.selectbox("Gender", GENDERS)
        age = a.number_input("Age", min_value=18, max_value=1000, value=25,
                             help="Romantic characters are always adults.")
        role = st.selectbox("Who are they?", ROLES)
        traits = st.multiselect("Personality traits (up to 5)", TRAITS, max_selections=5)
        personality = st.text_area("Personality in your words",
                                   placeholder="Cold to strangers, but fiercely loyal once you earn his trust.")
        appearance = st.text_input("Appearance", placeholder="Silver eyes, a scar along his jaw")
        st.subheader("You")
        y1, y2 = st.columns(2)
        reader_name = y1.text_input("Your character's name", placeholder="Mira")
        reader_gender = y2.selectbox("Your gender", GENDERS, key="reader_gender", on_change=match_look_to_gender)
    with plot:
        st.subheader("Plot")
        romance = st.multiselect("Romance plot", list(ROMANCE_PLOTS),
                                 help="\n\n".join(f"**{k}**: {v}" for k, v in ROMANCE_PLOTS.items()))
        fantasy = st.multiselect("Fantasy plot", list(FANTASY_PLOTS),
                                 help="\n\n".join(f"**{k}**: {v}" for k, v in FANTASY_PLOTS.items()))
        custom_plot = st.text_area("Your own plot idea (optional)",
                                   placeholder="A storm traps them together in an abandoned tower.")
        side_characters = []
        with st.expander("Side characters (optional, up to 3)"):
            for i in range(3):
                c1, c2 = st.columns([2, 2])
                side_name = c1.text_input("Name", key=f"side_name_{i}", placeholder=["Nyx", "Rook", "Vera"][i])
                side_role = c2.selectbox("Role", SIDE_ROLES, key=f"side_role_{i}")
                side_desc = st.text_input("About them", key=f"side_desc_{i}",
                                          placeholder="Loud, loyal, and always takes your side")
                if side_name.strip():
                    side_characters.append(SideCharacter(side_name.strip(), side_role, side_desc))
        st.subheader("Format")
        fmt = st.radio("How do you want to play?", list(FORMATS), horizontal=True,
                       captions=list(FORMATS.values()))
        who_name = name.strip() or "them"
        if fmt == "Story":
            opening = st.text_area("Your opening (a line or two)", height=100,
                                   placeholder="The dragon's last egg hatched on the night the stars went out.")
        else:
            opening = st.text_area(f"Your first text to {who_name}", height=100,
                                   placeholder="you left your sword at my door. again.")

    go = st.button("Begin", type="primary", disabled=not ok)
    if go:
        if not name.strip():
            st.warning("Give your main character a name.")
        elif not opening.strip():
            st.warning("Write your opening first.")
        else:
            setup = StorySetup(
                character=CharacterProfile(name=name.strip(), gender=gender, age=int(age), role=role,
                                           appearance=appearance, traits=traits, personality=personality),
                reader_name=reader_name.strip(), reader_gender=reader_gender,
                plots=romance + fantasy, custom_plot=custom_plot, format=fmt,
                side_characters=side_characters)
            engine = StoryEngine(client, bounds, setup)
            stream_into(engine, st.container(border=True))
            story, result = (engine.begin(opening) if fmt == "Story" else engine.start_texting(opening))
            if result.ok:
                ss.story, ss.setup = story, setup
                ss.story_id = new_story_id()
                st.rerun()
            show_result(result)
            ss.pop("notice", None)
    eval_rounds = ui_theme.load_eval_results()
    if eval_rounds:
        with st.expander("📊 How the story model scores"):
            ui_theme.render(st, ui_theme.eval_html(eval_rounds))
    st.stop()

engine = StoryEngine(client, bounds, ss.get("setup"))
story = ss.story
for event in story.events:
    st.toast(event)
story.events.clear()

# Save the story whenever it has grown since the last save.
ss.setdefault("story_id", new_story_id())
_size = (len(story.passages), sum(len(turns) for turns in story.chats.values()))
if db.enabled and ss.get("saved_sig") != _size:
    try:
        db.save_story(ss.story_id, story, tone=tone, rating=rating)
        ss.saved_sig = _size
    except Exception as e:
        st.caption(f"Couldn't save the story: {e}")

# ---------------- Text simulator ----------------
if story.format == "Text simulator":
    people = [c.name for c in story.characters] or [story.main_character]
    name = ss.get("texting_with") if ss.get("texting_with") in people else people[0]
    if len(people) > 1:
        name = st.radio("Texting", people, index=people.index(name), horizontal=True)
        if name != ss.get("texting_with"):
            ss.texting_with = name
            story.choices = []
    card = next((c for c in story.characters if c.name == name), None)
    feels = (card.emotion, card.meters()) if card else ("", None)
    ui_theme.render(st, ui_theme.chat_header_html(name, *feels, look=look))
    their_face = ui_theme.character_avatar(name, *feels, look=look)
    for turn in story.chats.get(name, []):
        with st.chat_message("user" if turn["role"] == "user" else "assistant",
                             avatar=ui_theme.reader_avatar(look) if turn["role"] == "user" else their_face):
            for line in turn["content"].splitlines():
                if line.strip():
                    st.write(line)
    _turns = story.chats.get(name, [])
    if _turns and _turns[-1]["role"] != "user":
        feedback_buttons("text", _turns[-1]["content"], f"text_{name}_{len(_turns)}")
    feelings_panel(engine, story, only=name)
    picked = None
    if story.choices:
        st.caption(f"Suggested replies (and how {story.choice_target or name} would feel)")
        picked = choice_buttons(story, "reply")
        if picked:
            engine.apply_choice(story, picked)
    msg = st.chat_input(f"Text {name}...") or picked
    if msg:
        with st.chat_message("user", avatar=ui_theme.reader_avatar(look)):
            st.write(msg)
        stream_into(engine, st.chat_message("assistant", avatar=their_face))
        show_result(engine.send_text(story, msg, to=name))
        st.rerun()
    with st.expander("Add someone new to text"):
        with st.form("add_contact", clear_on_submit=True):
            new_name = st.text_input("Name")
            new_desc = st.text_input("Who are they?", placeholder="Max's racing teammate, a terrible liar")
            if st.form_submit_button("Add"):
                verdict = engine.add_character(story, new_name, new_desc)
                if verdict.ok:
                    ss.texting_with = new_name.strip()
                    st.rerun()
                st.warning(verdict.reason)
    st.stop()

# ---------------- Story so far ----------------
ui_theme.render(st, ui_theme.hero_html("Your story", story.main_character and f"Starring {story.main_character}",
                           moods=ui_theme.hero_moods(theme["mood"]), theme_label=theme["label"], look=look))
for p in story.passages:
    if p.author == "reader":
        st.markdown(f"> ✍️ {p.text}")
    else:
        st.markdown(p.text)
if story.passages and story.passages[-1].author == "ai":
    feedback_buttons("story", story.passages[-1].text, f"story_{len(story.passages)}")
live = st.container()  # the next part appears here while it's being written
direction = None
feelings_panel(engine, story)
if story.choices:
    st.caption(f"What do you do? (and how {story.choice_target or 'they'} would feel)")
    direction = choice_buttons(story, "choice")
    if direction:
        engine.apply_choice(story, direction)
if st.button("Continue ▶", type="primary", help="Write the next short part of the story"):
    direction = ""
if direction is not None:
    if direction:
        live.markdown(f"> 👉 {direction}")
    stream_into(engine, live)
    show_result(engine.continue_story(story, direction))
    st.rerun()
st.divider()

# ---------------- What happens next ----------------
write_tab, chat_tab, ai_tab = st.tabs(["✍️ Write the next part", "💬 Talk to a character", "✨ Steer what happens"])

with write_tab:
    with st.form("write", clear_on_submit=True):
        text = st.text_area("Write what happens next", height=160)
        also_continue = st.checkbox("Then let the AI continue from my part", value=True)
        sent = st.form_submit_button("Add to story")
    if sent and text.strip():
        verdict = engine.add_reader_passage(story, text)
        if not verdict.ok:
            st.warning(verdict.reason)
        else:
            if also_continue:
                live.markdown(f"> ✍️ {text.strip()}")
                stream_into(engine, live)
                show_result(engine.continue_story(story))
            st.rerun()

with chat_tab:
    with st.expander("Add a character to the story"):
        with st.form("add_character", clear_on_submit=True):
            new_name = st.text_input("Name")
            new_desc = st.text_input("Who are they?", placeholder="Max's racing teammate, a terrible liar")
            if st.form_submit_button("Add"):
                verdict = engine.add_character(story, new_name, new_desc)
                if verdict.ok:
                    st.rerun()
                st.warning(verdict.reason)
    if st.button("Find other characters in the story"):
        with st.spinner("Reading the story for characters..."):
            engine.find_characters(story)
        st.rerun()
    names = [c.name for c in story.characters]
    custom = st.text_input("Character name", placeholder="Or type a name") if not names else ""
    name = st.selectbox("Who do you want to talk to?", names) if names else custom.strip()
    if name:
        desc = next((c.description for c in story.characters if c.name == name), "")
        if desc:
            st.caption(desc)
        card = next((c for c in story.characters if c.name == name), None)
        their_face = ui_theme.character_avatar(name, card.emotion if card else "",
                                               card.meters() if card and card.has_meters else None, look=look)
        for turn in story.chats.get(name, []):
            with st.chat_message("user" if turn["role"] == "user" else "assistant",
                                 avatar=ui_theme.reader_avatar(look) if turn["role"] == "user" else their_face):
                st.write(turn["content"])
        msg = st.chat_input(f"Say something to {name}...")
        if msg:
            with st.chat_message("user", avatar=ui_theme.reader_avatar(look)):
                st.write(msg)
            stream_into(engine, st.chat_message("assistant", avatar=their_face))
            show_result(engine.chat_with_character(story, name, msg))
            st.rerun()
        if story.chats.get(name) and st.button(f"Write what happens after talking to {name}"):
            stream_into(engine, live)
            show_result(engine.weave_chat_into_story(story, name))
            st.rerun()

with ai_tab:
    with st.form("continue"):
        direction = st.text_input("Optional: nudge the plot", placeholder="They finally admit how they feel")
        cont = st.form_submit_button("Continue with this")
    if cont:
        stream_into(engine, live)
        show_result(engine.continue_story(story, direction))
        st.rerun()
