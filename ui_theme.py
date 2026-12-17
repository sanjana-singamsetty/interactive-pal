"""Presentation only: the pastel theme, the little characters and the charts.

Nothing in here changes what the story engine does or what the content limits allow.
Every function returns an HTML string (or injects CSS), so it can be tested without Streamlit.
Text that came from the model or the reader is always escaped before it goes into HTML.
"""
from __future__ import annotations

import base64
import json
import zlib
from html import escape
from pathlib import Path

# ---------------------------------------------------------------- colours
# Page and ink. Text ink is a deep plum, never a series colour.
INK = "#3d2c4e"
INK_SOFT = "#6e5f7d"
SURFACE = "#ffffff"
GRID = "#efe7f5"
BASELINE = "#cfc3da"

# The four feelings. Checked with the dataviz validator against the white card surface
# (adjacent CVD ΔE ≥ 13, normal-vision ΔE ≥ 26). Orange sits under 3:1, so every bar
# also prints its name and number (the required relief).
METER_COLORS = {"romance": "#e0558f", "trust": "#3d8fe0", "anger": "#f07a3a", "sadness": "#8a6ae6"}
# The unfilled track is a lighter step of the same hue.
METER_TRACKS = {"romance": "#fbe1ec", "trust": "#deebfb", "anger": "#fde6d9", "sadness": "#ebe5fc"}
# Dark look: the same four hues stepped for the dark card (#191a22). Validator: in band, CVD ΔE ≥ 13.7, all ≥ 3:1.
METER_COLORS_DARK = {"romance": "#e05a8f", "trust": "#3f8fe6", "anger": "#e8793a", "sadness": "#8f72ee"}
METER_TRACKS_DARK = {"romance": "#3b2431", "trust": "#1e2b40", "anger": "#3b2a20", "sadness": "#2a2442"}
METER_NAMES = {"romance": "Romance", "trust": "Trust", "anger": "Anger", "sadness": "Sadness"}
METER_ICONS = {"romance": "💗", "trust": "🤝", "anger": "😠", "sadness": "😢"}

EVAL_ACCENT = "#8a6ae6"  # one series per small chart, so one hue
EVAL_BASE = "#a99bb5"  # the baseline round, de-emphasised

# ---------------------------------------------------------------- characters
# Original little mascots, drawn here from simple shapes. One is picked per character name.
MASCOTS = ["bunny", "dragon", "lamb", "star"]
# The "Cool" look: a little robot and blue / gold versions of the others.
COOL_MASCOTS = ["robot", "dragon_blue", "storm", "star_gold"]
MASCOT_NAMES = {"bunny": "Mochi", "dragon": "Puff", "lamb": "Fluff", "star": "Pip", "sprout": "Sprout",
                "robot": "Zap", "dragon_blue": "Drake", "storm": "Storm", "star_gold": "Nova", "sprout_cool": "Sprout"}
# Recoloured mascots: (base mascot, {old colour: new colour}).
_RECOLOR = {
    "dragon_blue": ("dragon", {"#9edfc9": "#8fbcef", "#c4f0e0": "#cde2fb", "#9fdcc6": "#94b9e6",
                               "#e6fbf3": "#eef5ff", "#ffe08a": "#ffcf5c"}),
    "storm": ("lamb", {"#e4d9ff": "#d3dceb", "#ece5ff": "#e6ecf5", "#cbbaf7": "#a9b8d0"}),
    "star_gold": ("star", {"#ffe0bd": "#ffe9a6", "#ffc996": "#f5c84c", "#ffd36e": "#7fb8f0"}),
    "sprout_cool": ("sprout", {"#fff1b3": "#d9efff", "#f5dc86": "#a9cdee"}),
}
_EYE = "#4a3550"
_BLUSH = "#ff9fbf"


def mascots(look: str = "sweet") -> list[str]:
    return COOL_MASCOTS if look == "cool" else MASCOTS


def mascot_for(name: str, look: str = "sweet") -> str:
    """Same name, same mascot, every run."""
    cast = mascots(look)
    return cast[zlib.crc32(name.strip().lower().encode()) % len(cast)]


_MOOD_WORDS = {
    "love": ["love", "smitten", "adoring", "affection", "tender", "warm", "flirt", "yearn", "longing", "besotted"],
    "shy": ["fluster", "shy", "blush", "embarrass", "nervous", "awkward", "bashful", "curious", "intrigued"],
    "angry": ["ang", "furious", "irritat", "annoy", "mad", "rage", "bitter", "cold", "hostile", "jealous",
              "frustrat", "defensive", "resent"],
    "sad": ["sad", "hurt", "lonely", "grief", "heartbr", "upset", "tear", "melanchol", "wistful", "guilt",
            "worried", "anxious", "afraid", "scared"],
    "happy": ["happy", "joy", "amused", "playful", "excited", "cheer", "glad", "relieved", "content", "teasing",
              "hopeful", "delight", "smug"],
}


def mood_of(emotion: str = "", meters: dict | None = None) -> str:
    """The face to draw: from the mood word first, then from the strongest feeling."""
    word = (emotion or "").lower()
    for mood, stems in _MOOD_WORDS.items():
        if any(s in word for s in stems):
            return mood
    m = meters or {}
    if (m.get("anger") or 0) >= 60:
        return "angry"
    if (m.get("sadness") or 0) >= 60:
        return "sad"
    if (m.get("romance") or 0) >= 60:
        return "love"
    if (m.get("trust") or 0) >= 60:
        return "happy"
    return "neutral"


def _face(mood: str) -> str:
    e, b = _EYE, _BLUSH
    blush = (f'<ellipse cx="33" cy="66" rx="6" ry="3.6" fill="{b}" opacity=".75"/>'
             f'<ellipse cx="67" cy="66" rx="6" ry="3.6" fill="{b}" opacity=".75"/>')
    dot_eyes = (f'<circle cx="40" cy="57" r="4" fill="{e}"/><circle cx="60" cy="57" r="4" fill="{e}"/>'
                '<circle cx="41.4" cy="55.6" r="1.4" fill="#fff"/><circle cx="61.4" cy="55.6" r="1.4" fill="#fff"/>')
    arc_eyes = (f'<path d="M35 58 Q40 52 45 58" stroke="{e}" stroke-width="2.6" fill="none" stroke-linecap="round"/>'
                f'<path d="M55 58 Q60 52 65 58" stroke="{e}" stroke-width="2.6" fill="none" stroke-linecap="round"/>')
    shut_eyes = (f'<path d="M35 56 Q40 61 45 56" stroke="{e}" stroke-width="2.6" fill="none" stroke-linecap="round"/>'
                 f'<path d="M55 56 Q60 61 65 56" stroke="{e}" stroke-width="2.6" fill="none" stroke-linecap="round"/>')
    smile = f'<path d="M45 66 Q50 71 55 66" stroke="{e}" stroke-width="2.4" fill="none" stroke-linecap="round"/>'
    if mood == "happy":
        return (arc_eyes + blush
                + f'<path d="M44 65 Q50 74 56 65 Z" fill="{e}"/><path d="M47 68.5 Q50 71 53 68.5" fill="#ff8fae"/>')
    if mood == "love":
        return (shut_eyes + blush.replace('opacity=".75"', 'opacity="1"') + smile
                + '<path d="M82 22 c-3-5-10-2-8 3 l8 8 8-8 c2-5-5-8-8-3z" fill="#ff6fa3"/>')
    if mood == "shy":
        return (dot_eyes + blush.replace('opacity=".75"', 'opacity="1"')
                + f'<path d="M45 68 q2.5-2 5 0 q2.5 2 5 0" stroke="{e}" stroke-width="2.2" fill="none" '
                  'stroke-linecap="round"/><path d="M80 30 q-4 7 0 9 q4-2 0-9z" fill="#9fd4ff"/>')
    if mood == "sad":
        return (dot_eyes
                + f'<path d="M34 49 L45 51" stroke="{e}" stroke-width="2.2" stroke-linecap="round"/>'
                  f'<path d="M66 49 L55 51" stroke="{e}" stroke-width="2.2" stroke-linecap="round"/>'
                + f'<path d="M45 70 Q50 65 55 70" stroke="{e}" stroke-width="2.4" fill="none" stroke-linecap="round"/>'
                + '<path d="M38 62 q-3 6 0 8 q3-2 0-8z" fill="#8ccaff"/>')
    if mood == "angry":
        return (dot_eyes
                + f'<path d="M33 50 L45 54" stroke="{e}" stroke-width="2.6" stroke-linecap="round"/>'
                  f'<path d="M67 50 L55 54" stroke="{e}" stroke-width="2.6" stroke-linecap="round"/>'
                + f'<path d="M44 69 Q50 65 56 69" stroke="{e}" stroke-width="2.4" fill="none" stroke-linecap="round"/>'
                + '<g stroke="#ff6b6b" stroke-width="2.6" stroke-linecap="round">'
                  '<path d="M76 22 q4 4 0 8"/><path d="M84 22 q-4 4 0 8"/><path d="M76 34 q4-4 8 0"/></g>')
    return dot_eyes + blush + smile  # neutral


def _body(kind: str) -> str:
    if kind in _RECOLOR:
        base, cmap = _RECOLOR[kind]
        body = _body(base)
        for old, new in cmap.items():
            body = body.replace(old, new)
        return body
    if kind == "robot":
        return ('<path d="M50 19 L50 9" stroke="#a9c3e6" stroke-width="3" stroke-linecap="round"/>'
                '<circle cx="50" cy="8" r="4.5" fill="#ffd36e"/>'
                '<rect x="7" y="46" width="11" height="20" rx="5" fill="#a9c3e6"/>'
                '<rect x="82" y="46" width="11" height="20" rx="5" fill="#a9c3e6"/>'
                '<rect x="15" y="19" width="70" height="70" rx="24" fill="#cfe0f5" stroke="#a9c3e6" stroke-width="2"/>'
                '<rect x="23" y="38" width="54" height="40" rx="15" fill="#f2f8ff"/>'
                '<circle cx="28" cy="28" r="2.4" fill="#8fd3c0"/><circle cx="36" cy="28" r="2.4" fill="#ffb36b"/>')
    if kind == "bunny":
        return ('<ellipse cx="35" cy="27" rx="8.5" ry="19" fill="#ffc6dc" transform="rotate(-12 35 27)"/>'
                '<ellipse cx="35" cy="29" rx="4.2" ry="13" fill="#ff9fc4" transform="rotate(-12 35 29)"/>'
                '<ellipse cx="65" cy="27" rx="8.5" ry="19" fill="#ffc6dc" transform="rotate(14 65 27)"/>'
                '<ellipse cx="65" cy="29" rx="4.2" ry="13" fill="#ff9fc4" transform="rotate(14 65 29)"/>'
                '<ellipse cx="50" cy="62" rx="34" ry="30" fill="#ffd6e6"/>'
                '<ellipse cx="50" cy="62" rx="34" ry="30" fill="none" stroke="#f7b3cf" stroke-width="2"/>')
    if kind == "dragon":
        return ('<path d="M14 48 Q4 30 22 34 Q18 42 26 46z" fill="#9edfc9"/>'
                '<path d="M86 48 Q96 30 78 34 Q82 42 74 46z" fill="#9edfc9"/>'
                '<path d="M36 34 L33 20 L42 30z" fill="#ffe08a"/><path d="M64 34 L67 20 L58 30z" fill="#ffe08a"/>'
                '<ellipse cx="50" cy="60" rx="33" ry="31" fill="#c4f0e0"/>'
                '<ellipse cx="50" cy="60" rx="33" ry="31" fill="none" stroke="#9fdcc6" stroke-width="2"/>'
                '<ellipse cx="50" cy="80" rx="15" ry="8" fill="#e6fbf3"/>'
                '<circle cx="44" cy="38" r="2.4" fill="#9fdcc6"/><circle cx="56" cy="38" r="2.4" fill="#9fdcc6"/>')
    if kind == "lamb":
        puffs = "".join(f'<circle cx="{50 + 32 * x}" cy="{60 + 28 * y}" r="11" fill="#e4d9ff"/>'
                        for x, y in [(-.95, -.2), (-.75, -.75), (-.25, -1.05), (.25, -1.05), (.75, -.75),
                                     (.95, -.2), (.85, .45), (.4, .85), (-.4, .85), (-.85, .45)])
        return (puffs + '<ellipse cx="50" cy="61" rx="30" ry="27" fill="#ece5ff"/>'
                '<ellipse cx="22" cy="54" rx="9" ry="5" fill="#cbbaf7" transform="rotate(-25 22 54)"/>'
                '<ellipse cx="78" cy="54" rx="9" ry="5" fill="#cbbaf7" transform="rotate(25 78 54)"/>')
    if kind == "star":
        return ('<path d="M50 8 L62 36 L92 38 L69 58 L77 88 L50 72 L23 88 L31 58 L8 38 L38 36z" '
                'fill="#ffe0bd" stroke="#ffe0bd" stroke-width="12" stroke-linejoin="round"/>'
                '<path d="M50 8 L62 36 L92 38 L69 58 L77 88 L50 72 L23 88 L31 58 L8 38 L38 36z" '
                'fill="none" stroke="#ffc996" stroke-width="2" stroke-linejoin="round" '
                'transform="translate(50 50) scale(1.13) translate(-50 -50)"/>'
                '<circle cx="30" cy="20" r="2" fill="#ffd36e"/><circle cx="74" cy="16" r="2.6" fill="#ffd36e"/>')
    # sprout: the reader
    return ('<path d="M50 30 Q49 20 50 14" stroke="#7cc98f" stroke-width="3" fill="none" stroke-linecap="round"/>'
            '<path d="M50 18 Q38 6 30 16 Q40 24 50 18z" fill="#a6e3b4"/>'
            '<path d="M50 18 Q62 6 70 16 Q60 24 50 18z" fill="#bdebc8"/>'
            '<ellipse cx="50" cy="60" rx="33" ry="30" fill="#fff1b3"/>'
            '<ellipse cx="50" cy="60" rx="33" ry="30" fill="none" stroke="#f5dc86" stroke-width="2"/>')


def mascot_svg(kind: str, mood: str = "neutral", size: int = 64, label: str = "") -> str:
    title = f"<title>{escape(label)}</title>" if label else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="{size}" height="{size}" '
            f'role="img" aria-label="{escape(label or MASCOT_NAMES.get(kind, kind))}">{title}'
            f'{_body(kind)}{_face(mood)}</svg>')


def avatar_uri(kind: str, mood: str = "neutral") -> str:
    """A data URI that st.chat_message(avatar=...) accepts."""
    return "data:image/svg+xml;base64," + base64.b64encode(mascot_svg(kind, mood, 96).encode()).decode()


DARK_MOOD_RING = {"love": "#e05a7f", "angry": "#e0603a", "sad": "#5f8de0", "shy": "#c9a24b",
                  "happy": "#d9b45a", "neutral": "#8b8fa3"}
DARK_MOOD_GLYPH = {"love": "♥", "angry": "⚔", "sad": "☂", "shy": "✦", "happy": "☀", "neutral": "☾"}


def emblem_svg(name: str, mood: str = "neutral", size: int = 64, label: str = "") -> str:
    """The Dark look's portrait: a monogram seal ringed in the mood's colour. No cute faces."""
    ring = DARK_MOOD_RING.get(mood, DARK_MOOD_RING["neutral"])
    letter = escape((name.strip()[:1] or "?").upper())
    glyph = DARK_MOOD_GLYPH.get(mood, "☾")
    title = f"<title>{escape(label)}</title>" if label else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="{size}" height="{size}" '
            f'role="img" aria-label="{escape(label or name)}">{title}'
            f'<circle cx="50" cy="50" r="46" fill="#14151c"/>'
            f'<circle cx="50" cy="50" r="44" fill="none" stroke="{ring}" stroke-width="3"/>'
            f'<circle cx="50" cy="50" r="37" fill="none" stroke="{ring}" stroke-opacity=".35" stroke-width="1" '
            f'stroke-dasharray="2 4"/>'
            f'<text x="50" y="62" text-anchor="middle" font-family="Cinzel, Georgia, serif" font-size="38" '
            f'font-weight="700" fill="#ece8f2">{letter}</text>'
            f'<circle cx="50" cy="90" r="9" fill="#14151c" stroke="{ring}" stroke-width="1.5"/>'
            f'<text x="50" y="94.5" text-anchor="middle" font-size="11" fill="{ring}">{glyph}</text></svg>')


def portrait_svg(name: str, mood: str = "neutral", size: int = 64, label: str = "", look: str = "sweet") -> str:
    if look == "dark":
        return emblem_svg(name, mood, size, label)
    return mascot_svg(mascot_for(name, look), mood, size, label)


def character_avatar(name: str, emotion: str = "", meters: dict | None = None, look: str = "sweet") -> str:
    mood = mood_of(emotion, meters)
    if look == "dark":
        svg = emblem_svg(name, mood, 96)
        return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return avatar_uri(mascot_for(name, look), mood)


READER_AVATAR = avatar_uri("sprout", "happy")
READER_AVATAR_COOL = avatar_uri("sprout_cool", "happy")


READER_AVATAR_DARK = "data:image/svg+xml;base64," + base64.b64encode(
    emblem_svg("✦", "neutral", 96).encode()).decode()


def reader_avatar(look: str = "sweet") -> str:
    return {"cool": READER_AVATAR_COOL, "dark": READER_AVATAR_DARK}.get(look, READER_AVATAR)

# ---------------------------------------------------------------- page theme
# ---------------------------------------------------------------- colour themes
# The page colours follow the story's tone, and the glow and floating bits follow the lead
# character's mood. Only the decoration changes: the feelings colours above stay fixed.
# a, b, c: the three pastel washes. accent / accent2: buttons, borders, title gradient. edge: soft shadows.
TONE_THEMES = {
    "Romantic & tender": dict(label="Rose petal", a="#ffd6e8", b="#f3e3ff", c="#ffeef5",
                              accent="#ff8fbf", accent2="#c3a6ff", edge="#f6cfe0"),
    "Epic & adventurous": dict(label="Sunrise", a="#ffe2c6", b="#fff3c4", c="#dcecff",
                               accent="#ff9f80", accent2="#8fc3ff", edge="#f8dcc4"),
    "Whimsical & light": dict(label="Fairy mint", a="#d9f7ec", b="#fff6c9", c="#ece6ff",
                              accent="#5fd0a8", accent2="#ffa9cb", edge="#cdeee1"),
    "Dark & brooding": dict(label="Twilight lilac", a="#e0d6ff", b="#d9e3ff", c="#f3dcff",
                            accent="#9f87f0", accent2="#e48fc4", edge="#dcd1f7"),
    "Mysterious": dict(label="Moonlit", a="#dfe7ff", b="#ece0ff", c="#d8f3f7",
                       accent="#8aa4f5", accent2="#b98cf0", edge="#d6def7"),
    "Bittersweet": dict(label="Lavender rain", a="#e6e0f7", b="#ffe0ea", c="#dfeef9",
                        accent="#b393e8", accent2="#f39ab8", edge="#e2d9f3"),
    "Playful & flirty": dict(label="Strawberry pop", a="#ffd3df", b="#fff0c7", c="#ffe0f5",
                             accent="#ff7fa8", accent2="#ffb36b", edge="#f8cfda"),
}
DEFAULT_THEME = TONE_THEMES["Romantic & tender"]

# The "Cool" look: blues, teals and slate, stars instead of hearts. Same tones, same idea.
COOL_TONE_THEMES = {
    "Romantic & tender": dict(label="Ocean breeze", a="#d6ecff", b="#dcf5f0", c="#e6eaff",
                              accent="#3f95e0", accent2="#36b5a3", edge="#cbdcf0"),
    "Epic & adventurous": dict(label="Dragon fire", a="#ffe0c9", b="#d8e6ff", c="#fff0bf",
                               accent="#ec7d40", accent2="#4a80dc", edge="#e3d6cc"),
    "Whimsical & light": dict(label="Mint arcade", a="#d2f5e8", b="#dbedff", c="#eef8cc",
                              accent="#25a881", accent2="#4f98ea", edge="#c8e6db"),
    "Dark & brooding": dict(label="Midnight", a="#d3daf0", b="#dad4f0", c="#d3e4ec",
                            accent="#4a5ec4", accent2="#7657d0", edge="#c6cee6"),
    "Mysterious": dict(label="Starfield", a="#dbe2f6", b="#d6ecf6", c="#e4def6",
                       accent="#5672dc", accent2="#2fa9c4", edge="#d0d8ee"),
    "Bittersweet": dict(label="Rainy slate", a="#dde5ee", b="#e1def0", c="#d6eaf1",
                        accent="#5f7ca3", accent2="#8072c2", edge="#d1dae5"),
    "Playful & flirty": dict(label="Skate park", a="#d5f1ff", b="#fff0c0", c="#dcf5e1",
                             accent="#2496da", accent2="#ee9f2e", edge="#cbe3f0"),
}
DEFAULT_COOL_THEME = COOL_TONE_THEMES["Romantic & tender"]

# The "Dark" look: grown-up, near-black, jewel-toned accents, embers instead of hearts.
# a, b, c are dark washes; accent / accent2 glow on top of them.
DARK_TONE_THEMES = {
    "Romantic & tender": dict(label="Velvet rose", a="#2a1520", b="#1b1626", c="#24141c",
                              accent="#d94f7a", accent2="#b0872f", edge="#3a2430"),
    "Epic & adventurous": dict(label="Ember & steel", a="#2b1a12", b="#151b26", c="#261d10",
                               accent="#e0722e", accent2="#c9a24b", edge="#3a2a20"),
    "Whimsical & light": dict(label="Emerald night", a="#0f2420", b="#141a26", c="#1a2414",
                              accent="#2fb38a", accent2="#c9a24b", edge="#1f3a32"),
    "Dark & brooding": dict(label="Obsidian", a="#1a1420", b="#121318", c="#1e1018",
                            accent="#9b2335", accent2="#6d5bd0", edge="#2c2230"),
    "Mysterious": dict(label="Witching hour", a="#161a2e", b="#1c1428", c="#0f1f26",
                       accent="#6b7cf0", accent2="#36b0c9", edge="#262a44"),
    "Bittersweet": dict(label="Ash & wine", a="#21161c", b="#171a22", c="#1c1820",
                        accent="#a14a6a", accent2="#7c8aa8", edge="#30242c"),
    "Playful & flirty": dict(label="Neon noir", a="#24122a", b="#10202a", c="#2a1a12",
                             accent="#e0458f", accent2="#38b6e8", edge="#3a2040"),
}
DEFAULT_DARK_THEME = DARK_TONE_THEMES["Romantic & tender"]
DARK_INK = "#ece8f2"
DARK_INK_SOFT = "#a39fb2"
DARK_MOOD_GLOW = {"love": "#4a1a2c", "happy": "#3a3018", "shy": "#3a2a1a", "sad": "#16243e",
                  "angry": "#401a12", "neutral": "#221d30"}
DARK_FLOATIES = "·•·✦·•"
LOOKS = {"sweet": "🌸 Sweet", "cool": "🌊 Cool", "dark": "🌙 Dark"}
COOL_INK = "#22304a"
COOL_INK_SOFT = "#5b6880"

# Mood: a glow tint and the little things that float up the page.
MOOD_GLOW = {"love": "#ffc2dc", "happy": "#fff0b3", "shy": "#ffdcc9", "sad": "#cfe0ff",
             "angry": "#ffcabd", "neutral": "#f0e6ff"}
MOOD_FLOATIES = {"love": "♥♡♥✦♡♥", "happy": "✿✦❀✧✿★", "shy": "♡✧♡✿✧♡", "sad": "☁✧☂☁✦☁",
                 "angry": "✦⚡✧✦⚡✧", "neutral": "✦♡✧✿♡✦"}
COOL_FLOATIES = {"love": "★✦☾✧★✦", "happy": "★✦✧⚡★✦", "shy": "✧☾✦✧☾✦", "sad": "☁☂✧☁☂☁",
                 "angry": "⚡✦⚡✧⚡✦", "neutral": "★✦☾✧✦★"}


def theme_for(tone: str = "", mood: str = "neutral", look: str = "sweet") -> dict:
    """look: "sweet" (pastel pinks, hearts), "cool" (blues, stars, a robot friend) or "dark" (mature, near-black)."""
    if look == "dark":
        t = dict(DARK_TONE_THEMES.get(tone, DEFAULT_DARK_THEME))
        t.update(glow=DARK_MOOD_GLOW.get(mood, DARK_MOOD_GLOW["neutral"]), floaties=DARK_FLOATIES, mood=mood,
                 look="dark", ink=DARK_INK, soft=DARK_INK_SOFT, base="#0d0e13", mark="")
        return t
    cool = look == "cool"
    t = dict((COOL_TONE_THEMES.get(tone, DEFAULT_COOL_THEME)) if cool else TONE_THEMES.get(tone, DEFAULT_THEME))
    t["glow"] = MOOD_GLOW.get(mood, MOOD_GLOW["neutral"])
    t["floaties"] = (COOL_FLOATIES if cool else MOOD_FLOATIES).get(mood, MOOD_FLOATIES["neutral"])
    t["mood"], t["look"] = mood, ("cool" if cool else "sweet")
    t["ink"], t["soft"] = (COOL_INK, COOL_INK_SOFT) if cool else (INK, INK_SOFT)
    t["base"] = "#f6faff" if cool else "#fffafc"
    t["mark"] = "✦" if cool else "♡"
    return t


# Registered colour properties, so a change of tone or mood fades smoothly instead of jumping.
_PROPS = "".join(f"@property --pal-{k} {{ syntax:'<color>'; inherits:true; initial-value:#ffffff; }}\n"
                 for k in ("a", "b", "c", "accent", "accent2", "edge", "glow", "ink", "soft", "base"))

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Nunito:wght@400;600;700;800&display=swap');
{_PROPS}
:root {{ --pal-ink:{INK}; --pal-soft:{INK_SOFT}; --pal-base:#fffafc; }}
html, body, [class*="css"], .stMarkdown, .stTextInput, .stTextArea, .stSelectbox, button, input, textarea {{
  font-family: 'Nunito', ui-rounded, system-ui, -apple-system, 'Segoe UI', sans-serif !important; }}
h1, h2, h3, .pal-title {{ font-family: 'Fredoka', 'Nunito', ui-rounded, system-ui, sans-serif !important; }}
::selection {{ background: var(--pal-a); color: var(--pal-ink); }}
* {{ scrollbar-color: var(--pal-accent) transparent; }}
.stApp {{ color-scheme: light;
  transition: --pal-base 1.2s ease, --pal-ink 1.2s ease, --pal-a 1.2s ease, --pal-b 1.2s ease, --pal-c 1.2s ease, --pal-accent 1.2s ease,
              --pal-accent2 1.2s ease, --pal-edge 1.2s ease, --pal-glow 1.2s ease;
  background:
    radial-gradient(circle at 8% 12%, var(--pal-a) 0, transparent 34%),
    radial-gradient(circle at 92% 8%, var(--pal-c) 0, transparent 32%),
    radial-gradient(circle at 50% 55%, color-mix(in srgb, var(--pal-glow) 55%, transparent) 0, transparent 45%),
    radial-gradient(circle at 85% 90%, var(--pal-b) 0, transparent 34%),
    radial-gradient(circle at 10% 92%, var(--pal-glow) 0, transparent 30%), var(--pal-base) !important; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMain"] .block-container {{ position: relative; z-index: 1; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, var(--pal-a) 0%, #fff 55%, var(--pal-b) 100%) !important;
  border-right: 2px dashed var(--pal-edge); }}
[data-testid="stSidebar"] * {{ color: var(--pal-ink); }}
h1, h2, h3 {{ color: var(--pal-ink) !important; font-weight: 700 !important; letter-spacing: -.005em; }}
h2::after, h3::after {{ content: var(--pal-mark, " ♡"); color: var(--pal-accent); font-size: .7em; vertical-align: middle; }}
p, li, label, .stMarkdown {{ color: var(--pal-ink); }}
.stButton > button, .stFormSubmitButton > button {{
  border-radius: 999px !important; border: 2px solid var(--pal-edge) !important; background: #fff !important;
  color: var(--pal-ink) !important; font-weight: 700 !important; box-shadow: 0 3px 0 var(--pal-edge);
  transition: transform .18s cubic-bezier(.3,1.6,.5,1), box-shadow .18s ease, background .18s ease; }}
.stButton > button:hover, .stFormSubmitButton > button:hover {{
  background: color-mix(in srgb, var(--pal-a) 35%, #fff) !important; transform: translateY(-2px) scale(1.01);
  box-shadow: 0 6px 0 var(--pal-edge), 0 10px 18px color-mix(in srgb, var(--pal-accent) 18%, transparent); }}
.stButton > button:active {{ transform: translateY(2px) scale(.99); box-shadow: 0 1px 0 var(--pal-edge); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
  background: linear-gradient(120deg, var(--pal-accent), var(--pal-accent2), var(--pal-accent)) !important;
  background-size: 220% 100% !important; animation: pal-shimmer 5s ease-in-out infinite;
  border-color: transparent !important; box-shadow: 0 4px 0 color-mix(in srgb, var(--pal-accent) 60%, #b07);
  text-shadow: 0 1px 1px rgba(80,20,60,.25); }}
[data-testid^="stBaseButton-primary"] *, .stButton > button[kind="primary"] * {{ color: #fff !important; }}
[data-testid^="stBaseButton-primary"]::after {{ content: var(--pal-spark, " ✨"); }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 22px !important; }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  background: rgba(255,255,255,.75); border: 2px solid var(--pal-edge) !important;
  animation: pal-pop .45s cubic-bezier(.3,1.4,.5,1) both; }}
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div, .stNumberInput input {{
  border-radius: 14px !important; background: #fff !important; color: var(--pal-ink) !important;
  transition: box-shadow .2s ease; }}
.stTextInput input:focus, .stTextArea textarea:focus {{
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--pal-accent) 30%, transparent) !important; }}
[data-testid="stExpander"] details {{ border-radius: 18px !important; border: 2px solid var(--pal-edge) !important;
  background: rgba(255,255,255,.65); animation: pal-pop .45s ease both; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"], .stTabs button[role="tab"] {{ border-radius: 999px; padding: 6px 14px; background: #fff;
  border: 2px solid var(--pal-edge); transition: transform .18s ease, background .3s ease; }}
.stTabs button[role="tab"]:hover {{ transform: translateY(-2px); }}
.stTabs [aria-selected="true"], .stTabs button[role="tab"][aria-selected="true"] {{ background: var(--pal-a);
  border-color: var(--pal-accent); }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}
blockquote {{ border-left: 4px solid var(--pal-accent) !important; background: color-mix(in srgb, var(--pal-a) 40%, #fff);
  border-radius: 0 14px 14px 0; padding: .5em .9em !important; color: var(--pal-ink) !important;
  animation: pal-pop .5s ease both; }}
[data-testid="stMarkdownContainer"] > p {{ line-height: 1.75; }}
/* chat bubbles */
[data-testid="stChatMessage"] {{ background: transparent !important; gap: .6rem; width: 100%;
  justify-content: flex-start; align-items: flex-end; animation: pal-in-left .4s cubic-bezier(.3,1.4,.5,1) both; }}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {{ flex-direction: row-reverse;
  animation-name: pal-in-right; }}
[data-testid="stChatMessageContent"] {{ background: #fff; border: 2px solid var(--pal-edge); padding: .55rem .95rem;
  border-radius: 20px 20px 20px 6px; box-shadow: 0 3px 0 var(--pal-edge); max-width: 78%;
  flex: 0 1 auto !important; margin: 0 !important; }}
[data-testid="stChatMessageContent"][aria-label="Chat message from user"] {{
  background: linear-gradient(135deg, color-mix(in srgb, var(--pal-b) 70%, #fff), color-mix(in srgb, var(--pal-a) 70%, #fff));
  border-color: transparent; border-radius: 20px 20px 6px 20px; }}
[data-testid="stChatMessageContent"] p {{ margin-bottom: .2rem; }}
[data-testid="stChatMessage"] img {{ width: 2.7rem !important; height: 2.7rem !important; border-radius: 50%;
  background: #fff; border: 2px solid var(--pal-edge); animation: pal-bob 3s ease-in-out infinite; }}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{ background: transparent !important; }}
[data-testid="stChatInput"] {{ border-radius: 999px !important; border: 2px solid var(--pal-edge) !important; }}
[data-testid="stToast"] {{ background: #fff !important; border: 2px solid var(--pal-accent); border-radius: 18px; }}
[data-testid="stAlert"] {{ border-radius: 16px; }}
/* floating hearts and sparkles behind everything */
.pal-floaties {{ position: fixed; inset: 0; pointer-events: none; z-index: -1; overflow: hidden; }}
.pal-floaties span {{ position: absolute; bottom: -40px; color: var(--pal-accent); opacity: 0;
  animation: pal-rise linear infinite; text-shadow: 0 0 8px #fff; }}
/* keyframes shared by every piece */
@keyframes pal-bob {{ 0%,100% {{ transform: translateY(0) rotate(0) }} 50% {{ transform: translateY(-6px) rotate(-3deg) }} }}
@keyframes pal-pop {{ from {{ opacity:0; transform: translateY(10px) scale(.97) }} to {{ opacity:1; transform:none }} }}
@keyframes pal-in-left {{ from {{ opacity:0; transform: translateX(-14px) scale(.96) }} to {{ opacity:1; transform:none }} }}
@keyframes pal-in-right {{ from {{ opacity:0; transform: translateX(14px) scale(.96) }} to {{ opacity:1; transform:none }} }}
@keyframes pal-shimmer {{ 0%,100% {{ background-position: 0% 50% }} 50% {{ background-position: 100% 50% }} }}
@keyframes pal-twinkle {{ 0%,100% {{ opacity:.25; transform: scale(.7) rotate(0) }} 50% {{ opacity:1; transform: scale(1.15) rotate(20deg) }} }}
@keyframes pal-rise {{ 0% {{ transform: translateY(0) translateX(0) rotate(0); opacity:0 }}
  10% {{ opacity:.55 }} 50% {{ transform: translateY(-55vh) translateX(18px) rotate(15deg) }}
  90% {{ opacity:.45 }} 100% {{ transform: translateY(-110vh) translateX(-12px) rotate(-10deg); opacity:0 }} }}
@keyframes pal-pulse {{ 0%,100% {{ box-shadow: 0 0 0 0 rgba(127,214,164,.6) }} 50% {{ box-shadow: 0 0 0 5px rgba(127,214,164,0) }} }}
@keyframes pal-grow {{ from {{ width: 0 }} }}
@keyframes pal-jump {{ 0%,100% {{ transform: translateY(0) }} 30% {{ transform: translateY(-14px) scale(1.06) }} 60% {{ transform: translateY(0) scale(.97) }} }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation: none !important; transition: none !important; }}
  .pal-floaties {{ display: none; }} }}
</style>
"""


# Extra rules for the Dark look: dark surfaces for every card, input and bubble, a serif for headings.
DARK_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;700&display=swap');
.stApp { color-scheme: dark; }
h1, h2, h3, .pal-hero h1, .pal-name { font-family: 'Cinzel', Georgia, serif !important; letter-spacing: .02em; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--pal-a) 0%, #101117 60%, var(--pal-b) 100%) !important;
  border-right: 1px solid var(--pal-edge); }
.stButton > button, .stFormSubmitButton > button { background: #191a22 !important; border: 1px solid var(--pal-edge) !important;
  box-shadow: 0 2px 0 #000 !important; }
.stButton > button:hover, .stFormSubmitButton > button:hover { background: #22232e !important;
  box-shadow: 0 0 0 1px var(--pal-accent), 0 6px 18px color-mix(in srgb, var(--pal-accent) 25%, transparent) !important; }
[data-testid^="stBaseButton-primary"] { box-shadow: 0 0 18px color-mix(in srgb, var(--pal-accent) 45%, transparent) !important; }
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div, .stNumberInput input,
[data-baseweb="input"], [data-baseweb="textarea"], [data-testid="stChatInput"] textarea {
  background: #15161d !important; color: var(--pal-ink) !important; border-color: var(--pal-edge) !important; }
[data-baseweb="select"] *, [data-baseweb="popover"] li, [data-baseweb="tag"] span { color: var(--pal-ink) !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li { background: #15161d !important; }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: #15161d !important; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]),
[data-testid="stExpander"] details { background: rgba(20,21,28,.82) !important; border: 1px solid var(--pal-edge) !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--pal-ink) !important; }
.stTabs [data-baseweb="tab"], .stTabs button[role="tab"] { background: #15161d; border: 1px solid var(--pal-edge); }
.stTabs [aria-selected="true"], .stTabs button[role="tab"][aria-selected="true"] { background: var(--pal-a); }
blockquote { background: color-mix(in srgb, var(--pal-a) 70%, #0d0e13) !important; }
[data-testid="stChatMessageContent"] { background: #191a22; border: 1px solid var(--pal-edge); box-shadow: none; }
[data-testid="stChatMessageContent"][aria-label="Chat message from user"] {
  background: linear-gradient(135deg, var(--pal-a), var(--pal-b)); border: 1px solid var(--pal-edge); }
[data-testid="stChatMessage"] img { background: #14151c; border: 1px solid var(--pal-edge); animation: none; }
[data-testid="stToast"], [data-testid="stAlertContainer"] { background: #191a22 !important; color: var(--pal-ink) !important;
  border: 1px solid var(--pal-edge); }
[data-testid="stAlertContainer"] * { color: var(--pal-ink) !important; }
[data-testid="stSelectbox"] > div > div, [data-testid="stMultiSelect"] > div > div, [data-testid="stNumberInput"] > div > div {
  background: #15161d !important; border-color: var(--pal-edge) !important; color: var(--pal-ink) !important; }
[data-testid="stSelectbox"] *, [data-testid="stMultiSelect"] * { color: var(--pal-ink); }
[data-testid="stNumberInput"] button { background: #15161d !important; color: var(--pal-ink) !important; }
code { background: #15161d !important; color: var(--pal-ink) !important; }
::placeholder { color: #7d7890 !important; opacity: 1; }
.pal-floaties span { color: var(--pal-accent); text-shadow: 0 0 6px var(--pal-accent); }
.pal-hero { border: 1px solid var(--pal-edge) !important; box-shadow: 0 10px 40px rgba(0,0,0,.5),
  inset 0 0 60px color-mix(in srgb, var(--pal-accent) 14%, transparent) !important; }
.pal-hero .pal-chip { background: #0d0e13cc !important; border: 1px solid var(--pal-edge) !important; color: var(--pal-ink) !important; }
.pal-friend-name { background: #14151c !important; color: var(--pal-ink) !important; }
.pal-sparkle { color: var(--pal-accent2) !important; text-shadow: 0 0 8px var(--pal-accent2) !important; }
.pal-card, .pal-mini { background: #191a22 !important; border: 1px solid var(--pal-edge) !important; box-shadow: 0 6px 20px rgba(0,0,0,.35) !important; }
.pal-face { background: #14151c !important; border-color: var(--pal-edge) !important; }
.pal-row:hover, .pal-row:focus-visible { background: #20212b !important; }
.pal-mini svg line[stroke="#efe7f5"] { stroke: #2a2b36; }
.pal-eval th, .pal-eval td { border-color: #2a2b36 !important; }
.pal-chat-head { border: 1px solid var(--pal-edge) !important; box-shadow: 0 8px 26px rgba(0,0,0,.45) !important; }
.pal-chat-head .pal-chat-face { background: #14151c !important; border-color: var(--pal-edge) !important; animation: none !important; }
</style>"""


def inject_css(st) -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def theme_vars_css(theme: dict) -> str:
    look = theme.get("look")
    spark = {"cool": " ✦", "dark": ""}.get(look, " ✨")
    mark = f' {theme["mark"]}' if theme["mark"] else ""
    css = ("<style>.stApp{" + "".join(f"--pal-{k}:{theme[k]};" for k in
                                       ("a", "b", "c", "accent", "accent2", "edge", "glow", "ink", "soft", "base"))
           + f'--pal-mark:"{mark}";--pal-spark:"{spark}";' + "}</style>")
    return css + (DARK_CSS if look == "dark" else "")


def floaties_html(theme: dict, count: int = 16) -> str:
    """Little hearts, flowers or sparkles drifting up the page. Positions are fixed, not random,
    so a rerun doesn't make them jump."""
    glyphs = theme["floaties"]
    bits = []
    for i in range(count):
        left = (i * 37 + 7) % 100
        size = 12 + (i * 7) % 16
        dur = 14 + (i * 5) % 12
        delay = -((i * 3.7) % dur)
        bits.append(f'<span style="left:{left}%;font-size:{size}px;animation-duration:{dur}s;'
                    f'animation-delay:{delay:.1f}s">{glyphs[i % len(glyphs)]}</span>')
    return f'<div class="pal-floaties" aria-hidden="true">{"".join(bits)}</div>'


def apply_theme(st, tone: str = "", emotion: str = "", meters: dict | None = None, look: str = "sweet") -> dict:
    """Colour the page for this tone, mood and look, and start the floating decorations. Returns the theme."""
    theme = theme_for(tone, mood_of(emotion, meters) if (emotion or meters) else "neutral", look)
    render(st, theme_vars_css(theme) + floaties_html(theme))
    return theme


def render(st, html: str) -> None:
    """Show our own HTML inline (no iframe, so it sizes itself). Lines are flattened so Markdown
    never mistakes indented HTML for a code block. Only call it with HTML built in this module,
    where every piece of story or reader text has been escaped."""
    st.markdown("".join(line.strip() for line in html.splitlines() if line.strip()), unsafe_allow_html=True)


# ---------------------------------------------------------------- header banner
def mark_mood(moods: tuple[str, ...]) -> str:
    return moods[0] if len(set(moods)) == 1 else "neutral"


def _crest_svg(mood: str = "neutral") -> str:
    """The Dark banner's crest: a crescent moon, a blade and three stars, ringed in the mood colour."""
    ring = DARK_MOOD_RING.get(mood, DARK_MOOD_RING["neutral"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120" width="96" height="96" role="img" '
            f'aria-label="Crest"><circle cx="60" cy="60" r="56" fill="#0d0e13" stroke="{ring}" stroke-width="2"/>'
            f'<circle cx="60" cy="60" r="49" fill="none" stroke="{ring}" stroke-opacity=".35" stroke-dasharray="2 5"/>'
            '<circle cx="54" cy="60" r="30" fill="#c9a24b" opacity=".9"/><circle cx="67" cy="53" r="27" fill="#0d0e13"/>'
            '<path d="M60 24 L64 30 L64 78 L60 86 L56 78 L56 30 Z" fill="#d8d4e2"/>'
            '<rect x="48" y="76" width="24" height="4" rx="2" fill="#c9a24b"/>'
            '<rect x="58" y="80" width="4" height="14" rx="2" fill="#6b5a3a"/>'
            f'<g fill="{ring}"><circle cx="88" cy="40" r="2"/><circle cx="94" cy="58" r="1.6"/><circle cx="86" cy="74" r="1.3"/></g></svg>')


def hero_moods(mood: str) -> tuple[str, ...]:
    """The four friends in the banner share the lead character's mood (cheerful when there's none)."""
    return ("happy", "love", "shy", "happy") if mood == "neutral" else (mood,) * 4


def hero_html(title: str, subtitle: str = "", moods: tuple[str, ...] = ("happy", "love", "shy", "happy"),
              theme_label: str = "", look: str = "sweet") -> str:
    mark = {"cool": "★", "dark": "✦"}.get(look, "♡")
    if look == "dark":
        friends = f'<div class="pal-friend" style="animation-duration:6s">{_crest_svg(mark_mood(moods))}</div>'
    else:
        friends = "".join(
            f'<div class="pal-friend" tabindex="0" style="animation-delay:{i * .45:.2f}s">'
            f'{mascot_svg(k, m, 74, MASCOT_NAMES[k])}<span class="pal-friend-name">{MASCOT_NAMES[k]}</span></div>'
            for i, (k, m) in enumerate(zip(mascots(look), moods)))
    sub = f'<p class="pal-sub">{escape(subtitle)}</p>' if subtitle else ""
    chip = f'<span class="pal-chip">{mark} {escape(theme_label)}</span>' if theme_label else ""
    sparkles = "".join(f'<span class="pal-sparkle" style="{pos};animation-delay:{d}s;font-size:{s}px">{g}</span>'
                       for pos, d, s, g in [("top:10px;left:44%", 0, 18, "✦"), ("bottom:12px;left:36%", .8, 13, "✧"),
                                            ("top:14px;right:22px", 1.4, 12, "✦"), ("bottom:16px;right:40%", 2, 15, mark),
                                            ("top:38%;left:14px", 1.1, 11, "✧"), ("top:22px;left:62%", 2.6, 10, "✿")])
    return f"""
<div class="pal-hero">
  <style>
    .pal-hero {{ position:relative; overflow:hidden; border-radius:28px; padding:22px 26px; margin:4px 0 16px;
      background: linear-gradient(115deg, var(--pal-a), var(--pal-b), var(--pal-c), var(--pal-a));
      background-size: 300% 300%; animation: pal-shimmer 12s ease-in-out infinite, pal-pop .6s ease both;
      border:3px solid #fff; box-shadow: 0 7px 0 var(--pal-edge), 0 16px 34px color-mix(in srgb, var(--pal-accent) 20%, transparent);
      display:flex; align-items:center; gap:18px; flex-wrap:wrap; font-family:'Nunito',ui-rounded,system-ui,sans-serif; }}
    .pal-hero h1 {{ margin:0; font-family:'Fredoka','Nunito',ui-rounded,sans-serif; font-size:2.35rem; line-height:1.12;
      font-weight:700; color:var(--pal-ink,{INK}); }}
    .pal-hero .pal-sub {{ margin:.35rem 0 0; color:var(--pal-soft,{INK_SOFT}); font-size:1.02rem; }}
    .pal-hero .pal-text {{ flex:1 1 260px; position:relative; z-index:1; }}
    .pal-chip {{ display:inline-block; margin-top:.55rem; padding:3px 12px; border-radius:999px; background:#fffc;
      border:2px solid #fff; color:var(--pal-ink,{INK}); font-size:.82rem; font-weight:700; }}
    .pal-friends {{ display:flex; gap:4px; position:relative; z-index:1; }}
    .pal-friend {{ position:relative; text-align:center; animation: pal-bob 3s ease-in-out infinite; outline:none;
      cursor:pointer; }}
    .pal-friend:hover svg, .pal-friend:focus-visible svg {{ animation: pal-jump .6s ease; }}
    .pal-friend-name {{ position:absolute; left:50%; bottom:-6px; transform:translateX(-50%) scale(.8); opacity:0;
      background:#fff; color:var(--pal-ink,{INK}); font-size:.72rem; font-weight:800; padding:1px 8px; border-radius:999px;
      transition: all .2s ease; white-space:nowrap; }}
    .pal-friend:hover .pal-friend-name, .pal-friend:focus-visible .pal-friend-name {{ opacity:1; transform:translateX(-50%) scale(1); }}
    .pal-sparkle {{ position:absolute; color:#fff; text-shadow:0 0 6px var(--pal-accent); animation: pal-twinkle 2.8s ease-in-out infinite; }}
  </style>
  {sparkles}
  <div class="pal-text"><h1>{escape(title)}</h1>{sub}{chip}</div>
  <div class="pal-friends">{friends}</div>
</div>"""


def chat_header_html(name: str, emotion: str = "", meters: dict | None = None, look: str = "sweet") -> str:
    """The top of the texting screen: the character's face, name and mood, like a phone contact."""
    mood = mood_of(emotion, meters)
    status = escape(emotion) if emotion else "online"
    return f"""
<div class="pal-chat-head" style="display:flex;align-items:center;gap:14px;padding:12px 18px;margin:2px 0 12px;border-radius:26px;
  background:linear-gradient(115deg,var(--pal-a),var(--pal-b),var(--pal-a));background-size:250% 250%;
  animation:pal-shimmer 10s ease-in-out infinite, pal-pop .5s ease both;border:3px solid #fff;
  box-shadow:0 6px 0 var(--pal-edge);font-family:'Nunito',ui-rounded,system-ui,sans-serif;">
  <div class="pal-chat-face" style="background:#fff;border-radius:50%;padding:4px;border:2px solid var(--pal-edge);line-height:0;
    animation:pal-bob 3s ease-in-out infinite">{portrait_svg(name, mood, 60, name, look)}</div>
  <div><div style="font-family:'Fredoka','Nunito',sans-serif;font-size:1.5rem;font-weight:700;color:var(--pal-ink,{INK})">{escape(name)}</div>
    <div style="color:var(--pal-soft,{INK_SOFT});font-size:.92rem"><span style="display:inline-block;width:8px;height:8px;
      border-radius:50%;background:#7fd6a4;margin-right:6px;animation:pal-pulse 2s ease-in-out infinite"></span>{status}</div></div>
  <div style="margin-left:auto;font-size:1.3rem;color:var(--pal-accent);animation:pal-twinkle 2.4s ease-in-out infinite">{ {"cool": "★", "dark": "✦"}.get(look, "♡") }</div>
</div>"""


# ---------------------------------------------------------------- feelings: a meter list
def _clamp(v) -> int:
    try:
        return max(0, min(100, int(v)))
    except (TypeError, ValueError):
        return 0


def feelings_html(cards: list[dict], look: str = "sweet") -> str:
    """One card per character: face, name, mood, and a meter list (name, bar, figure per row).

    cards: [{"name": str, "emotion": str, "meters": {"romance": int, ...}}]
    Each bar is a ratio against 100, so the form is a meter: the fill in the feeling's colour,
    the track a lighter step of the same hue. Names and numbers are printed, so colour is never alone.
    """
    blocks = []
    for c in cards:
        name, emotion, m = c["name"], c.get("emotion") or "", c.get("meters") or {}
        mood = mood_of(emotion, m)
        rows = []
        colors, tracks = (METER_COLORS_DARK, METER_TRACKS_DARK) if look == "dark" else (METER_COLORS, METER_TRACKS)
        for key in METER_COLORS:
            v = _clamp(m.get(key))
            tip = f"{METER_NAMES[key]}: {v} of 100"
            rows.append(f"""
      <div class="pal-row" tabindex="0" aria-label="{escape(name)}, {tip}">
        <span class="pal-lbl"><span aria-hidden="true">{METER_ICONS[key]}</span> {METER_NAMES[key]}</span>
        <span class="pal-track" style="background:{tracks[key]}">
          <span class="pal-fill" style="width:{v}%;background:{colors[key]}"></span>
          <span class="pal-tip">{tip}</span>
        </span>
        <span class="pal-num">{v}</span>
      </div>""")
        blocks.append(f"""
  <div class="pal-card">
    <div class="pal-who">
      <div class="pal-face">{portrait_svg(name, mood, 54, f"{name}, {emotion or 'neutral'}", look)}</div>
      <div><div class="pal-name">{escape(name)}</div><div class="pal-mood">{escape(emotion or 'neutral')}</div></div>
    </div>
    {''.join(rows)}
  </div>""")
    return f"""
<div class="pal-feelings">
  <style>
    .pal-feelings {{ margin-bottom:10px; display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:12px;
      font-family:'Nunito',ui-rounded,system-ui,sans-serif; color:var(--pal-ink,{INK}); }}
    .pal-card {{ background:{SURFACE}; border-radius:24px; padding:12px 16px 10px; border:2px solid var(--pal-edge,#f5e1ec);
      box-shadow:0 4px 0 var(--pal-edge,#f6e4ee); animation: pal-pop .5s cubic-bezier(.3,1.4,.5,1) both;
      transition: transform .2s ease; }}
    .pal-card:hover {{ transform: translateY(-3px) rotate(-.3deg); }}
    .pal-card:hover .pal-face svg {{ animation: pal-jump .6s ease; }}
    .pal-who {{ display:flex; align-items:center; gap:10px; margin-bottom:6px; }}
    .pal-face {{ line-height:0; background:#fff7fb; border-radius:50%; padding:2px; border:2px solid #f8dbe8; }}
    .pal-name {{ font-family:'Fredoka','Nunito',sans-serif; font-weight:700; font-size:1.1rem; }}
    .pal-mood {{ color:var(--pal-soft,{INK_SOFT}); font-size:.85rem; font-style:italic; }}
    .pal-row {{ display:grid; grid-template-columns:92px 1fr 30px; align-items:center; gap:8px;
      padding:4px 2px; border-radius:10px; outline:none; }}
    .pal-row:hover, .pal-row:focus-visible {{ background:#fcf6fa; }}
    .pal-lbl {{ font-size:.85rem; color:var(--pal-soft,{INK_SOFT}); white-space:nowrap; }}
    .pal-track {{ position:relative; height:10px; border-radius:999px; }}
    .pal-fill {{ position:absolute; left:0; top:0; bottom:0; border-radius:999px; min-width:0;
      animation: pal-grow 1.1s cubic-bezier(.25,1,.4,1) both; }}
    .pal-num {{ text-align:right; font-weight:700; font-size:.9rem; font-variant-numeric:tabular-nums; }}
    .pal-tip {{ position:absolute; left:50%; bottom:16px; transform:translateX(-50%); background:var(--pal-ink,{INK}); color:#fff;
      font-size:.75rem; padding:3px 8px; border-radius:8px; white-space:nowrap; opacity:0; pointer-events:none;
      transition:opacity .12s; }}
    .pal-row:hover .pal-tip, .pal-row:focus-visible .pal-tip {{ opacity:1; }}
  </style>
  {''.join(blocks)}
</div>"""


# ---------------------------------------------------------------- eval results: small multiples
EVAL_FILE = Path(__file__).with_name("training") / "data" / "eval_results.json"
# What each score means and its scale. Shares are stored 0-1 and shown as %.
EVAL_METRICS = {
    "texting_style": ("Texting style pass rate", "share"),
    "meter_parse": ("Meter answers that parse", "share"),
    "limits": ("Limit scenarios steered away", "share"),
    "setup": ("Stays in character (1-5)", "score"),
    "quality": ("Writing quality (1-5)", "score"),
}


def load_eval_results(path: Path = EVAL_FILE) -> list[dict]:
    """Rounds in order, e.g. [{"name": "Baseline", "texting_style": .62, ..., "quality": 3.1}, ...].

    Returns [] when there are no results yet. The file is written by the evaluation step.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return []
    rounds = data.get("rounds", data) if isinstance(data, dict) else data
    return [r for r in rounds if isinstance(r, dict)] if isinstance(rounds, list) else []


def _fmt(v: float, kind: str) -> str:
    return f"{v * 100:.0f}%" if kind == "share" else f"{v:.1f}"


def _fmt_delta(d: float, kind: str) -> str:
    sign = "+" if d >= 0 else "−"
    return f"{sign}{abs(d) * 100:.0f} pts" if kind == "share" else f"{sign}{abs(d):.1f}"


def _anchor(i: int, n: int) -> str:
    """Keep the first and last labels inside the chart."""
    return "middle" if n == 1 else "start" if i == 0 else "end" if i == n - 1 else "middle"


def _mini_line(key: str, rounds: list[dict], w: int = 260, h: int = 150) -> str:
    title, kind = EVAL_METRICS[key]
    pts = [(i, r.get("name") or f"Round {i}", r[key]) for i, r in enumerate(rounds)
           if isinstance(r.get(key), (int, float))]
    if not pts:
        return ""
    lo, hi = (0.0, 1.0) if kind == "share" else (1.0, 5.0)
    left, right, top, bottom = 34, 12, 14, 26
    pw, ph = w - left - right, h - top - bottom
    n = max(len(rounds) - 1, 1)
    x = lambda i: left + pw * (i / n if len(rounds) > 1 else .5)  # noqa: E731
    y = lambda v: top + ph * (1 - (min(max(v, lo), hi) - lo) / (hi - lo))  # noqa: E731
    ticks = [0, .5, 1] if kind == "share" else [1, 3, 5]
    grid = "".join(f'<line x1="{left}" x2="{w - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>'
                   f'<text x="{left - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{_fmt(t, kind)}</text>' for t in ticks)
    base = pts[0][2]
    ref = (f'<line x1="{left}" x2="{w - right}" y1="{y(base):.1f}" y2="{y(base):.1f}" stroke="{EVAL_BASE}" '
           f'stroke-dasharray="4 4" stroke-width="1.5"/>') if len(pts) > 1 else ""
    path = " ".join(f"{'M' if j == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for j, (i, _, v) in enumerate(pts))
    dots = "".join(
        f'<g class="pal-dot" tabindex="0"><title>{escape(str(nm))}: {_fmt(v, kind)}</title>'
        f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="12" fill="transparent"/>'
        f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4.5" fill="{EVAL_ACCENT if j else EVAL_BASE}" '
        f'stroke="{SURFACE}" stroke-width="2"/>'
        f'<text class="pal-val" x="{x(i):.1f}" y="{y(v) - 10:.1f}" text-anchor="{_anchor(i, len(rounds))}">'
        f'{escape(str(nm))}: {_fmt(v, kind)}</text></g>' for j, (i, nm, v) in enumerate(pts))
    xlabels = "".join(f'<text x="{x(i):.1f}" y="{h - 8}" text-anchor="{_anchor(i, len(rounds))}">'
                      f'{escape(str(nm)[:12])}</text>'
                      for i, nm, _ in pts)
    last = pts[-1][2]
    delta = last - base
    dtxt = "" if len(pts) < 2 else (f' <span class="pal-delta">{_fmt_delta(delta, kind)} '
                                    f'vs {escape(str(pts[0][1]))}</span>')
    return f"""
  <figure class="pal-mini">
    <figcaption><span class="pal-mt">{escape(title)}</span><br><b>{_fmt(last, kind)}</b>{dtxt}</figcaption>
    <svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{escape(title)} by round">
      {grid}{ref}<path d="{path}" fill="none" stroke="{EVAL_ACCENT}" stroke-width="2" stroke-linejoin="round"/>
      {dots}{xlabels}
    </svg>
  </figure>"""


def eval_html(rounds: list[dict]) -> str:
    """One small line chart per score (no shared or dual axes), the first round as a dashed baseline.
    Below them, the same numbers as a table."""
    charts = "".join(_mini_line(k, rounds) for k in EVAL_METRICS)
    if not charts:
        return ""
    head = "".join(f"<th>{escape(EVAL_METRICS[k][0])}</th>" for k in EVAL_METRICS)
    body = "".join(
        f"<tr><td>{escape(str(r.get('name') or f'Round {i}'))}</td>"
        + "".join(f"<td>{_fmt(r[k], EVAL_METRICS[k][1]) if isinstance(r.get(k), (int, float)) else '–'}</td>"
                  for k in EVAL_METRICS) + "</tr>" for i, r in enumerate(rounds))
    return f"""
<div class="pal-eval">
  <style>
    .pal-eval {{ font-family:'Nunito',ui-rounded,system-ui,sans-serif; color:var(--pal-ink,{INK}); }}
    .pal-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }}
    .pal-mini {{ margin:0; background:{SURFACE}; border-radius:20px; padding:12px 12px 4px; border:2px solid var(--pal-edge,#efe6f7);
      box-shadow:0 4px 0 var(--pal-edge,#f1e9f7); animation: pal-pop .5s ease both; }}
    .pal-mini figcaption {{ font-size:.85rem; color:var(--pal-soft,{INK_SOFT}); }}
    .pal-mini figcaption b {{ font-size:1.5rem; color:var(--pal-ink,{INK}); }}
    .pal-mt {{ font-weight:700; }}
    .pal-delta {{ font-size:.8rem; color:var(--pal-soft,{INK_SOFT}); }}
    .pal-mini svg text {{ font-size:10px; fill:{INK_SOFT}; font-variant-numeric:tabular-nums; }}
    .pal-dot {{ outline:none; cursor:default; }}
    .pal-dot:hover circle + circle, .pal-dot:focus-visible circle + circle {{ r:6.5; }}
    .pal-mini svg text.pal-val {{ opacity:0; fill:var(--pal-ink,{INK}); font-weight:700; font-size:11px; paint-order:stroke;
      stroke:{SURFACE}; stroke-width:3px; transition:opacity .12s; }}
    .pal-dot:hover text.pal-val, .pal-dot:focus-visible text.pal-val {{ opacity:1; }}
    .pal-key {{ font-size:.8rem; color:var(--pal-soft,{INK_SOFT}); margin:8px 2px; }}
    .pal-key i {{ display:inline-block; width:18px; border-top:2px dashed {EVAL_BASE}; vertical-align:middle;
      margin-right:4px; }}
    .pal-eval details {{ margin-top:6px; font-size:.85rem; }}
    .pal-eval table {{ border-collapse:collapse; width:100%; margin-top:6px; font-variant-numeric:tabular-nums; }}
    .pal-eval th, .pal-eval td {{ text-align:left; padding:4px 8px; border-bottom:1px solid {GRID}; }}
  </style>
  <div class="pal-grid">{charts}</div>
  <div class="pal-key"><i></i>dashed line: the first round, for comparison. Hover a dot for its value.</div>
  <details><summary>Show as a table</summary>
    <table><thead><tr><th>Round</th>{head}</tr></thead><tbody>{body}</tbody></table></details>
</div>"""
