"""Text heuristics: script detection, "is this English?", speaker split, normalisation."""

from __future__ import annotations

import re
import unicodedata
from enum import Enum

# Common English words plus game-chat slang. Used only to *skip* lines; anything
# uncertain is still sent to the translator, which reports the detected language.
_ENGLISH_WORDS = set(
    """
    a about after again all also am an and any are as at back be because been before
    being but by can come could did do does doing don't done down for from get go going
    good got had has have he her here him his how i i'm if in into is it it's its just
    know let like me more my need no not now of off ok okay on one only or our out over
    please push right see she so some still take than thanks thank that that's the their
    them then there they this time to too try up us very wait want was we well were what
    when where which who why will with would yes you your you're yeah yep nope sorry sure
    help team enemy here there left right mid top bot base go now come follow attack
    defend heal tank dps healer support need more ready rdy where's lets let's play
    gg wp glhf gl hf lol lmao rofl omg wtf brb afk np ty thx pls plz idk imo btw ez noob
    nice gj kk k ok hi hey hello bye cya yo sup what's go go! anyone someone everyone
    guys guy man bro dude mate kill killed dead die died revive rez res push pull ult
    rush eco awp clutch lurk flank rotate bomb plant planted defuse smoke flash molly nade peek
    baited bait noob nub bot bots tilt tilted carry throw throwing troll report kick vote site
    long short ct round rounds save buy force half pistol rifle sniper ammo armor kit drop
    kekw sadge copium pog poggers lul lulw monkas pepega rekt cringe based ratio sus gz grats
    u hits hit given taken damage dmg hp kills deaths assists headshot hs specialist killed
    flashbang flashbangs flashbanged flashed nades molotov molotovs incendiary inc decoy grenade
    grenades smokes smoked util utility retake retaking rotating rotate lurking anyway damn bruh
    banana catwalk underpass connector ramp ladder halls tunnels insane unlucky
    """.split()
)


def is_english_word(word: str) -> bool:
    """True for common English words and gaming slang (lower-case input)."""
    return word in _ENGLISH_WORDS

# Letters that almost never appear in English text but are common in other Latin-script languages.
_NON_ENGLISH_LATIN = set("áàâäãåąćčçďéèêëěęğíìîïıłľĺńňñóòôöõőøœřśšşßťúùûüůűýÿźžżæþð¿¡")

# Cyrillic and Greek letters that look like Latin ones. OCR's per-script readers sometimes
# return them inside English text ("Е5" with a Cyrillic Е), which then looks Russian/Bulgarian.
_HOMOGLYPHS = str.maketrans(
    "АВЕКМНОРСТХаеорсухіјѕІЈЅ" "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧοικνυ",
    "ABEKMHOPCTXaeopcyxijsIJS" "ABEZHIKMNOPTYXoikvu",
)
_HOMOGLYPH_SOURCES = set("АВЕКМНОРСТХаеорсухіјѕІЈЅΑΒΕΖΗΙΚΜΝΟΡΤΥΧοικνυ")


def fold_homoglyphs(text: str) -> str:
    """Turn Cyrillic/Greek look-alikes into Latin letters when the line has no other
    Cyrillic or Greek letters: "Е3.69 - Е5." → "E3.69 - E5.". Real Russian or Greek
    text always contains letters without a Latin twin, so it is left alone."""
    lookalikes = False
    for ch in text:
        if char_script(ch) in (Script.CYRILLIC, Script.GREEK):
            if ch not in _HOMOGLYPH_SOURCES:
                return text
            lookalikes = True
    return text.translate(_HOMOGLYPHS) if lookalikes else text


_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)


class Script(str, Enum):
    LATIN = "latin"
    CYRILLIC = "cyrillic"
    CJK = "cjk"  # Han + kana
    HANGUL = "hangul"
    ARABIC = "arabic"
    GREEK = "greek"
    THAI = "thai"
    DEVANAGARI = "devanagari"
    OTHER = "other"


def char_script(ch: str) -> Script | None:
    """Script of one letter, or None for non-letters."""
    if not ch.isalpha():
        return None
    cp = ord(ch)
    if cp < 0x250 or 0x1E00 <= cp <= 0x1EFF:
        return Script.LATIN
    if 0x370 <= cp <= 0x3FF or 0x1F00 <= cp <= 0x1FFF:
        return Script.GREEK
    if 0x400 <= cp <= 0x52F or 0x1C80 <= cp <= 0x1C8F or 0x2DE0 <= cp <= 0x2DFF or 0xA640 <= cp <= 0xA69F:
        return Script.CYRILLIC
    if 0x600 <= cp <= 0x6FF or 0x750 <= cp <= 0x77F or 0xFB50 <= cp <= 0xFEFF:
        return Script.ARABIC
    if 0x900 <= cp <= 0x97F:
        return Script.DEVANAGARI
    if 0xE00 <= cp <= 0xE7F:
        return Script.THAI
    if 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F or 0xAC00 <= cp <= 0xD7AF:
        return Script.HANGUL
    if (
        0x3040 <= cp <= 0x30FF  # kana
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2FA1F
        or 0xFF66 <= cp <= 0xFF9F  # half-width katakana
    ):
        return Script.CJK
    return Script.OTHER


def script_counts(text: str) -> dict[Script, int]:
    counts: dict[Script, int] = {}
    for ch in text:
        s = char_script(ch)
        if s is not None:
            counts[s] = counts.get(s, 0) + 1
    return counts


def letter_count(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


class Verdict(str, Enum):
    ENGLISH = "english"  # skip
    FOREIGN = "foreign"  # translate
    UNSURE = "unsure"  # translate, discard if the service says it was English


def classify(text: str) -> Verdict:
    counts = script_counts(text)
    letters = sum(counts.values())
    if letters == 0:
        return Verdict.ENGLISH  # numbers / punctuation only: nothing to translate
    non_latin = letters - counts.get(Script.LATIN, 0)
    if non_latin >= 2 and non_latin / letters >= 0.2:
        return Verdict.FOREIGN
    lowered = text.lower()
    if any(ch in _NON_ENGLISH_LATIN for ch in lowered):
        return Verdict.FOREIGN
    words = _WORD_RE.findall(lowered)
    if not words:
        return Verdict.ENGLISH
    known = sum(1 for w in words if w in _ENGLISH_WORDS)
    if known / len(words) >= 0.5:
        return Verdict.ENGLISH
    if len(words) <= 2 and all(len(w) <= 3 for w in words):
        return Verdict.ENGLISH  # tiny fragments like "xd", "o7", "kek": not worth a request
    return Verdict.UNSURE


# "[Team] [Guild] Name: message", "Name：message", "<Name> message"
_SPEAKER_RE = re.compile(
    r"""^(?P<prefix>
        \s*(?:[\[(【「<][^\]\)】」>]{1,24}[\])】」>]\s*)*   # [Team] (Party) 【世界】 tags
        (?:[^\s:：][^:：]{0,31}?\s*[:：]                    # Name:
          |<[^>]{1,32}>)                                    # or <Name>
    )\s*(?P<msg>.+)$""",
    re.VERBOSE,
)
_URLISH = re.compile(r"^\s*\w+://")


def split_speaker(line: str) -> tuple[str, str]:
    """Return (prefix, message). Prefix is '' when no speaker can be found."""
    if _URLISH.match(line):
        return "", line
    m = _SPEAKER_RE.match(line)
    if not m:
        return "", line.strip()
    prefix, msg = m.group("prefix").strip(), m.group("msg").strip()
    if not msg or letter_count(msg) == 0 and letter_count(prefix) == 0:
        return "", line.strip()
    return prefix, msg


def normalize(text: str) -> str:
    """Key used for dedupe: case-folded, whitespace and punctuation removed, NFKC."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())
