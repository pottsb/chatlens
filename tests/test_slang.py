"""Slang glossary and common-word language hints (game chat that detectors can't handle)."""

import numpy as np
import pytest

from chatlens.slang import common_word_language, fold, gloss
from chatlens.textutil import Verdict, classify

MENU_AND_UI = ["Applications", "Documents", "Dolphin", "Firefox Web Browser", "Places", "Konsole", "Terminal",
               "Calculator", "Music", "Videos", "Trash", "Restart", "Settings",
               "[Refrag-gg] Specialist  Taken: TTT in I hits  Given: U in U", "Taken 110 in 1 hits"]
ENGLISH_CHAT = ["rekt", "noob team", "what a clutch", "eco round", "rush b", "lurk", "flank", "kekw", "sadge",
                "copium", "bomb b", "cheater", "gg ez", "you suck", "ok np", "gg wp"]


@pytest.mark.parametrize("text,lang,meaning", [
    ("suka", "ru", "bitch"),
    ("BLYAT", "ru", "fuck"),
    ("BLYAAAAT", "ru", "fuck"),
    ("cyka blyat noob team", "ru", "fucking hell noob team"),
    ("idi nahui", "ru", "go fuck yourself"),
    ("kurwa mac", "pl", "fucking hell"),
    ("caralho", "pt", "fuck"),
    ("kkkkkk", "pt", "hahaha"),
    ("jajajaja", "es", "hahaha"),
    ("ㅋㅋㅋㅋ", "ko", "lol"),
    ("ㅠㅠ", "ko", "(crying)"),
    ("tu madre", "es", "your mother (insult)"),
])
def test_gloss(text, lang, meaning):
    g = gloss(text)
    assert g is not None and (g.lang, g.text) == (lang, meaning)


@pytest.mark.parametrize("text", ["el habla espanol", "ok np", "gg wp", "hello there", "Applications", "",
                                  "suka this is a whole sentence with unknown words like xyzzy"])
def test_gloss_leaves_other_text_alone(text):
    assert gloss(text) is None


def test_fold():
    assert fold("ESPAÑOL!!") == "espanol"
    assert fold("ㅋㅋㅋ") == "ㅋㅋㅋ"  # compatibility jamo must survive accent folding
    assert fold("Grüße, 123") == "grusse"  # casefold: ß -> ss


@pytest.mark.parametrize("text,lang", [
    ("el habla espanol", "es"), ("hola amigos", "es"), ("no hablo ingles", "es"), ("que haces", "es"),
    ("dobra robota", "pl"), ("merci", "fr"), ("ciao", "it"),
])
def test_common_word_language(text, lang):
    assert common_word_language(text)[0] == lang


@pytest.mark.parametrize("text", MENU_AND_UI + ENGLISH_CHAT)
def test_common_words_never_claim_english_or_menus(text):
    assert common_word_language(text) is None
    assert gloss(text) is None


# ---- detector integration (real Lingua, no models needed) --------------------------------

@pytest.fixture(scope="module")
def detector():
    from tests.test_local_translate import _FakeStoreAllLangs

    from chatlens.local_translate import LocalTranslator

    return LocalTranslator(_FakeStoreAllLangs()).detector()


@pytest.mark.parametrize("text,lang", [
    ("el habla espanol", "es"), ("que haces", "es"), ("hola amigos", "es"), ("no hablo ingles", "es"),
    ("eres malo", "es"), ("bom jogo", "pt"), ("merci", "fr"), ("allez", "fr"), ("ciao", "it"),
    ("va bene", "it"), ("dobra robota", "pl"), ("goed gedaan", "nl"),
])
def test_detector_handles_short_foreign_chat(detector, text, lang):
    assert detector.detect(text, "en") == lang


@pytest.mark.parametrize("text", MENU_AND_UI + ENGLISH_CHAT)
def test_detector_still_ignores_menus_and_english(detector, text):
    if classify(text) is Verdict.ENGLISH:
        return  # never reaches the detector
    assert detector.detect(text, "en") in (None, "en")


# ---- pipeline: the reported CS2 chat (lines exactly as OCR read the screenshot) ----------

def test_reported_cs2_chat_is_translated(qapp):
    from tests.test_pipeline import make_processor

    from chatlens.translate import Translation

    lines = [
        "[Refrag-gg] Speclalist  Taken: TTT in I hits  Given: U in U",
        "[ALL]_bjorn: suka",
        "[ALL] Snow.Monarch [DEAD]: el habla espanol",
        "[ALL]Froste: BLYAT",
        "[Refran aal Snecialist L Taken: 11n in 1 hits L Given: O in n",
    ]
    table = {"el habla espanol": Translation("He speaks Spanish", "es")}
    p, tr, _, got, errors = make_processor(lines, table)
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert [(e.prefix, e.translated, e.source_lang) for e in got] == [
        ("[ALL]_bjorn:", "bitch", "ru"),
        ("[ALL] Snow.Monarch [DEAD]:", "He speaks Spanish", "es"),
        ("[ALL]Froste:", "fuck", "ru"),
    ]
    assert tr.calls == ["el habla espanol"]  # glossary lines never hit the translator; damage reports skipped
    assert not errors
    p.shutdown()


def test_glossary_only_applies_to_english_target(qapp):
    from tests.test_pipeline import make_processor

    from chatlens.translate import Translation

    p, tr, _, got, _ = make_processor(["Froste: BLYAT"], {"BLYAT": Translation("BLYAT", "")}, target_lang="de")
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert tr.calls == ["BLYAT"] and got == []  # handed to the translator, which can't tell
    p.shutdown()


@pytest.mark.parametrize("text,lang,expected", [
    ("el habla espanol", "es", "él habla español"),
    ("El Habla Espanol", "es", "Él Habla Español"),
    ("que haces", "es", "qué haces"),
    ("donde estas", "es", "dónde estás"),
    ("no hablo ingles", "es", "no hablo inglés"),
    ("el equipo es malo", "es", "el equipo es malo"),  # "el" + noun stays an article
    ("voce nao sabe jogar", "pt", "você não sabe jogar"),
    ("hello there", "en", "hello there"),
])
def test_restore_accents(text, lang, expected):
    from chatlens.slang import restore_accents

    assert restore_accents(text, lang) == expected


def test_local_translator_restores_accents_before_the_model(tmp_path):
    from tests.test_local_translate import _FakeDetector, _FakeModel

    from chatlens.local_translate import LocalTranslator

    seen = []

    class Store:
        def __init__(self):
            from tests.test_local_translate import make_index

            self.index, _ = make_index(tmp_path, [{"from_code": "es", "to_code": "en", "from_name": "Spanish",
                                                   "to_name": "English", "package_version": "1",
                                                   "links": ["https://example.invalid/es.argosmodel"]}])

        def model(self, pkg, status=None, cancelled=None):
            return _FakeModel(lambda t: seen.append(t) or "He speaks Spanish.")

    tr = LocalTranslator(Store())
    tr._detector = _FakeDetector("es")
    assert tr.translate("el habla espanol", "en").text == "He speaks Spanish."
    assert seen == ["él habla español"]


# ---- English game words Lingua mistakes for Tagalog (reported: "Flashbang!" → Tagalog) ------

@pytest.mark.parametrize("text", ["Flashbang!", "Banana", "Hookah", "Anyway", "Flashbang! Flashbang!"])
def test_detector_does_not_call_english_words_tagalog(detector, text):
    assert detector.detect(text, "en") in (None, "en")


@pytest.mark.parametrize("text,lang", [
    ("salamat po sa inyo", "tl"), ("hindi ako marunong mag english", "tl"),
    ("Schnell", "de"), ("Szybko", "pl"), ("Tamam", "tr"),
])
def test_detector_still_finds_real_single_words_and_tagalog(detector, text, lang):
    assert detector.detect(text, "en") == lang
