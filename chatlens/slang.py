"""Gaming-chat slang and short-phrase language hints.

Two problems with real game chat that no statistical detector or translation model handles:

* Transliterated swears and shorthand ("cyka blyat", "kurwa", "kkkk", "ㅋㅋ"). They are written in
  Latin letters (or jamo) instead of the language's own script, so detectors guess nonsense and
  the Russian model, which reads Cyrillic, can't translate them. A glossary maps them to English.
* Short messages ("el habla espanol", "hola amigos"). Too few letters for a confident statistical
  guess, but obvious from the words. Per-language lists of very common chat words settle them.

Everything here works on accent-folded, lower-case words, so "español"/"espanol" and
"BLYAAAT"/"blyat" match alike.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

from chatlens.textutil import is_english_word

# phrase -> (language, English meaning). Phrases are folded (see fold()). Keep meanings plain:
# this is a translation aid, so swears are translated, not censored.
GLOSSARY: dict[str, tuple[str, str]] = {
    # Russian (transliterated)
    "cyka blyat": ("ru", "fucking hell"), "suka blyat": ("ru", "fucking hell"), "cyka blyad": ("ru", "fucking hell"),
    "suka": ("ru", "bitch"), "cyka": ("ru", "bitch"), "suchka": ("ru", "bitch"),
    "blyat": ("ru", "fuck"), "blyad": ("ru", "fuck"), "bljad": ("ru", "fuck"), "blya": ("ru", "damn"),
    "idi nahui": ("ru", "go fuck yourself"), "idi nahuy": ("ru", "go fuck yourself"),
    "idi na hui": ("ru", "go fuck yourself"), "idi na huy": ("ru", "go fuck yourself"),
    "poshel nahui": ("ru", "fuck off"), "poshel nahuy": ("ru", "fuck off"),
    "nahui": ("ru", "fuck off"), "nahuy": ("ru", "fuck off"), "nahuj": ("ru", "fuck off"),
    "pizdec": ("ru", "fucked up"), "pizdets": ("ru", "fucked up"), "pizda": ("ru", "cunt"),
    "eto pizdec": ("ru", "this is fucked"),
    "pidor": ("ru", "faggot (slur)"), "pidoras": ("ru", "faggot (slur)"), "pidaras": ("ru", "faggot (slur)"),
    "gandon": ("ru", "asshole"), "mudak": ("ru", "asshole"), "debil": ("ru", "moron"), "durak": ("ru", "fool"),
    "eblan": ("ru", "fucking idiot"), "dolboeb": ("ru", "fucking idiot"), "dolbaeb": ("ru", "fucking idiot"),
    "sosi": ("ru", "suck it"), "huy": ("ru", "dick"), "hui": ("ru", "dick"), "zaebal": ("ru", "you're pissing me off"),
    "davai": ("ru", "come on"), "davay": ("ru", "come on"), "davai davai": ("ru", "come on, come on"),
    "bystro": ("ru", "quickly"), "privet": ("ru", "hi"), "poka": ("ru", "bye"),
    "spasibo": ("ru", "thanks"), "pozhaluysta": ("ru", "please"), "pojaluista": ("ru", "please"),
    "ya ne ponimayu": ("ru", "I don't understand"), "ne ponimayu": ("ru", "I don't understand"),
    # Polish
    "kurwa": ("pl", "fuck"), "kurwa mac": ("pl", "fucking hell"), "ja pierdole": ("pl", "fuck me"),
    "spierdalaj": ("pl", "fuck off"), "cholera": ("pl", "damn"), "siema": ("pl", "hi"), "nara": ("pl", "bye"),
    # Spanish
    "puta madre": ("es", "fucking hell"), "hijo de puta": ("es", "son of a bitch"), "puta": ("es", "whore"),
    "mierda": ("es", "shit"), "joder": ("es", "fuck"), "cabron": ("es", "bastard"), "pendejo": ("es", "idiot"),
    "tu madre": ("es", "your mother (insult)"), "jaja": ("es", "haha"), "jajaja": ("es", "hahaha"),
    # Portuguese
    "caralho": ("pt", "fuck"), "porra": ("pt", "damn it"), "vai se foder": ("pt", "go fuck yourself"),
    "vsf": ("pt", "go fuck yourself"), "filho da puta": ("pt", "son of a bitch"), "fdp": ("pt", "son of a bitch"),
    "kkkk": ("pt", "hahaha"),
    # German
    "scheisse": ("de", "shit"), "verdammt": ("de", "damn"), "wichser": ("de", "wanker"),
    "arschloch": ("de", "asshole"), "hurensohn": ("de", "son of a bitch"),
    # French
    "merde": ("fr", "shit"), "putain": ("fr", "fuck"), "connard": ("fr", "asshole"), "ta gueule": ("fr", "shut up"),
    "mdr": ("fr", "lol"), "ptdr": ("fr", "lmao"), "nique ta mere": ("fr", "fuck your mother"),
    # Italian
    "cazzo": ("it", "fuck"), "vaffanculo": ("it", "fuck off"), "porca madonna": ("it", "goddammit"),
    "porco dio": ("it", "goddammit"), "stronzo": ("it", "asshole"),
    # Turkish
    "amk": ("tr", "fuck"), "aq": ("tr", "fuck"), "siktir": ("tr", "fuck off"), "orospu cocugu": ("tr", "son of a bitch"),
    # Korean jamo shorthand
    "ㅋㅋ": ("ko", "lol"), "ㅎㅎ": ("ko", "hehe"), "ㅠㅠ": ("ko", "(crying)"), "ㅜㅜ": ("ko", "(crying)"),
    "ㄱㄱ": ("ko", "go go"), "ㅇㅇ": ("ko", "yeah"), "ㄴㄴ": ("ko", "no no"), "ㅈㅅ": ("ko", "sorry"),
    "ㅅㄱ": ("ko", "good work"),
    # Japanese
    "www": ("ja", "lol"),
}

# Very common chat words per language, accent-folded. Words that are also English are removed
# below, so English text and UI labels never score here.
_COMMON_WORDS_RAW = {
    "es": """el la los las que de del un una es son estoy esta estas eres soy habla hablo hablas hablan
        espanol ingles hola amigo amigos vamos gracias por favor pero como donde cuando porque muy bien
        mal malo mala tu mi yo nosotros ellos ellas usted equipo jugar juego ayuda necesito quiero tengo
        tiene hay aqui ahora siempre nunca nada todo todos otra otro mas menos bueno buena hermano
        haces hace sabes puedo puedes tambien jaja jajaja vale oye mira eso esto""",
    "pt": """o os as um uma voce vc eu nos ele ela eles nao sim obrigado obrigada valeu bom boa jogo time
        cara mano porque muito pouco aqui agora entao tambem fala falo ingles portugues ajuda preciso
        quero tenho tem vamos joga jogar direito ruim mais tudo nada isso esse essa kkkk tmj vlw""",
    "fr": """le la les un une des je tu il elle nous vous ils est suis sont pas oui non merci salut bonjour
        bien joue jouer equipe avec pour mais tres trop rien tout quoi pourquoi comment ici maintenant
        allez vas va mdr ptdr parle francais anglais aide besoin veux c'est j'ai""",
    "de": """der das ein eine ich du er sie wir ihr ist bin bist sind nicht ja nein danke bitte hallo gut
        schlecht spielen spiel mit fur und oder aber sehr was warum wie wo hier jetzt los komm kommt
        deutsch englisch hilfe brauche kann gemacht schon gehts mal noch auch""",
    "it": """il lo la gli le un una io tu lui lei noi voi sono sei siamo non si grazie ciao bene male
        giocare gioco squadra con per ma molto troppo niente tutto cosa perche come dove qui adesso
        andiamo dai parla italiano inglese aiuto bisogno voglio va bravo""",
    "pl": """ja ty ona my wy jest sa nie tak dzieki dziekuje czesc siema dobra dobry robota gra grac druzyna
        ale bardzo co czemu dlaczego jak gdzie tu teraz chodz mowisz polski angielski pomoc potrzebuje
        chce kurwa""",
    "tr": """ben sen biz siz onlar bir bu ve ama cok ne neden nasil nerede burada simdi evet hayir
        tesekkurler sagol selam merhaba iyi kotu oyun oyunlar takim ile icin hadi gel turkce ingilizce
        yardim lazim istiyorum tamam abi kanka""",
    "nl": """het een ik jij je hij zij wij ben bent zijn niet nee dank bedankt hallo goed slecht spelen
        spel met voor maar heel wat waarom hoe waar hier nu kom gedaan nederlands engels hulp""",
    "tl": """ang ng mga ako ikaw ka siya kami tayo kayo sila natin namin hindi oo opo po wala meron
        salamat ano bakit paano saan dito ngayon kasi yung naman lang talaga sige tara galing pre pare
        bobo tanga gago tangina putangina lods petmalu ganda pogi kain laro tulong pasensya sa ba yan
        mag marunong alam gusto""",
    "sv": """jag du han hon vi ni ar inte nej tack hej bra dalig spela spel med for men mycket vad
        varfor hur var har nu kom svenska engelska hjalp""",
}
# Short or English-looking words that would make English lines score as foreign.
_NEVER_FOREIGN = {"a", "i", "is", "in", "on", "me", "no", "so", "we", "he", "do", "or", "an", "be", "us", "die",
                  "war", "art", "men", "bra", "man", "mi", "ok", "to", "the", "her", "has", "was", "hat", "will",
                  "tu", "my", "hon", "var", "har", "time", "come", "mal", "bin", "fur", "nu", "va", "lo", "le",
                  "son", "sea", "ja", "tak", "dai", "si", "il", "de", "la", "e", "o", "as", "os", "ne", "bu",
                  "ben", "sen", "gel", "ni", "du", "er", "sie", "wo", "bien", "mano", "cara", "bom", "ma"}


def fold(text: str) -> str:
    """Lower-case, strip accents, keep letters/jamo and apostrophes (repeats are squeezed per word)."""
    # NFD + drop combining marks + NFC strips accents but, unlike NFKD, leaves Korean
    # compatibility jamo (ㅋ, ㅎ) alone and recomposes Hangul syllables.
    text = unicodedata.normalize("NFD", text.casefold())
    text = unicodedata.normalize("NFC", "".join(ch for ch in text if not unicodedata.combining(ch)))
    text = re.sub(r"[^\w'\s]|[\d_]", " ", text)
    return " ".join(text.split())


def _squeeze(word: str) -> str:
    return re.sub(r"(\w)\1{2,}", r"\1", word)


_LAUGH = [
    (re.compile(r"^k{3,}$"), ("pt", "hahaha")),
    (re.compile(r"^(?:ja){2,}j?$"), ("es", "hahaha")),
    (re.compile(r"^(?:je){2,}j?$"), ("es", "hehehe")),
    (re.compile(r"^w{3,}$"), ("ja", "lol")),
    (re.compile(r"^ㅋ{2,}$"), ("ko", "lol")),
    (re.compile(r"^ㅎ{2,}$"), ("ko", "hehe")),
    (re.compile(r"^[ㅠㅜ]{2,}$"), ("ko", "(crying)")),
]
COMMON_WORDS = {
    lang: {w for w in words.split() if w not in _NEVER_FOREIGN and not is_english_word(w)}
    for lang, words in _COMMON_WORDS_RAW.items()
}
_MAX_PHRASE = max(len(k.split()) for k in GLOSSARY)


@dataclass(frozen=True)
class Gloss:
    text: str
    lang: str


def _lookup_word(word: str) -> Optional[tuple[str, str]]:
    for pattern, hit in _LAUGH:
        if pattern.match(word):
            return hit
    return GLOSSARY.get(word) or GLOSSARY.get(_squeeze(word))


def gloss(message: str) -> Optional[Gloss]:
    """English rendering of a message made of known slang (plus English filler), else None.

    "BLYAT" -> "fuck" (ru); "cyka blyat noob team" -> "fucking hell noob team" (ru).
    """
    words = fold(message).split()
    if not words or len(words) > 12:
        return None
    out: list[str] = []
    langs: list[str] = []
    i = 0
    while i < len(words):
        hit = None
        for n in range(min(_MAX_PHRASE, len(words) - i), 0, -1):
            phrase = " ".join(_squeeze(w) for w in words[i:i + n])
            hit = GLOSSARY.get(phrase) or (n == 1 and _lookup_word(words[i])) or None
            if hit:
                out.append(hit[1])
                langs.append(hit[0])
                i += n
                break
        if not hit:
            w = words[i]
            if not (is_english_word(w) or len(w) <= 2):
                return None  # an unknown word: let the real translator handle the line
            out.append(w)
            i += 1
    if not langs:
        return None
    lang = max(set(langs), key=langs.count)
    return Gloss(" ".join(out), lang)


def common_word_language(message: str, exclude: str = "") -> Optional[tuple[str, int]]:
    """(language, matched word count) if most words are common words of one language.

    Requires at least half of the words to match, and more matches than English words.
    Returns None on ties, so a real detector can break them.
    """
    words = [_squeeze(w) for w in fold(message).split()]
    if not words:
        return None
    english = sum(1 for w in words if is_english_word(w))
    scores = {lang: sum(1 for w in words if w in vocab) for lang, vocab in COMMON_WORDS.items() if lang != exclude}
    best = max(scores.values(), default=0)
    if best == 0 or best * 2 < len(words) or best <= english:
        return None
    winners = [lang for lang, s in scores.items() if s == best]
    return (winners[0], best) if len(winners) == 1 else None


def tied_languages(message: str) -> list[str]:
    """Languages sharing the top common-word score (for detector tie-breaks)."""
    words = [_squeeze(w) for w in fold(message).split()]
    scores = {lang: sum(1 for w in words if w in vocab) for lang, vocab in COMMON_WORDS.items()}
    best = max(scores.values(), default=0)
    if best == 0 or best * 2 < len(words):
        return []
    return [lang for lang, s in scores.items() if s == best]


# ---- accent restoration -------------------------------------------------------------------
# Chat is typed without accents, and the offline Spanish/Portuguese models stumble on that
# ("el habla espanol" -> "He's talking bad."; "él habla español" -> "He speaks Spanish.").
# Only words whose unaccented form is unambiguous in chat are restored.
_ACCENTS = {
    "es": {
        "espanol": "español", "ingles": "inglés", "frances": "francés", "aleman": "alemán", "aqui": "aquí",
        "alli": "allí", "tambien": "también", "facil": "fácil", "dificil": "difícil", "rapido": "rápido",
        "ultimo": "último", "adios": "adiós", "jugue": "jugué", "perdi": "perdí", "gane": "gané",
        "estas": "estás", "estan": "están", "manana": "mañana", "nino": "niño", "anos": "años",
        "companero": "compañero", "companeros": "compañeros", "despues": "después",
    },
    "pt": {
        "nao": "não", "voce": "você", "voces": "vocês", "entao": "então", "tambem": "também",
        "portugues": "português", "ingles": "inglês", "irmao": "irmão", "ninguem": "ninguém",
        "alguem": "alguém", "porem": "porém", "ja": "já", "la": "lá", "esta": "está",
    },
}
# Spanish questions and "él + verb": restored only in these phrase shapes.
_ES_QUESTION = {"que": "qué", "donde": "dónde", "como": "cómo", "cuando": "cuándo", "quien": "quién", "cual": "cuál"}
_ES_EL_VERBS = {"habla", "es", "esta", "está", "tiene", "quiere", "sabe", "juega", "dice", "va", "hace", "puede",
                "no", "se", "me", "te"}


def _match_case(src: str, repl: str) -> str:
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def restore_accents(text: str, lang: str) -> str:
    """Put back accents the player didn't type, for common unambiguous Spanish/Portuguese words."""
    table = _ACCENTS.get(lang)
    if not table:
        return text
    tokens = re.split(r"(\W+)", text)  # keep separators so spacing/punctuation survive
    words = [i for i, t in enumerate(tokens) if t and re.match(r"\w", t)]
    for pos, i in enumerate(words):
        low = tokens[i].lower()
        nxt = tokens[words[pos + 1]].lower() if pos + 1 < len(words) else ""
        repl = table.get(low)
        if lang == "es":
            if low == "el" and nxt in _ES_EL_VERBS:
                repl = "él"
            elif low == "tu" and nxt in ("eres", "estas", "tienes", "sabes", "puedes", "juegas"):
                repl = "tú"
            elif pos == 0 and low in _ES_QUESTION and len(words) > 1:
                repl = _ES_QUESTION[low]  # sentence-initial: "que haces" -> "qué haces"
            elif low == "esta" and pos > 0 and tokens[words[pos - 1]].lower() in ("donde", "dónde", "quien", "como"):
                repl = "está"
        if repl and " " not in repl:
            tokens[i] = _match_case(tokens[i], repl)
    return "".join(tokens)
