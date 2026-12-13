import pytest

from chatlens.textutil import Script, Verdict, classify, normalize, script_counts, split_speaker


@pytest.mark.parametrize(
    "text,expected",
    [
        ("привет, кто идёт на базу?", Verdict.FOREIGN),
        ("我们需要更多的治疗", Verdict.FOREIGN),
        ("よろしくお願いします", Verdict.FOREIGN),
        ("같이 하실래요?", Verdict.FOREIGN),
        ("¿dónde está el enemigo?", Verdict.FOREIGN),
        ("Schöne Grüße aus Berlin", Verdict.FOREIGN),
        ("gg wp everyone", Verdict.ENGLISH),
        ("need heal at mid please", Verdict.ENGLISH),
        ("lol", Verdict.ENGLISH),
        ("12345 !!!", Verdict.ENGLISH),
        ("xd", Verdict.ENGLISH),
        ("necesito ayuda por favor", Verdict.UNSURE),
        ("vamos pessoal bora", Verdict.UNSURE),
        ("Ok Vlad привет", Verdict.FOREIGN),
    ],
)
def test_classify(text, expected):
    assert classify(text) is expected


def test_script_counts():
    c = script_counts("abc где 中文 한국")
    assert c[Script.LATIN] == 3 and c[Script.CYRILLIC] == 3 and c[Script.CJK] == 2 and c[Script.HANGUL] == 2


@pytest.mark.parametrize(
    "line,prefix,msg",
    [
        ("[Team] Vlad: привет всем", "[Team] Vlad:", "привет всем"),
        ("[All] [Guild] 小明: 我们走吧", "[All] [Guild] 小明:", "我们走吧"),
        ("小明：我们走吧", "小明：", "我们走吧"),
        ("<Kim> 같이 하실래요?", "<Kim>", "같이 하실래요?"),
        ("【世界】玩家A: 你好", "【世界】玩家A:", "你好"),
        ("no speaker here at all", "", "no speaker here at all"),
        ("https://example.com/path", "", "https://example.com/path"),
        ("Player One: 12:30 at base", "Player One:", "12:30 at base"),
    ],
)
def test_split_speaker(line, prefix, msg):
    assert split_speaker(line) == (prefix, msg)


def test_split_speaker_long_name_is_not_a_prefix():
    line = "this is a long sentence that happens to contain a colon: yes"
    assert split_speaker(line) == ("", line)


def test_normalize():
    assert normalize("Hello,  World!") == normalize("hello world")
    assert normalize("ＡＢＣ") == "abc"  # full-width folded
    assert normalize("...") == ""


def test_fold_homoglyphs_fixes_ocr_lookalikes():
    from chatlens.textutil import fold_homoglyphs

    assert fold_homoglyphs("Е3.69 - Е5.") == "E3.69 - E5."  # Cyrillic Е read in "E5"
    assert fold_homoglyphs("M Games о") == "M Games o"
    assert fold_homoglyphs("привет всем") == "привет всем"  # real Russian untouched
    assert fold_homoglyphs("Ok Vlad привет") == "Ok Vlad привет"
    assert fold_homoglyphs("Σας ευχαριστώ") == "Σας ευχαριστώ"
