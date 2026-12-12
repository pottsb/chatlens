from chatlens.tracker import LineTracker


def test_exact_and_fuzzy_dedupe():
    t = LineTracker()
    assert not t.seen("[Team] Vlad: привет, кто идёт на базу?")
    assert t.seen("[Team] Vlad: привет, кто идёт на базу?")
    # OCR jitter: one char wrong, punctuation lost
    assert t.seen("[Tеam] Vlad привет кто идёт на базу")
    assert not t.seen("[Team] Vlad: я иду на базу")


def test_empty_counts_as_seen():
    t = LineTracker()
    assert t.seen("   ...  ")


def test_capacity_evicts_oldest():
    t = LineTracker(capacity=3, fuzzy_window=3)
    for s in ["alpha one", "bravo two", "charlie three", "delta four"]:
        assert not t.seen(s)
    assert len(t) == 3
    assert not t.seen("alpha one")  # evicted, so new again


def test_short_lines_not_over_merged():
    t = LineTracker()
    assert not t.seen("gg")
    assert not t.seen("go")
