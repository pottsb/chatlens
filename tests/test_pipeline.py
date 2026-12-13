"""Processor/Watcher with fake OCR and translator, plus a real-OCR integration test."""

import numpy as np
import pytest

from chatlens.config import Region
from chatlens.ocr import OcrLine
from chatlens.pipeline import Processor, ProcessorConfig, Watcher, changed, frame_signature
from chatlens.translate import Translation, TranslationError
from tests.conftest import render_chat


class FakeOcr:
    def __init__(self, lines):
        self.lines = lines

    def recognize(self, _img):
        return [OcrLine(t, 0.99, (0, 0, 10, 10)) for t in self.lines]


class FakeTranslator:
    name = "fake"

    def __init__(self, table):
        self.table = table
        self.calls = []

    def translate(self, text, target):
        self.calls.append(text)
        if text not in self.table:
            raise TranslationError("fake: unknown")
        return self.table[text]


def make_processor(lines, table, **cfg):
    tr = FakeTranslator(table)
    ocr = FakeOcr(lines)
    p = Processor(lambda: tr, ProcessorConfig(**cfg), ocr_factory=lambda _c: ocr)
    got = []
    errors = []
    p.entries.connect(got.extend)
    p.error.connect(errors.append)
    return p, tr, ocr, got, errors


def test_processor_translates_only_foreign_and_dedupes(qapp):
    lines = ["[Team] Vlad: привет всем", "Mike: gg wp everyone", "Juan: necesito ayuda por favor", "Bob: thank you"]
    table = {
        "привет всем": Translation("hello everyone", "ru"),
        "necesito ayuda por favor": Translation("I need help please", "es"),
    }
    p, tr, ocr, got, errors = make_processor(lines, table)
    frame = np.zeros((40, 40, 3), np.uint8)
    p.process(frame)
    assert [(e.prefix, e.translated, e.source_lang) for e in got] == [
        ("[Team] Vlad:", "hello everyone", "ru"),
        ("Juan:", "I need help please", "es"),
    ]
    assert sorted(tr.calls) == sorted(table)  # english lines never sent
    # same frame again: nothing new, no new requests
    p.process(frame)
    assert len(got) == 2 and len(tr.calls) == 2
    # a new line scrolls in
    ocr.lines = lines[1:] + ["Kim: 같이 하실래요?"]
    table["같이 하실래요?"] = Translation("Shall we play together?", "ko")
    p.process(frame)
    assert got[-1].translated == "Shall we play together?" and len(got) == 3
    assert not errors
    p.shutdown()


def test_unsure_line_detected_as_english_is_dropped(qapp):
    lines = ["Sam: brb grabbing coffee mates"]
    table = {"brb grabbing coffee mates": Translation("brb grabbing coffee mates", "en")}
    p, tr, _, got, _ = make_processor(lines, table)
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert tr.calls == ["brb grabbing coffee mates"]
    assert got == []
    p.shutdown()


def test_show_english_lists_untranslated_lines(qapp):
    p, tr, _, got, _ = make_processor(["Mike: gg wp everyone"], {}, show_english=True)
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert len(got) == 1 and got[0].translated == "" and not got[0].needs_translation
    assert tr.calls == []
    p.shutdown()


def test_translation_error_is_retried_then_reported_with_original(qapp):
    from chatlens.pipeline import MAX_TRANSLATE_ATTEMPTS

    p, tr, _, got, errors = make_processor(["Vlad: что-то непонятное"], {})
    frame = np.zeros((8, 8, 3), np.uint8)
    for _ in range(MAX_TRANSLATE_ATTEMPTS - 1):
        p.process(frame)
    assert got == [] and errors  # failure reported, line kept for a retry
    p.process(frame)
    assert len(tr.calls) == MAX_TRANSLATE_ATTEMPTS
    assert len(got) == 1 and got[0].error and got[0].original == "что-то непонятное"
    p.process(frame)  # given up: no more requests, error shown only once
    assert len(tr.calls) == MAX_TRANSLATE_ATTEMPTS and len(got) == 1
    p.shutdown()


def test_failed_line_succeeds_on_retry_and_order_is_kept(qapp):
    lines = ["Vlad: привет", "Juan: necesito ayuda por favor", "Kim: 같이 하실래요?"]
    table = {"привет": Translation("hi", "ru"), "같이 하실래요?": Translation("together?", "ko")}
    p, tr, _, got, errors = make_processor(lines, table)
    frame = np.zeros((8, 8, 3), np.uint8)
    p.process(frame)
    assert [e.translated for e in got] == ["hi", "together?"]
    assert errors == ["fake: unknown"]  # one notice per batch
    table["necesito ayuda por favor"] = Translation("I need help please", "es")  # e.g. rate limit over
    p.process(frame)
    assert [e.translated for e in got] == ["hi", "together?", "I need help please"]
    assert tr.calls.count("привет") == 1  # successful lines are not re-sent
    p.shutdown()


def test_unexpected_translator_exception_does_not_drop_batch(qapp):
    class Flaky:
        name = "flaky"

        def translate(self, text, target):
            if text == "кривой":
                raise ValueError("bad json")
            return Translation("hello", "ru")

    lines = ["A: привет", "B: кривой"]
    p = Processor(lambda: Flaky(), ProcessorConfig(), ocr_factory=lambda _c: FakeOcr(lines))
    got, errors = [], []
    p.entries.connect(got.extend)
    p.error.connect(errors.append)
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert [e.translated for e in got] == ["hello"]
    assert errors and "bad json" in errors[0]
    p.shutdown()


def test_cancel_event_stops_waiting_and_reaches_translator(qapp):
    import threading
    import time

    class Slow:
        name = "slow"
        event = None

        def set_cancel_event(self, event):
            self.event = event

        def translate(self, text, target):
            self.event.wait(30)
            raise TranslationError("cancelled")

    tr = Slow()
    p = Processor(lambda: tr, ProcessorConfig(), ocr_factory=lambda _c: FakeOcr(["A: привет"]))
    got, errors, done = [], [], []
    p.entries.connect(got.extend)
    p.error.connect(errors.append)
    p.finished.connect(lambda: done.append(1))
    threading.Timer(0.3, p.cancel_event.set).start()
    t0 = time.monotonic()
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert time.monotonic() - t0 < 2
    assert tr.event is p.cancel_event
    assert got == [] and errors == [] and done == [1]
    p.shutdown()


def test_tracker_forget():
    from chatlens.tracker import LineTracker

    t = LineTracker()
    assert not t.seen("Vlad: привет")
    assert t.seen("Vlad: привет")
    t.forget("Vlad:  привет")
    assert not t.seen("Vlad: привет")


def test_no_speaker_split(qapp):
    lines = ["Vlad: привет"]
    p, tr, _, got, _ = make_processor(lines, {"Vlad: привет": Translation("Vlad: hi", "ru")}, split_speaker=False)
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert got[0].prefix == "" and got[0].translated == "Vlad: hi"
    p.shutdown()


def test_processor_survives_ocr_crash(qapp):
    class Boom:
        def recognize(self, _):
            raise RuntimeError("kaboom")

    p = Processor(lambda: FakeTranslator({}), ProcessorConfig(), ocr_factory=lambda _c: Boom())
    errors, done = [], []
    p.error.connect(errors.append)
    p.finished.connect(lambda: done.append(1))
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert errors and "kaboom" in errors[0] and done == [1]


def test_change_detection():
    a = np.zeros((200, 300, 3), np.uint8)
    b = a.copy()
    assert changed(None, frame_signature(a))
    assert not changed(frame_signature(a), frame_signature(b))
    b[100:120, 10:200] = 255  # a new line of "text"
    assert changed(frame_signature(a), frame_signature(b))
    c = a.copy()
    c[0, 0] = 255  # a single-pixel flicker
    assert not changed(frame_signature(a), frame_signature(c))


def test_watcher_skips_unchanged_frames(qapp):
    from chatlens.capture import ImageBackend

    img = np.zeros((100, 200, 3), np.uint8)
    backend = ImageBackend(img)
    w = Watcher(backend, 200)
    sent = []
    w.requestProcess.connect(sent.append)
    w.start(Region("image", "image", 0, 0, 200, 100))
    w._tick()
    w._tick()  # busy: dropped
    w.processing_done()
    w._tick()  # unchanged: skipped
    assert len(sent) == 1
    img[40:60, 20:180] = 200
    w._tick()
    assert len(sent) == 2
    w.stop()


def test_watcher_missing_frame_message_depends_on_backend(qapp):
    from chatlens.capture import ImageBackend

    backend = ImageBackend(np.zeros((10, 10, 3), np.uint8))
    backend.grab = lambda _r: None
    w = Watcher(backend, 200)
    msgs = []
    w.status.connect(msgs.append)
    w.start(Region("image", "image", 0, 0, 10, 10))
    for _ in range(3):
        w._tick()
    assert msgs and "select the region again" in msgs[-1] and "share dialog" not in msgs[-1]
    backend.portal_mode = True
    w._missing = 0
    for _ in range(3):
        w._tick()
    assert "share dialog" in msgs[-1]
    w.stop()


@pytest.mark.ocr
def test_real_ocr_reads_mixed_scripts(cjk_font_path):
    from chatlens.ocr import OcrEngine

    lines = [
        "[Team] Vlad: привет, кто идёт на базу?",
        "[All] 小明: 我们需要更多的治疗",
        "[Party] Kim: 같이 하실래요?",
        "Juan: necesito ayuda por favor",
    ]
    img = render_chat(lines, cjk_font_path)
    eng = OcrEngine(extra_scripts=("cyrillic", "korean"))
    got = [ln.text for ln in eng.recognize(img)]
    joined = "\n".join(got)
    assert len(got) == 4, got
    assert "привет" in joined
    assert "治疗" in joined
    assert "하실래요" in joined
    assert "necesito ayuda" in joined
    # boxes are top-to-bottom
    ys = [ln.box[1] for ln in eng.recognize(img)]
    assert ys == sorted(ys)


@pytest.mark.ocr
def test_real_ocr_small_font_upscaling(cjk_font_path):
    from chatlens.ocr import OcrEngine

    img = render_chat(["Vlad: привет, как дела?", "Mike: gg wp"], cjk_font_path, size=11, width=260, line_h=16)
    eng = OcrEngine(extra_scripts=("cyrillic",))
    got = " ".join(ln.text for ln in eng.recognize(img))
    assert eng._scale and eng._scale > 1.0
    assert "привет" in got.lower()


def test_non_english_target_translates_english_and_skips_target(qapp):
    lines = ["Mike: anyone want to group up", "Hans: wie geht es dir"]
    table = {"anyone want to group up": Translation("will jemand eine Gruppe bilden", "en"),
             "wie geht es dir": Translation("wie geht es dir", "de")}
    p, tr, _, got, _ = make_processor(lines, table, target_lang="de")
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert sorted(tr.calls) == sorted(table)  # English isn't pre-filtered when the target is German
    assert [e.translated for e in got] == ["will jemand eine Gruppe bilden"]  # German line dropped
    p.shutdown()


def test_chat_lines_only_and_ignore_list(qapp):
    from chatlens.textutil import normalize

    lines = ["Applications", "Vlad: привет", "Server: Добро пожаловать!", "Documents"]
    table = {"привет": Translation("hi", "ru"), "Добро пожаловать!": Translation("Welcome!", "ru")}
    p, tr, _, got, _ = make_processor(lines, table, chat_lines_only=True,
                                      ignore_phrases=frozenset({normalize("Добро пожаловать")}))
    p.process(np.zeros((8, 8, 3), np.uint8))
    assert [e.translated for e in got] == ["hi"]
    assert tr.calls == ["привет"]  # menu words and the ignored greeting never reach the translator
    p.shutdown()


class PendingTranslator(FakeTranslator):
    """Russian needs a model that isn't downloaded yet until `ready` is set."""

    def __init__(self, table):
        super().__init__(table)
        self.ready = False
        self.callback = None

    def set_model_ready_callback(self, fn):
        self.callback = fn

    def translate(self, text, target):
        from chatlens.translate import ModelPending

        if not self.ready and self.table.get(text, Translation("", "")).source_lang == "ru":
            self.calls.append(text)
            raise ModelPending(("ru_en",), "ru", "Russian")
        return super().translate(text, target)


def _make_pending_processor(lines, table):
    tr = PendingTranslator(table)
    p = Processor(lambda: tr, ProcessorConfig(), ocr_factory=lambda _c: FakeOcr(lines))
    got, updated, errors = [], [], []
    p.entries.connect(got.extend)
    p.entriesUpdated.connect(updated.extend)
    p.error.connect(errors.append)
    return p, tr, got, updated, errors


def test_line_waiting_for_model_download_is_translated_afterwards(qapp):
    lines = ["Vlad: привет всем", "Juan: necesito ayuda por favor"]
    table = {"привет всем": Translation("hello everyone", "ru"),
             "necesito ayuda por favor": Translation("I need help please", "es")}
    p, tr, got, updated, errors = _make_pending_processor(lines, table)
    p.process(np.zeros((40, 40, 3), np.uint8))
    # shown right away, the other language isn't held up
    assert [(e.original, e.translated, e.pending != "") for e in got] == [
        ("привет всем", "", True), ("necesito ayuda por favor", "I need help please", False)]
    assert got[0].source_lang == "ru" and not got[0].error and not errors
    # seeing the line again doesn't queue it twice
    p.process(np.zeros((40, 40, 3), np.uint8))
    assert tr.calls.count("привет всем") == 1
    tr.ready = True
    tr.callback("ru_en", "")  # what the download thread does
    qapp.processEvents()
    assert [(e.uid, e.translated, e.pending) for e in updated] == [(got[0].uid, "hello everyone", "")]
    assert got[0].pending  # the GUI's copy was not mutated from the worker
    # a second notice for the same model has nothing left to do
    tr.callback("ru_en", "")
    qapp.processEvents()
    assert len(updated) == 1


def test_failed_model_download_marks_waiting_lines(qapp):
    p, tr, got, updated, errors = _make_pending_processor(["Vlad: привет"], {"привет": Translation("hi", "ru")})
    p.process(np.zeros((40, 40, 3), np.uint8))
    tr.callback("ru_en", "offline: downloading failed: down")
    qapp.processEvents()
    assert [(e.uid, e.error, e.pending) for e in updated] == [(got[0].uid, "offline: downloading failed: down", "")]
    assert errors == ["offline: downloading failed: down"]


def test_waiting_lines_ignored_after_cancel(qapp):
    p, tr, got, updated, errors = _make_pending_processor(["Vlad: привет"], {"привет": Translation("hi", "ru")})
    p.process(np.zeros((40, 40, 3), np.uint8))
    p.cancel_event.set()
    tr.callback("ru_en", "offline: download cancelled")
    qapp.processEvents()
    assert updated == [] and errors == []


@pytest.mark.ocr
def test_real_ocr_does_not_reread_lines_that_only_scrolled(cjk_font_path):
    from chatlens.ocr import OcrEngine

    chat = ["Vlad: привет, как дела?", "Mike: gg wp", "Juan: necesito ayuda", "Ana: buena jugada",
            "Dima: я на базе", "Kurt: rush mid", "Lena: спасибо всем"]
    eng = OcrEngine(extra_scripts=("cyrillic",))
    first = [ln.text for ln in eng.recognize(render_chat(chat[:6], cjk_font_path, size=14, line_h=24))]
    reads = []
    real = eng._rec_once
    eng._rec_once = lambda engine, crop: reads.append(1) or real(engine, crop)
    second = [ln.text for ln in eng.recognize(render_chat(chat[1:], cjk_font_path, size=14, line_h=24))]
    assert len(first) == len(second) == 6 and second[:5] == first[1:]
    # Lines whose neighbours stayed the same are remembered; at most the new line, the one above
    # it and the new top line are read again (by the base and Cyrillic models).
    assert len(reads) <= 6
