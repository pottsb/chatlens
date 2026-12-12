# ChatLens — plan

Desktop app that watches one region of the screen (a game's chat box), reads it with
OCR, translates the non-English lines, and streams the results into a separate window
that you can put on another monitor.

## Stack

| Concern | Choice | Why |
|---|---|---|
| Language / UI | Python 3.10+, PySide6 (Qt 6) | One codebase for Windows and Linux, good multi-monitor and HiDPI support |
| Capture (Windows, X11) | `mss` | Fast, no dependencies, grabs only the region |
| Capture (Wayland) | Qt `QScreenCapture` (xdg-desktop-portal + PipeWire) | Wayland blocks direct screen reads; the portal is the supported route. You pick the monitor once in the system dialog |
| OCR | RapidOCR (PaddleOCR models on ONNX Runtime) | Installs with pip (no Tesseract to set up), good on game fonts. The base model reads CJK and Latin; extra Cyrillic/Korean/… models run per line, and the best reading wins |
| Translation | **Offline by default**: Argos Translate models run with CTranslate2 (SentencePiece or Moses+BPE tokenisation), Lingua for language ID. Online options: Google (free endpoint), Google Cloud, DeepL, LibreTranslate | Free and unlimited, nothing to block, private. Models are downloaded per language on demand or from a dialog; other target languages pivot through English. Results are cached |

## How it runs

```
GUI thread                                   worker thread
──────────                                   ─────────────
QTimer (interval) ─► backend.grab(region)
                     change detection ──changed──► Processor.process(frame)
                     (skip if worker busy)          OCR → group boxes into lines
                                                    LineTracker (fuzzy dedupe)
                                                    language heuristic
                                                    translate (cached)
TranslationWindow ◄──── entry signal ───────────── ChatEntry
```

* **Region selection**: take a snapshot from the capture backend and show it full-screen.
  You drag a rectangle over it. The region is stored in the backend's own pixel space
  (monitor index + rect, or the portal stream + rect), so the mapping holds with mixed DPI
  and on Wayland, where windows can't see global coordinates.
* **Change detection**: a downscaled grayscale diff skips OCR when the chat hasn't changed.
* **Dedupe**: lines are normalised and fuzzy-matched against recent lines, so OCR jitter
  and scrolling don't re-translate the same message.
* **Language check**: non-Latin script → translate. Latin text made mostly of common English
  words and gaming slang (gg, wp, lol…) → skip. Unsure → send it and drop the result if the
  service says the source was already English.
* **Speaker split**: `[Team] Name: message` keeps the prefix as-is and translates only the message.

## Windows

1. **Control window**: select region, start/stop, live preview of the captured region, settings.
2. **Translation window**: a normal top-level window (move it to any monitor), with optional
   always-on-top, adjustable font size and opacity, and optional original text under each
   translation. Its geometry is remembered.
3. **Region selector**: a temporary full-screen overlay.

## Testing

* Unit: text heuristics, speaker split, dedupe, translator response parsing (mocked HTTP), caching.
* Integration: synthetic multilingual chat image → real OCR → pipeline with a fake translator.
* UI smoke tests under `QT_QPA_PLATFORM=offscreen`: selector drag → rect mapping, windows build,
  entries render.
* End to end: run the app against a static image source (`--source-image`).
