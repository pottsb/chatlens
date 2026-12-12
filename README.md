# ChatLens

Translate game chat live. Pick the chat box on screen once; ChatLens reads it with OCR, works
out which lines aren't English, translates them, and streams the results into a separate
window you can put on your second (or third, or fourth) monitor.

Works on **Windows 10/11** and **Linux (X11 and Wayland)**.

## Quick start

Needs Python 3.10 or newer. From the project folder:

- **Linux:** `./start.sh`
- **Windows:** double-click `start.bat`

The first run creates `.venv` and installs everything; later runs start straight away.
Arguments are passed through (`./start.sh --debug`, `start.bat --reset`). `start.sh`
reinstalls by itself when `pyproject.toml` changes; on Windows use `start.bat --reinstall`.

## Manual install

```bash
git clone <this repo> chatlens && cd chatlens
python -m venv .venv
```

Linux:
```bash
.venv/bin/pip install -e .
```

Windows (PowerShell):
```powershell
.venv\Scripts\pip install -e .
```

The first time it reads text, ChatLens downloads the OCR models (~30 MB) into the RapidOCR
package folder. After that it works offline, apart from the translation requests.

## Run

```bash
.venv/bin/chatlens          # Windows: .venv\Scripts\chatlens
```

1. Click **Select region…**. Your screen is frozen full-screen; drag a box over the game's chat
   and release. (Esc or right-click cancels.)
2. Watching starts right away, and the **Translations** window opens. Drag it to another monitor;
   its position is remembered.
3. Click **Stop watching** to pause. Use **Select region…** again whenever the chat moves.

### Wayland (KDE, GNOME, Hyprland…)

Wayland doesn't let apps read the screen directly. ChatLens uses the standard screen-share
portal: when you click **Select region…**, the system asks which monitor to share. Pick the one
with the game. The share stays open while ChatLens runs. After a restart the system asks again,
so pick the same monitor.

To give the portal a proper app identity (and stop the "App info not found" warning), install
the desktop entry:

```bash
cp packaging/chatlens.desktop ~/.local/share/applications/
```

### Windows

Run the game in **borderless / windowed** mode. Exclusive full-screen games often can't be
captured by any screen reader. If the game runs as administrator, run ChatLens as administrator too.

## Settings

| Setting | What it does |
|---|---|
| Capture method | *Automatic* picks Direct (mss) on Windows/X11 and the portal on Wayland |
| Translate into | Target language (English by default) |
| Service | **Google (free, unofficial)**: no key, but Google sometimes blocks it (HTTP 429). **Google Cloud**: official API key. **DeepL**: free API key works (500k chars/month). **LibreTranslate**: self-host it or use a public instance |
| Keep player names untranslated | `[Team] Name: message` → only `message` is translated |
| Extra scripts | The base OCR model reads Chinese, Japanese and Latin script. Tick Cyrillic, Korean, Arabic… to read those too (each adds a little CPU per change) |
| Check every | How often the region is grabbed. OCR runs only when the pixels change |
| Min. confidence | Drop OCR lines below this score (raise it if junk appears) |
| Enlarge small chat fonts | Upscales tiny text before OCR (decided automatically per region) |

Settings live in `~/.config/chatlens/settings.json` (Linux) or `%APPDATA%\ChatLens\settings.json`
(Windows). `chatlens --reset` starts from defaults.

## Privacy

Only the chat lines that look non-English are sent to the translation service you pick. Lines
already in English are filtered out on your machine. OCR runs locally. Uncertain Latin-script
lines (e.g. Spanish without accents) are sent, and dropped if the service says they were English.

## How it works

See [PLAN.md](PLAN.md). In short: a GUI-thread timer grabs the region → change detection →
worker thread runs RapidOCR (base model + per-script recognisers, best reading per line wins) →
fuzzy dedupe so scrolling/jitter never re-translates → language heuristic → cached translation →
translation window.

## Development

```bash
.venv/bin/pip install -e '.[dev]'
QT_QPA_PLATFORM=offscreen .venv/bin/pytest            # all tests
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -m "not ocr"   # skip the model-backed tests
.venv/bin/chatlens --source-image some_screenshot.png  # run against a static image
```
