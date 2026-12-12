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
package folder.

## Run

```bash
.venv/bin/chatlens          # Windows: .venv\Scripts\chatlens  (no console window)
.venv/bin/chatlens-console  # same app, with log output in the terminal (for debugging)
```

1. Click **Select region…**. Your screen is frozen full-screen; drag a box over the game's chat
   and release. Esc or right-click cancels; Enter keeps the previous region.
2. Watching starts right away, and the **Translations** window opens. Drag it to another monitor.
   Its size and position are saved when ChatLens closes; on Wayland the compositor decides
   where windows open, so use your desktop's window rules if it doesn't come back in place.
3. Click **Stop watching** to pause. Use **Select region…** again whenever the chat moves.
   Tick **Start watching when ChatLens opens** to skip the Start click next time.

In the translation window: right-click a line to copy it or ignore it; **Ctrl +** / **Ctrl −**
change the text size, **Ctrl+P** pins it above other windows, **Ctrl+L** clears it. If you
scroll up, new lines don't yank you back down; a **↓ New messages** button takes you there.

### Wayland (KDE, GNOME, Hyprland…)

Wayland doesn't let apps read the screen directly. ChatLens uses the standard screen-share
portal: when you click **Select region…**, the system asks which monitor to share. Pick the one
with the game. The share stays open while ChatLens runs. After a restart the system asks again,
so pick the same monitor.

To add ChatLens to your app menu (this also gives the portal a proper app identity), run
`./start.sh` once from a terminal so it installs, then:

```bash
packaging/install-desktop-entry.sh          # --uninstall removes it
```

### Windows

Run the game in **borderless / windowed** mode. Exclusive full-screen games often can't be
captured by any screen reader. If the game runs as administrator, run ChatLens as administrator too.

## Settings

| Setting | What it does |
|---|---|
| Capture method | *Automatic* picks Direct (mss) on Windows/X11 and the portal on Wayland |
| Translate into | Target language (English by default) |
| Service | **Offline on this PC (default, free)**: see below. **Google (free, unofficial)**: no key, but Google often blocks it (HTTP 429). **Google Cloud**: official API key. **DeepL**: API key (free tier: 500k chars/month). **LibreTranslate**: self-host it or use an instance with a key |
| Keep player names untranslated | `[Team] Name: message` → only `message` is translated |
| Only translate chat lines | Skip anything without a speaker (`Name: message`): menus, the start menu, tooltips, system text |
| Never translate these lines | Your ignore list. Easiest way to add to it: right-click a line in the translation window → **Ignore this line from now on** |
| Extra scripts | The base OCR model reads Chinese, Japanese and Latin script. Tick Cyrillic, Korean, Arabic… to read those too (each adds a little CPU per change) |
| Check every | How often the region is grabbed. OCR runs only when the pixels change |
| Min. confidence | Drop OCR lines below this score (raise it if junk appears) |
| Enlarge small chat fonts | Upscales tiny text before OCR (decided automatically per region) |

### Offline translation (the free default)

Translation runs on your own CPU with the open [Argos Translate](https://github.com/argosopentech/argos-translate)
models (OPUS-MT based, about 45 languages). Each language is a one-time download of
75–300 MB, stored in `~/.local/share/chatlens/models` (Linux) or `%LOCALAPPDATA%\ChatLens\models`
(Windows). After that, translating a line takes about 20–100 ms and nothing leaves your PC.

- Click **Download languages for offline use…** to fetch the languages you expect before a match.
  Nothing is pre-selected; the dialog shows the approximate total before you start.
  Anything you skip is downloaded automatically the first time it shows up in chat. Progress
  appears as a banner in the translation window, and **translation pauses until that download
  finishes** (lines that scroll out of the chat box meanwhile are missed), so pre-downloading
  is worth it. A failed download is retried later with a growing delay, not on every line.
- Lines already in your target language are skipped. Short Latin-script text that isn't clearly
  foreign (menu labels like "Applications" or "Documents", one-word slang) is left alone rather
  than guessed at, so a menu opening over the chat doesn't produce junk. The cost: very short
  phrases such as "hola" or "danke" may not be translated.
- Common gaming slang that no translator understands, like transliterated Russian swears
  ("cyka blyat", "suka"), "kurwa", "caralho", "kkkk", "jajaja" or "ㅋㅋ", is translated from a
  built-in glossary (when translating into English, with any service).
- Short messages are recognised from common words ("el habla espanol", "hola amigos",
  "dobra robota"), and missing Spanish/Portuguese accents are restored before offline
  translation, which the models need ("el habla espanol" → "He speaks Spanish.").
- Target languages other than English are reached through English (e.g. Spanish → English → German).
- Quality is good for Russian, Spanish, Japanese, Chinese, Turkish and other European languages.
  **Korean is poor** with the current Argos model; for Korean-heavy chat, DeepL or Google Cloud
  does much better.

Settings live in `~/.config/chatlens/settings.json` (Linux, readable only by you) or
`%APPDATA%\ChatLens\settings.json` (Windows). API keys are stored there in plain text.
A damaged settings file is kept as `settings.json.bad` and defaults are used. `chatlens --reset`
starts from defaults.

A log is written to `~/.local/share/chatlens/chatlens.log` (Linux) or
`%LOCALAPPDATA%\ChatLens\chatlens.log` (Windows); attach it to bug reports.

## Privacy

With the default offline service no chat text is sent anywhere. OCR and translation both run
locally; the network is used only to download models (which reveals to the model host which
languages you fetch).

With an online service and English as the target, obvious English lines are filtered out on
your machine and the rest are sent; the service then tells us which were English. With any
other target language, every chat line is sent, because the service has to detect the
language. LibreTranslate servers must use https (except on your own machine).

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
