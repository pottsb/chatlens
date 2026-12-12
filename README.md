# ChatLens

**Live translation of game chat, on your second monitor.**

Select the chat box in your game once. ChatLens reads it with OCR, picks out the messages that
aren't in your language, translates them, and streams the results into a separate window you
can keep on another screen. It works with any game, because it only looks at pixels.

- **Free and private by default.** Translation runs offline on your own PC, so chat never leaves it.
- **Built for game chat.** Player names and `[Team]` tags stay as they are, English lines and menus
  are skipped, and slang that translators don't know (`cyka blyat`, `kurwa`, `kkkk`, `ㅋㅋ`) is
  handled by a built-in glossary.
- **Windows 10/11 and Linux** (X11 and Wayland).

<p align="center">
  <img src="docs/translation-window.png" alt="Translation window showing Russian, Chinese and Spanish chat translated to English" width="560">
</p>

## Quick start

You need **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/); on Windows,
tick "Add python.exe to PATH" during setup).

```bash
git clone https://github.com/pottsb/chatlens.git
cd chatlens
```

Then start it:

- **Windows:** double-click `start.bat`
- **Linux:** `./start.sh`

The first launch creates a private Python environment in `.venv` and installs everything
(about a minute); later launches start straight away.

### First run

A short setup wizard asks two things:

1. **How to translate.** The recommended option, *Offline on this PC*, is free, unlimited and
   private. The online services need an account and are paid beyond small free allowances; the
   free Google option needs no account but often stops working.
2. **Which languages to download** (offline only). Tick the languages you meet in chat, or use
   *Tick languages common in online games*. Each language is a one-time download of about
   75–300 MB.

<p align="center">
  <img src="docs/setup-service.png" alt="Setup wizard: choosing a translation service" width="520">
</p>

You can run the wizard again at any time with **Run setup again…** in the ChatLens window.

### Using it

1. Click **Select region…**. The screen freezes. Drag a box over the game's chat and release
   (Esc cancels; Enter keeps the previous region).
2. The **Translations** window opens. Drag it to your other monitor.
3. Play. **Stop watching** pauses. If the chat box moves, select the region again.

In the Translations window you can right-click a line to copy it, or to ignore lines like it
from now on (handy for server messages). **Ctrl +** and **Ctrl −** change the text size,
**Ctrl+P** keeps the window on top and **Ctrl+L** clears it. Scrolling up doesn't get
interrupted by new lines; a **↓ New messages** button takes you back down.

<details>
<summary>Screenshot of the ChatLens window</summary>
<p align="center"><img src="docs/control-window.png" alt="ChatLens control window" width="420"></p>
</details>

## Translation services

| Service | Cost | Notes |
|---|---|---|
| **Offline on this PC** (recommended) | Free | Unlimited and private. One-time download per language. Good for Russian, Spanish, Portuguese, German, French, Chinese, Japanese, Turkish and most European languages. **Korean is weak.** |
| DeepL | Paid (free API plan: 500,000 characters/month) | Very good quality, including Korean. Needs a DeepL API key. |
| Google Cloud Translation | Paid (monthly free quota) | Good quality. Needs a Google Cloud account with billing and an API key. |
| LibreTranslate | Free if self-hosted, paid if hosted | Open-source server; must be https unless it runs on your own PC. |
| Google (free, unofficial) | Free | No key, but uses an unofficial endpoint that often refuses requests (HTTP 429) and may stop working. Not recommended. |

### About offline translation

ChatLens uses the open [Argos Translate](https://github.com/argosopentech/argos-translate)
models (based on OPUS-MT). Models are stored in `~/.local/share/chatlens/models` on Linux or
`%LOCALAPPDATA%\ChatLens\models` on Windows. Once downloaded, a line translates in about
20–100 ms.

- A language you haven't downloaded is fetched in the background the first time it appears in
  chat. Lines in that language appear right away as "waiting for the model" and are translated
  in place once the download finishes; other languages keep translating meanwhile. To avoid the
  wait, download your common languages up front with **Download languages for offline use…**.
- Lines already in your language are skipped. Short text that isn't clearly foreign, such as
  menu labels or one-word slang, is left alone instead of guessed at. Very short phrases like
  "hola" may therefore not be translated.
- Short messages are recognised from common words, and missing Spanish and Portuguese accents
  are restored before translation, which the models need: "el habla espanol" becomes
  "He speaks Spanish."
- Translating into a language other than English goes through English (e.g. Spanish → English → German).

## FAQ

**Can this get me banned (VAC, etc.)?**
ChatLens never touches the game. It doesn't read or write game memory, inject anything, hook
graphics or send input. It copies screen pixels through the normal operating-system screenshot
route, like OBS or Discord screen share, and shows results in its own ordinary window. That is
not what anti-cheat looks for, but nobody can promise what a game publisher decides. Stricter
third-party anti-cheats (FACEIT, ESEA) have their own rules, so check theirs if you play there.

**What is sent over the internet?**
With offline translation, no chat text is sent anywhere. The network is only used to download
models. With an online service, chat lines are sent to that service. When translating into
English, obvious English lines are filtered out on your PC first.

**Where are settings and logs?**
Settings are in `~/.config/chatlens/settings.json` on Linux (readable only by you) or
`%APPDATA%\ChatLens\settings.json` on Windows. API keys are stored there in plain text. The log
is `~/.local/share/chatlens/chatlens.log` or `%LOCALAPPDATA%\ChatLens\chatlens.log`; please
attach it to bug reports. `start.sh --reset` / `start.bat --reset` starts from default settings.

## Platform notes

**Windows.** Run the game in **borderless** or **windowed** mode; exclusive full-screen often
can't be captured. If the game runs as administrator, run ChatLens as administrator too.

**Linux, Wayland** (KDE, GNOME, Hyprland, …). Wayland doesn't let apps read the screen
directly, so ChatLens uses the standard screen-share prompt: pick the monitor with the game.
The prompt appears again after each restart; pick the same monitor. Some compositors ignore
"keep on top" and window positions; use your desktop's window rules if needed.

To add ChatLens to your app menu, run `./start.sh` once, then:

```bash
packaging/install-desktop-entry.sh      # --uninstall removes it
```

## Troubleshooting

| Problem | Try |
|---|---|
| Nothing gets translated | Check the preview in the ChatLens window shows the chat. Re-select the region if the chat moved. Look for a red banner in the Translations window. |
| Menus or HUD text show up | Right-click the line → *Ignore this line from now on*, or tick **Only translate chat lines**. |
| Garbled text | Make the region tightly fit the chat; tick the right script under *Text recognition* (e.g. Cyrillic, Korean). |
| "HTTP 429" errors | The free Google endpoint is refusing requests. Switch to offline translation. |
| Black or empty preview (Windows) | Use borderless/windowed mode. |

## How it works

A timer grabs the selected region, and only when the pixels change does a worker thread run
[RapidOCR](https://github.com/RapidAI/RapidOCR) (PaddleOCR models on ONNX Runtime, with extra
per-script recognisers). Lines are de-duplicated, so scrolling never re-translates them. Then
come the slang glossary and language detection ([Lingua](https://github.com/pemistahl/lingua-py)),
and finally translation, which is cached. See [PLAN.md](PLAN.md) for the design.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'                       # Windows: .venv\Scripts\pip ...
QT_QPA_PLATFORM=offscreen .venv/bin/pytest               # all tests
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -m "not ocr"  # skip tests that need the OCR models
.venv/bin/chatlens-console --source-image shot.png       # run against a screenshot, with console logs
```

`chatlens` is the windowed entry point (no console on Windows); `chatlens-console` is the same
app with log output in the terminal.

## License

[MIT](LICENSE). The translation models, OCR models and libraries ChatLens downloads or depends on
have their own licenses (for example, the OPUS-MT models behind most offline language packs are CC-BY 4.0).
