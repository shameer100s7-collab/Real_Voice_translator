# Feather — real voice translator

Two people, two languages, one phone. Hold to speak, release; the app
transcribes what you said, translates it, and speaks the translation in the
other person's language. They reply into the same screen.

Android only, as a PWA. The old Streamlit demo (`app.py`) still runs and is
kept until the new frontend reaches parity.

## Run it

```powershell
# once
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# every time
.\.venv\Scripts\python.exe server.py
```

Then open <http://localhost:8000> on the computer.

`.env` needs `GROQ_API_KEY`. Optional: `DEVICE_TOKEN` (when set, `/api` calls
require it), `PORT`, `STT_MODEL`, `CHAT_MODEL`, `TTS_PRIMARY`, `TTS_FALLBACK`.

## Run it on the phone

Microphones need a secure context. `http://localhost` counts as one, so the
phone's own localhost is forwarded to this machine — no certificate, no CA
install:

```powershell
& "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe" reverse tcp:8000 tcp:8000
```

Connect the phone over USB with Developer options → USB debugging enabled, then
open <http://localhost:8000> in Chrome on the phone. The first page is a device
check: it reports whether the microphone, recorder format and live-caption API
are available, and records a test clip.

To see realistic network latency, tunnel instead of forwarding:

```powershell
cloudflared tunnel --url http://localhost:8000
```

That gives a trusted `https://…trycloudflare.com` URL. It is a public URL, so
set `DEVICE_TOKEN` if you leave it running.

## Layout

```
server.py            FastAPI: routes, static mount, access log
config.py            every tunable, in one place
services/
  languages.py       Whisper code <-> BCP-47 <-> TTS voice, plus script check
  stt.py             Whisper + the gates that reject silence and noise
  translate.py       streaming translation, sentence chunking, validation
  tts.py             edge-tts with gTTS fallback, retries, disk cache
  pipeline.py        one turn, as a stream of events
  cache.py           content-addressed mp3 store
tools/turn.py        run a single turn from the terminal
web/index.html       Phase 0 device check (replaced by the real shell in Phase 3)
docs/measurements.md measured latency, model choice, device baseline
tests/               43 tests, every provider mocked
```

## Run one turn without a phone

The `--say` form synthesises the source audio itself:

```powershell
.\.venv\Scripts\python.exe -m tools.turn --say "How far is the station?" --from en --to ja
.\.venv\Scripts\python.exe -m tools.turn recording.webm --to es
```

It prints the transcript, the translation, each audio clip with its timing,
and the totals:

```
  heard [en] Excuse me, how far is the train station from here?
         748ms
  audio 1: 3818ms (edge) d03b6d4da47b97b86d06.mp3  <- Disculpe, ¿qué tan lejos...
  total 3818ms (wall 3818ms)
  first text 1882ms · first audio 3818ms
```

## Checks

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m tests.check_voices
```

## Known environment issue

`speech.platform.bing.com` (edge-tts) fails DNS resolution intermittently on
this network, and Groq response times spike to 10s+ occasionally. Both are
retried, both fall back, and generated audio is cached — but the 1.45s
first-audio target from the plan is not achievable here. See
`docs/measurements.md`.

