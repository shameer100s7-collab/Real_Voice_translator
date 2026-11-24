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
services/languages.py  Whisper code <-> BCP-47 <-> TTS voice, plus script check
web/index.html       Phase 0 device check (replaced by the real shell in Phase 3)
tests/check_voices.py  run before release; voices vanish without notice
```

## Checks

```powershell
.\.venv\Scripts\python.exe -m tests.check_voices
```
