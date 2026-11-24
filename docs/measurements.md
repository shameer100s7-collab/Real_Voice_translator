# Measurements

Numbers on this dev machine, over a home connection that proved **unstable**
during testing. Re-measure before drawing conclusions about the pipeline.

## Stage latency (Phase 1)

`python -m tools.turn --say "..." --from en --to ja`

| Stage | Observed | Notes |
|---|---|---|
| STT (`whisper-large-v3-turbo`) | 748 – 1123ms, one 7064ms outlier | Same 4.5s clip, repeated |
| Translation TTFT (`gpt-oss-120b`, reasoning low) | 401 – 1115ms warm; 12.2s and 17.6s spikes | Spikes correlate with network stalls, not prompt size |
| TTS (`edge-tts`) | 1335 – 2254ms warm; 35627ms once | DNS for `speech.platform.bing.com` failed 4× in 10 min |

**Conclusion:** the 1.45s first-audio target is not achievable on this
connection. Treat 2–4s as the design case and 8s+ as a state the UI must
survive without looking broken. This is a network/provider property, not a
pipeline property — verify on the phone's own connection before optimising.

## Model choice

| Configuration | TTFT (short prompt) | Verdict |
|---|---|---|
| `gpt-oss-120b`, default reasoning | 342 – 1014ms, jittery | baseline |
| **`gpt-oss-120b`, `reasoning_effort=low`** | **402 – 471ms, stable** | **chosen** |
| `gpt-oss-20b`, default | 536 – 605ms | fallback |
| `gpt-oss-20b`, low | 442 – 658ms | no better than 120b-low |

Quality check, `120b` + low, all outputs passed the script/ratio validator:

- en→ja `私は6時までに空港に着かなければならず、2つの大きなスーツケースがあります。`
- en→ar `هل يمكنك إخباري أين أقرب صيدلية؟`
- en→es `Los boletos cuestan 1,200 yenes cada uno, y el último tren sale a las 12:40.`

## Model availability (this account)

`llama-3.1-8b-instant` and `llama-3.3-70b-versatile` return **404** — they are
not entitled, so they must never be configured as fallbacks. Available:
`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `allam-2-7b`,
`whisper-large-v3`, `whisper-large-v3-turbo`.

## Voice ids

`de-DE-KatjaNeural` no longer exists (replaced with `de-DE-TanjaNeural`). All 33
registered voices resolve as of this run; check with
`python -m tests.check_voices` before a release.

## Device baseline

Redmi Note 11 (`light_p_in`), Android 14 / SDK 34, Chrome 158.0.8127.42.
Viewport 396×783 CSS px @ 2.725 DPR. `getUserMedia`, `MediaRecorder`
(`audio/webm;codecs=opus`), `AudioContext` and `SpeechRecognition` all
available; a 7.6s test recording came back as 118KB and played back.
