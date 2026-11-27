# Bengali Voice Agent

A real-time voice agent that holds a natural, open-ended **Bengali** conversation of about ten minutes and records
**only the person's voice**, to collect natural conversational speech (with consent).

- Speak in **any language**; the agent always answers in **Bengali**.
- **Hands-free**: just talk. The agent notices when you stop, and you can interrupt it at any time.
- **Push-to-talk** fallback for noisy rooms.
- **Safety first**: the voice model must flag danger, goodbyes and refusals *before* it speaks, and nothing unchecked
  is ever played.

> **The LLM talks; our code decides.** A speech-to-speech model (Gemini Live) produces the conversation. Code that we can
> test enforces everything that matters: safety, language, topics, timing, when to stop and what is recorded.

IE624 course project by **Prashant Gautam** (24B4526) and **Vaibhav Negi** (24B4503).

**Repository:** <https://github.com/PrashantGautam-alt/Chatbot_IE624/tree/main>

---

## How it works

```
 browser page                     our server (FastAPI)                       Gemini Live
 ─────────────                    ────────────────────                       ───────────
 microphone (16 kHz, 20 ms) ───►  turn controller (turn ids, holds)  ◄────►  hears + speaks
 echo-aware barge-in gate          safety: tool-call flag → hold → fast gate   end of speech: 1.6 s silence
 playback by turn id      ◄─────  Bengali-only guard                         report_safety() tool call
 live text + captions              recovery: resume, else fresh + replay      session resumption
                                        │                      │
                                        ▼                      ▼  (background, never blocks the reply)
                                  recorder                text model: checker, fast gate,
                                  person_16k.wav          re-transcription, captions
                                  session.json            (5 models with fallback)
```

One hands-free turn:

1. The page streams the microphone to the server; Gemini decides the person has finished after **1600 ms** of silence.
2. Before saying anything, the voice model must call our tool **`report_safety(category, language)`**
   (`none` / `goodbye` / `decline` / `danger`). Our answer tells it what to do now: the fixed emergency sentence, a warm
   goodbye, change the topic, or "reply following this plan" (the topic chosen by our code).
3. The reply streams to the page as it is generated. If a reply ever arrives **without** a flag, it is **held** until a
   small four-field check clears it (fail-safe).
4. A second text model checks every answer in the background (refusal, goodbye, danger, language, a detail to follow
   up, what the person said about themselves) and can still correct the next turn.
5. If the person talks over the agent, playback stops at once and the rest of that turn is dropped.
6. If the connection drops, the server resumes the session, or opens a fresh one and replays the transcript.

Conversation policy (all enforced in code): the agent opens by asking **what the person would like to talk about**,
follows their topic, then moves through 13 everyday topics (personal ones only while the person is comfortable);
accepts any refusal; one short question at a time; a gentle invitation to speak Bengali after the 2nd and 5th
non-Bengali answer; warm wrap-up at 10 minutes and a hard stop at 15; never asks for phone numbers, addresses or IDs;
never guesses gender or adds gendered titles; says honestly that it is an automated assistant and that the
conversation is recorded for research.

## Requirements

- **Python 3.11 or 3.12** (tested on 3.12)
- **ffmpeg** on the PATH (macOS: `brew install ffmpeg`; Ubuntu: `sudo apt install ffmpeg`)
- A **Gemini API key** (free tier works): <https://aistudio.google.com/apikey>
- **Chrome** or Edge for the page (microphone access)
- macOS only for the automated voice tests (they use the `say` command)

## Quick start

```bash
git clone https://github.com/PrashantGautam-alt/Chatbot_IE624.git
cd Chatbot_IE624

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

cp .env.example .env          # then put your key in .env:  GEMINI_API_KEY=...

./run.sh                      # or:  .venv/bin/python -m interview.web
```

Open **<http://127.0.0.1:7861>** in Chrome, allow the microphone and press **Start**.

| URL | Mode |
|---|---|
| `http://127.0.0.1:7861/` | hands-free (default) |
| `http://127.0.0.1:7861/?mode=ptt` | push-to-talk: press the button (or hold Space), speak, press again |

Use **headphones** if you can: with laptop speakers the agent's own voice can reach the microphone.

## Output

Every conversation is saved in `interview/out/sessions/<id>/` (git-ignored):

- `person_16k.wav`: only the person's speech, 16 kHz mono, quiet listening time trimmed
- `session.json`: for every answer, its start and end time in that file, the transcript, the language and the topic

The page also offers the recording for playback and download at the end.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | (required) | in `.env` or the environment |
| `PORT` | `7861` | server port |
| `CHATBOT_SILENCE_MS` | `1600` | silence that ends a hands-free turn (800 and 1200 ms cut long answers in our tests) |
| `CHATBOT_PRECHECK` | `shadow` | keyword safety pre-check: logged only, never acts (it failed on held-out data) |
| `CHATBOT_TEST_HOOKS` | off | `1` enables the deliberate connection drop and forced-language tests; never set in normal use |

Models: voice `gemini-3.8-live`; checker and captions `gemini-3.5-flash-lite` with fallbacks
`gemini-2.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-2.5-flash`, `gemini-3.8-flash`. All timeouts and conversation
rules are constants at the top of `interview/session.py` and `interview/handsfree.py`; all prompts are in
`interview/prompts.py`.

## Tests

All tests use the real models with **fictional** content. Reports are written to `interview/test_results/`.

**Conversation suites** (no server needed): whole scripted conversations; every reply is checked automatically (Bengali
script, at most one question, short, no contact details asked, the right reaction to refusals, goodbyes, danger,
other languages, prompt injection, the 10- and 15-minute limits).

```bash
.venv/bin/python -m interview.test_edge_cases            # text mode
.venv/bin/python -m interview.test_edge_cases --voice    # answers spoken by computer voices (macOS)
.venv/bin/python -m interview.test_edge_cases --only declines_personal,immediate_danger
```

**Hands-free tests** (start a second server first; computer voices stream at real speed through the same path a
browser uses):

```bash
CHATBOT_TEST_HOOKS=1 PORT=7863 .venv/bin/python -m interview.web &

.venv/bin/python -m interview.handsfree_test --port 7863          # 6 steps: Bengali, English, barge-in, decline, danger, goodbye
.venv/bin/python -m interview.handsfree_test --port 7863 --drop   # same, with a forced connection drop
.venv/bin/python -m interview.drop_test --port 7863               # drops with a valid and an expired resume handle
.venv/bin/python -m interview.lang_test --port 7863 --guard       # the agent must always answer in Bengali
.venv/bin/python -m interview.caption_timing_test --port 7863     # how fast the live text follows the voice
```

**Latency benchmark** and **safety pre-check evaluation**:

```bash
PORT=7862 .venv/bin/python -m interview.web &
.venv/bin/python -m interview.latency_bench --port 7862 --sessions 3
.venv/bin/python -m interview.precheck_eval              # keyword rules vs labelled sentences (offline)
```

**Text-only terminal run** (one scripted conversation, useful for debugging):

```bash
.venv/bin/python -m interview.run_interview --script interview/scenarios/chat_smoke.txt
```

## Experiments

`experiments/phase0/` holds the isolated experiments that shaped the hands-free design (they never touch the
production code): turn-detection thresholds (`e2`), barge-in (`e3`), the token cost of an always-open microphone (`e4`),
the safety flag as a tool call (`e1`, `e1d`), and a model of the turn controller checked on every event ordering
(`e5`). Run them from their folder, e.g.:

```bash
cd experiments/phase0
../../.venv/bin/python e2_vad_cutoffs.py
../../.venv/bin/python e5_race.py                # offline, no API calls
```

## Project structure

```
Chatbot_IE624/
├── run.sh                      start the server
├── requirements.txt
├── .env.example                copy to .env and add your key
├── interview/
│   ├── web.py                  FastAPI server: page, push-to-talk API, WebSocket routes (/ws, /ws_live)
│   ├── web/index.html          the page: orb, live text, captions, panel, hands-free + push-to-talk
│   ├── session.py              conversation engine: Gemini Live session, checker, topic plan, rules, recovery
│   ├── handsfree.py            hands-free engine: streaming mic, safety tool call, fast gate, barge-in, Bengali guard
│   ├── prompts.py              every prompt and fixed sentence (with hand-written captions)
│   ├── recorder.py             person-only recording + per-answer positions
│   ├── captions.py             Hindi / English captions for observers
│   ├── precheck.py, quality.py keyword pre-check (shadow only) and audio-quality helpers
│   ├── run_interview.py        terminal runner (text or computer voice)
│   ├── test_edge_cases.py      conversation suites (scenarios/edge_cases.json)
│   ├── handsfree_test.py, drop_test.py, lang_test.py, caption_timing_test.py, latency_bench.py
│   ├── precheck_eval.py, precheck_shadow_report.py
│   └── scenarios/              suite scenarios and labelled safety sentences (fictional)
└── experiments/phase0/         hands-free design experiments
```

## Privacy and safety notes

- Only the person's voice is saved, and recordings never leave your machine except as audio sent to the Gemini API.
- On the free tier, the provider may use inputs to improve its products: use **fictional content only**. Real data
  collection needs explicit consent, agreed data rules and a paid tier (or your own servers).
- For danger, the agent plays one fixed sentence word for word. It is not a counsellor or an emergency service.
- The Bengali wording of the prompts has not yet been reviewed by a native speaker.

## Known limitations

- Natural regional speech is still hard for the voice model: when it does not understand, it asks the person to repeat
  instead of guessing.
- Automated tests use computer voices; real rooms, accents and echo are harder.
- A reply that arrives without a safety flag waits for the fast check (about 4 s); correct, but slower.
