# Bengali voice chatbot

A voice chatbot that has a natural, friendly conversation in Bengali with a person for about five minutes, so that
(with their consent) we collect natural Bengali speech. It records the person's voice and the full conversation.

- Runs in a browser on a laptop or a phone. Hands-free: the person just talks, and can interrupt the bot.
- Uses Google Gemini through the internet: a live voice model talks, and small text models check safety,
  follow the topic and make subtitles. **No model runs on your machine.**
- The person may answer in any language; the bot always replies in Bengali. Subtitles in Hindi and English are
  shown for observers.

Built by Prashant Gautam and Vaibhav Negi (IE624, IIT Bombay, with TCA2I), Nov–Dec 2026.

---

## 0. Get the code

```bash
git clone https://github.com/PrashantGautam-alt/Chatbot_IE624.git
cd Chatbot_IE624
```

## 1. What you need

| Need | Notes |
|---|---|
| Python 3.12 | Other 3.11+ versions probably work (not tested) |
| `ffmpeg` | Used to build the recordings. Check: `ffmpeg -version` |
| A Gemini API key | Free key: https://aistudio.google.com/apikey (needs a Google account) |
| Internet | Every turn calls Google's servers |
| Chrome (laptop or Android) | Safari on iPhone is not tested yet |

## 2. Set up (once)

From this folder (the one with this README):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r interview/requirements.txt     # 4 packages: google-genai, fastapi, uvicorn, websockets
cp .env.example .env
```

Open `.env` and put your key in it:

```
GEMINI_API_KEY=your-key-here
```

**Never commit `.env`, never share the key in chat or email.** Each person should use their own key (see §6).

## 3. Run it

### On the laptop only

```bash
.venv/bin/python -m interview.web
```

Open http://127.0.0.1:7861 in Chrome → **Start conversation** → allow the microphone → talk.
At the end, the panel (top-right) → **Summary** plays and downloads the recordings.

### On a phone (same Wi-Fi as the laptop)

Phones allow the microphone only on `https` pages, so start it with:

```bash
HTTPS=1 .venv/bin/python -m interview.web
```

It prints an address like `https://192.168.x.y:7861`. Open it on the phone.
The first time, the phone warns "connection is not private" (we made the certificate ourselves):
Android → **Advanced → Proceed**. If the page does not load, the Wi-Fi blocks devices from seeing each other:
connect the laptop to the phone's hotspot and start again.

While `HTTPS=1` runs, anyone on the same Wi-Fi who knows the address can open the page. Press **Ctrl+C** when done.

### Options

| Want | Do |
|---|---|
| Push-to-talk instead of hands-free | add `?mode=ptt` to the address |
| Another port | `PORT=7862 .venv/bin/python -m interview.web` |

**Use wired earphones in a fairly quiet place.** On a loud speaker the bot can hear itself; in a crowd, other
voices count as speech (not tested yet).

## 4. What a conversation looks like

1. Intro (spoken): about five minutes, simple questions, no right or wrong answers, the conversation is recorded.
2. The bot asks what the person wants to talk about and follows them; it suggests easy everyday topics if needed.
3. From 3 minutes: if the person says very little, the bot gently invites longer answers.
4. At about 5 minutes: the bot says the conversation is complete and asks whether to continue or if they have
   questions. Continue → it goes on until the person says goodbye; hard stop at 10 minutes.
5. Safety: a danger sentence → emergency line; "I don't want to talk about this" → change of topic; goodbye → warm
   goodbye and end.

## 5. Where things are saved

All under `interview/out/` (never in git, it contains people's voices):

| What | Where |
|---|---|
| Person's voice only (16 kHz) | `out/sessions/<id>/person_16k.wav` |
| Whole conversation, person + bot (24 kHz) | `out/sessions/<id>/conversation_24k.wav` |
| Details of every turn (what was heard, said, timing, checks) | `out/<date>_handsfree.jsonl` |

Treat these files as personal data: don't upload or share them without consent and the lab's data rules.

## 6. Several people at the same time (Sir's question)

**Short answer:** three people talking with the same API key will **not** get mixed up. But with today's code they
must each run their **own copy** (own laptop). On **one** running server only one conversation works at a time.

| Setup | What happens |
|---|---|
| 3 people, each on their own laptop, same key | **Works.** Each conversation is its own separate connection to Google; answers never mix between people. They share the key's limits (below). |
| 3 people on **one** server (e.g. 3 phones to one laptop) | **Does not work today.** The server keeps one conversation at a time: when the 2nd person presses Start, the 1st person's conversation is closed. This is a design limit of our demo server, not of Gemini, and can be fixed (one conversation per connection). |
| 3 people, each with their own key | Best: nobody uses up anybody else's limit. Note: Google counts limits per **project**, so several keys from the same Google project still share one limit. |

**Delays and limits.** Google limits each project (number of calls per minute and per day, and how many live voice
conversations can be open at once). The free plan's limits are low and Google does not publish a clear current
number for live conversations (one old forum report said 3 at once; **verify** on the AI Studio quota page for your
project). When a limit is hit, Google refuses the call: you see "could not connect" at Start, or a slower turn while
the bot falls back to another text model. It does **not** mix up conversations. Each turn also makes about 3–4
small text-model calls (safety check, topic check, subtitles), so 3 people use those limits about 3× as fast.

**Recommendation:** for a test with several people, give each person their own key from their own Google account,
or use a paid project (Google lists much higher limits there, e.g. up to 1,000 live sessions per project on
Google Cloud). For real use by many people, the server needs the "one conversation per connection" fix and should
run on a lab server or a hosted service, not a laptop.

## 7. Tests

From this folder:

```bash
.venv/bin/python -m interview.test_edge_cases                 # conversation suite, text mode (uses your key)
.venv/bin/python -m interview.hedge_test                      # backup-model logic, fake models (no key needed)
PORT=7863 .venv/bin/python -m interview.web &                 # a second server for the voice test
.venv/bin/python -m interview.handsfree_test --port 7863      # hands-free test (computer voices: needs a Mac)
```

## 8. Known problems (4 Dec 2026)

- Can jump to a new topic while the person is still on theirs, and sometimes does not answer the person's own
  questions (our topic rules and prompt; fixes proposed).
- After very short words ("okay") a reply can wait 6–7 s (safety check runs twice).
- English subtitles may spell a name differently each time (the bot itself says it consistently).
- Not tested yet: real Bengali speakers, background noise, earphones, iPhone, campus Wi-Fi, several users at once.

## 9. Where to change things

| File | What |
|---|---|
| `interview/prompts.py` | Everything the models are told: intro, topics, rules (wording is a placeholder, no native-speaker review yet) |
| `interview/session.py` | Timing (5-minute question, 10-minute stop), model names and backup models |
| `interview/handsfree.py` | Hands-free turn-taking, interruptions, safety checks |
| `interview/web.py` / `interview/web/index.html` | The web server / the page |
