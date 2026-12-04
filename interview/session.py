"""
The conversation engine (D33: open-ended conversation core).  One object = one conversation.

    async with Interview(key) as iv:            # (class name kept from the earlier interview version)
        greeting = await iv.start()             # bot greets + asks how the person's day is going
        reply = await iv.answer_audio(pcm16k)   # one push-to-talk turn (or answer_text for tests)
        ...                                      # until reply["done"]
        summary = iv.summary()

Purpose (D32): a natural ~5-minute chat (D45, Sir 3 Dec) so the person speaks a lot; their voice (with consent) is collected as
natural Bengali speech.  Each turn:
  1. the person's audio goes to Gemini Live, which replies in Bengali voice
  2. IN PARALLEL a text model ("tracker") judges the answer: language, declined personal questions?, topic done?,
     wants to stop?, danger now?, a detail worth following up, what the person said about themselves
  3. CODE decides: keep the topic or move to a new one (personal topics first; general ones if personal questions are
     declined; new topic after 2 short answers or when the topic is done); a gentle invitation to Bengali after 2
     answers in another language; wrap up at 5 min if the person has spoken 2 min, else keep going and push for
     longer answers (latest wrap-up 9 min, close at 10 min) or when the person wants; fixed lines for
     "not heard" and danger; replies always in Bengali
  4. code tells the Live model the plan in a hidden [SYSTEM NOTE] before the next answer
  5. every stage is timed and logged as JSON lines in interview/out/
"""
import asyncio, hashlib, io, json, os, re, time, unicodedata, wave
from pathlib import Path

from google import genai
from google.genai import types

from interview.recorder import SessionRecorder
from interview.precheck import precheck
from interview.prompts import (PUSH_NOTE, TOPICS, CHAT_PROMPT, TRACKER, STEER_CONTINUE, STEER_NEW_TOPIC, LANG_NUDGE, PROFILE_NOTE,
                               WRAP_UP_NOTE, FINISH_NOTE, BENGALI_ONLY_NOTE, SAY_EXACTLY_NOTE, HEARD_INSTEAD_NOTE,
                               REDO_WITH_PLAN_NOTE, UNWILLING_NOTE,
                               PROMPT_VERSION, REPEAT_LINE, EMERGENCY_LINE, GREETING)

LIVE_MODEL = "gemini-3.8-live"        # tested Nov 25 (D23)
TEXT_MODEL = "gemini-3.5-flash-lite"  # fast + available on free tier (Nov 25 test: ~4 s)
# fallbacks, tried in order; on Nov 25 3.8-flash gave 503 "high demand" and 3.5-flash timed out
# 26 Nov: all three of 3.5-flash-lite / 3.1-flash-lite / 3.8-flash returned 503 "high demand" at once, so older,
# less busy models were added and failed calls are retried after a short wait (backoff), within a time budget.
# 4 Dec (D48): 2.5-flash-lite removed (404 "no longer available to new users"); 2.5-flash moved up: fastest on the
# safety prompt that day (median 0.65 s, 4/4), while 3.5/3.6/3.7/3.8-flash timed out or answered 503.
TEXT_FALLBACKS = ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-3.8-flash"]
HEDGE_MODEL = "gemini-2.5-flash"     # D48: the backup request for the fast safety check
HEDGE_AFTER = 1.5                    # D48: seconds; a healthy safety check answers in ~0.9 s (max 1.45 s, 4 Dec)
EXTRACT_TIMEOUT = 10                  # seconds per text-model try
JSON_BUDGET = 30                      # seconds for all tries together (then give up; the interview continues)
BACKOFF = [1.0, 2.5]                  # wait before round 2 and round 3
REPLY_TIMEOUT = 40                    # seconds to wait for the Live model (was 90: nobody waits 90 s)
# ---- conversation pacing (D45, Sir 3 Dec: about 5 minutes; push if the person's own voice is under 2 minutes) ----
TARGET_S = 5 * 60                     # seconds: the planned length (the intro says "about five minutes")
MIN_PERSON_SPEECH_S = 2 * 60          # seconds of the person's own voice we want before wrapping up
PUSH_FROM_S = 3 * 60                  # from here on, push for longer answers if the person is behind pace
LATEST_WRAP_S = 9 * 60                # start wrapping up by now even if the person spoke less than 2 minutes
HARD_CAP = 10 * 60                    # seconds: close after the current answer, no matter what
WRAP_UP_AT = TARGET_S                 # (old name, still used by the page's timer and the tests)
SHORT_ANSWER_WORDS = 6                # an answer shorter than this counts as "short"
SHORT_STREAK_FOR_NEW_TOPIC = 3        # this many short answers in a row -> move to a new topic
MAX_TURNS_PER_TOPIC = 10              # variety: move on after this many turns on one topic
NUDGE_AT = (2, 5)                     # invite Bengali after this many non-Bengali answers in a row (2nd, then 5th)
ASK_IF_STOP_AFTER_REFUSALS = 3        # 3 refusals in a row -> the bot kindly asks whether they want to stop (never forced)
WORDS_PER_SECOND_ESTIMATE = 2.5
# Two-stage safety gate for streaming (D38).  off = not used; shadow (default) = run the instant rule-based pre-check
# on every turn and LOG what it would have done next to the AI checker's verdict, changing nothing; on = "clearly safe"
# replies may stream before the AI checker finishes, explicit goodbye/decline/danger force the matching response.
# Switch on only after the independent test set and the shadow log show no dangerous disagreements.
PRECHECK_MODE = os.environ.get("CHATBOT_PRECHECK", "shadow")
CONTENT_HOLDS = ("not heard", "danger", "goodbye", "decline")   # hold reasons about WHAT was said (not the clock)
# Transcription language hint (tested 26 Nov on 3 clips): without it Gemini wrote short Bengali as Hindi in English
# letters ("Achha, abhi main rakh rahi hun…") and longer Bengali in English letters; with these codes both came back
# in Bengali script and Hindi stayed Hindi.  bn-BD not tested yet (verify before adding).
TRANSCRIPTION_LANGUAGES = ["bn-IN", "hi-IN", "en-IN"]       # text mode only: estimate speaking time from words
EVIDENCE_OVERLAP = 0.6                # share of words that must appear in the person's words (used for the name)
# Language rule v5 (Prashant, 26 Nov): the person may speak ANY language; the bot ALWAYS speaks Bengali.
# The answer's language is only recorded (log, page tag, summary); it never makes the code ignore an answer.
FOREIGN = ("hi", "en", "other")
# Transcript safety net (voice suite 26 Nov: 1/35 turns, a 13-word answer came back as "Thik ache." while the voice
# model clearly understood all of it -> the checker found no facts).  People say ~2-3 words/s: a long recording with
# very few transcribed words is re-transcribed by the text model.
MIN_WORDS_PER_SECOND = 0.8
MIN_SECONDS_FOR_CHECK = 2.5
RETRANSCRIBE_PROMPT = ("Transcribe this audio exactly, word for word, in the language and script it is spoken in "
                       "(Bengali in Bengali script, Hindi in Devanagari, English in Latin letters). Return ONLY JSON: "
                       '{"text": "..."}')
LANG_NAME = {"bn": "Bengali", "hi": "Hindi", "en": "English", "other": "another language", "none": "-"}
OUT_DIR = Path(__file__).resolve().parent / "out"
AUDIO_CACHE_DIR = OUT_DIR / "audio_cache"


# ---------- text helpers ----------
def normalize(text):
    """Same Bengali can be typed with different code points (e.g. য় as one or two characters) and with
    invisible joiners.  Normalise both sides before comparing so the guard does not drop real Bengali."""
    t = unicodedata.normalize("NFC", text or "")
    return t.replace("‌", "").replace("‍", "").lower()


# Devanagari LETTERS only: the danda "।" (U+0964) and "॥" (U+0965) sit in the Devanagari block but Bengali uses them as
# its full stop.  Including them glued "।" to Bengali words ("করেছে।" != "করেছে") and broke the guard (found by the
# edge-case suite, 26 Nov).
DEVANAGARI = "\u0900-\u0963\u0966-\u097f"
BENGALI = "\u0980-\u09ff"


def _words(text):
    """Words in ANY script (answers may come in any language): runs of letters, vowel signs and digits
    (Unicode categories L, M, N).  Punctuation, incl. the danda, and spaces split words."""
    out, cur = [], []
    for ch in normalize(text):
        if unicodedata.category(ch)[0] in "LMN":
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def reply_not_bengali(said):
    """The bot must speak only Bengali: Devanagari letters, or 3+ words in Latin letters, = not Bengali."""
    return bool(re.search(f"[{DEVANAGARI}]", said or "")) or len(re.findall(r"[A-Za-z]{2,}", said or "")) >= 3


def overlap(a, b):
    """Share of the words of a that also occur in b."""
    wa = _words(a)
    if not wa:
        return 0.0
    wb = set(_words(b))
    return sum(w in wb for w in wa) / len(wa)


def evidence_ok(evidence, person_text):
    """Guard: does the evidence quote really come from what the person said?"""
    return overlap(evidence, person_text) >= EVIDENCE_OVERLAP




# Common little words that give a language away when speech-to-text writes it in English letters.
# (Browser test 26 Nov: Hindi speech came back as "Kal sham bazaar mein kisi ne mera mobile phone chura liya" and the
# checker model called it "Bengali in Latin letters".)
HINDI_LATIN = {"mein", "mera", "meri", "mere", "hai", "hain", "tha", "thi", "kya", "nahi", "nahin", "kisi", "liya",
               "gaya", "gayi", "hua", "hui", "aur", "bhi", "mujhe", "maine", "kal", "kaha", "hum", "aap", "yeh", "woh"}
BENGALI_LATIN = {"amar", "ami", "apni", "apnar", "theke", "hoyeche", "hoye", "kore", "geche", "ache", "chilo",
                 "ekta", "keu", "kotha", "bolchi", "amra", "amader", "gotokal", "kal", "niye", "korechhe", "chhilo"}


def script_language(text):
    """Deterministic language LABEL (for the record) that needs no model: by alphabet.  Mostly Devanagari -> 'hi';
    mostly another non-Latin alphabet (e.g. Tamil; the checker once called Tamil "bn") -> 'other'; English letters
    with clearly more Hindi little-words than Bengali ones -> 'hi'.  Else None (the checker model decides)."""
    scripts = {}
    for ch in text or "":
        if unicodedata.category(ch).startswith("L"):
            s = unicodedata.name(ch, "X").split()[0]
            scripts[s] = scripts.get(s, 0) + 1
    if scripts:
        top, n = max(scripts.items(), key=lambda x: x[1])
        if n >= 3 and top not in ("BENGALI", "LATIN"):
            return "hi" if top == "DEVANAGARI" else "other"
    bn = scripts.get("BENGALI", 0)
    dev = scripts.get("DEVANAGARI", 0)
    if bn == 0 and dev == 0:
        words = re.findall(r"[a-z]+", (text or "").lower())
        hi_n = sum(w in HINDI_LATIN for w in words)
        bn_n = sum(w in BENGALI_LATIN for w in words)
        if hi_n >= 2 and hi_n > bn_n:
            return "hi"
    return None


async def generate_json(client, prompt, models, log=None, timeout=EXTRACT_TIMEOUT, budget=JSON_BUDGET):
    """Ask text models for a JSON object.  Overloaded (503) or slow model -> next model at once; when every model
    failed, wait (1 s, then 2.5 s) and try the list again; stop when the time budget is used up.  None = gave up."""
    t0 = time.perf_counter()
    for rnd in range(len(BACKOFF) + 1):
        if rnd:
            await asyncio.sleep(BACKOFF[rnd - 1])
        for model in models:
            left = budget - (time.perf_counter() - t0)
            if left <= 1:
                return None, None
            try:
                r = await asyncio.wait_for(client.aio.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0)),
                    min(timeout, left))
                data = json.loads(r.text)
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                return data, model
            except Exception as e:
                if log:
                    log("extract_error", {"model": model, "round": rnd + 1, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    return None, None



async def hedged_json(client, prompt, models, log=None, timeout=EXTRACT_TIMEOUT, budget=JSON_BUDGET,
                      hedge_model=HEDGE_MODEL, hedge_after=HEDGE_AFTER):
    """D48 backup request.  Ask `models` in order (as generate_json).  If no answer after `hedge_after` s, ALSO ask
    `hedge_model` at the same time and keep whichever valid answer comes first; the other call is cancelled.
    Normal (fast) answers never start the second call.  Same return as generate_json: (data, model) or (None, None)."""
    t0 = time.perf_counter()
    main = asyncio.create_task(generate_json(client, prompt, [m for m in models if m != hedge_model], log, timeout, budget))
    tasks = [main]
    try:
        done, _ = await asyncio.wait(tasks, timeout=hedge_after)
        if main in done and main.result()[0] is not None:
            return main.result()
        left = budget - (time.perf_counter() - t0)
        backup = asyncio.create_task(generate_json(client, prompt, [hedge_model] + [m for m in models if m != hedge_model],
                                                   log, timeout, left))
        tasks.append(backup)
        if log:
            log("hedge", {"after_s": round(time.perf_counter() - t0, 2), "main_gave_up": main in done})
        pending = {backup} if main.done() else {main, backup}
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                data, model = t.result()
                if data is not None:
                    return data, model
        return None, None
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()

# ---------- fixed-line audio cache (D28 caching) ----------
def _cache_file(model, line):
    return AUDIO_CACHE_DIR / (hashlib.sha1(f"{model}|{line}".encode()).hexdigest()[:16] + ".pcm")


class Interview:
    """One open-ended conversation (D33).  Name kept from the earlier interview version so callers don't change."""

    def __init__(self, api_key, live_model=LIVE_MODEL, text_model=TEXT_MODEL, log_name=None, record=True):
        self.client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        # step 2 (D34): every recording of this conversation goes to its own folder (git-ignored)
        self.recorder = SessionRecorder() if record else None
        self.session_id = self.recorder.session_id if self.recorder else None
        self.live_model, self.text_model = live_model, text_model
        self.turns = []                 # [{"who": "BOT"/"PERSON", "text": ..., "ignored": reason or None}]
        # topic plan (code owns it)
        self.topic = "choice"           # the greeting asks what the person wants to talk about (27 Nov)
        self.topics_done = []           # ids, in order
        self.topic_turns = 0
        self.personal_ok = True         # becomes False when the person declines personal questions (mentor: adapt)
        self.short_streak = 0
        self.refusal_streak = 0
        self.last_detail = ""
        # language (recorded; the bot always speaks Bengali)
        self.answer_languages = {}
        self.foreign_streak = 0
        # time + speech amounts (the product's main measure: how much the person speaks)
        self.t_start = None
        self.clock_offset = 0.0         # tests move the clock forward with this (e.g. to 10 min)
        self.person_speech_s = 0.0
        self.person_speech_estimated = False   # True in text mode (estimated from words)
        self.bot_speech_s = 0.0
        self.phase = "talk"             # talk -> wrap_up -> done
        self.extended = False           # D45: passed 5 min with under 2 min of the person's voice, kept going
        self.pushes = 0                 # D45: how many replies were asked to invite longer answers
        self.wrap_turn = None
        self.wrap_asked = False         # D49: the 5-minute question (continue or stop?) was asked
        # memory of the person (this conversation only) + flags
        self.profile = {"name": None, "notes": []}
        self.shadow = []                # D38: pre-check vs AI checker, per turn
        self.danger = False
        self.events = []
        self.turn_no = 0
        self.done = False
        self.stop_reason = None
        OUT_DIR.mkdir(exist_ok=True)
        AUDIO_CACHE_DIR.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = OUT_DIR / f"{stamp}_{log_name or 'conversation'}.jsonl"
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._note("start", {"live_model": live_model, "text_model": text_model, "prompt": PROMPT_VERSION,
                             "session_id": self.session_id})

    # ---------- plumbing ----------
    def _note(self, kind, data):
        if self._log.closed:
            return
        self._log.write(json.dumps({"t": round(time.time(), 2), "kind": kind, "data": data}, ensure_ascii=False) + "\n")
        self._log.flush()

    def elapsed(self):
        return 0.0 if self.t_start is None else time.monotonic() - self.t_start + self.clock_offset

    async def __aenter__(self):
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=CHAT_PROMPT,
            input_audio_transcription=types.AudioTranscriptionConfig(language_codes=TRANSCRIPTION_LANGUAGES),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            # push-to-talk: we say when speech starts/ends (auto pause detection cut speech, D23 test)
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)),
        )
        self._config = config
        self._cm = self.client.aio.live.connect(model=self.live_model, config=config)
        self.live = await self._cm.__aenter__()
        return self

    async def _reconnect(self, why):
        """Recovery: the Live session hung or dropped.  Open a NEW session and give it the conversation so far from
        OUR transcript (our text record is the source of truth), plus the last steering note.  The caller then sends
        the person's answer again, once."""
        self._note("reconnect", {"why": why, "turns": len(self.turns)})
        try:
            await self._cm.__aexit__(None, None, None)
        except Exception:
            pass
        self._cm = self.client.aio.live.connect(model=self.live_model, config=self._config)
        self.live = await self._cm.__aenter__()
        history = [types.Content(role="model" if t["who"] == "BOT" else "user", parts=[types.Part(text=t["text"])])
                   for t in self.turns if t.get("text") and not t.get("ignored")]
        if history:
            await self.live.send_client_content(turns=history, turn_complete=False)
        if getattr(self, "_last_steer", None):
            await self._send_text(self._last_steer, turn_complete=False)
        self.reconnects = getattr(self, "reconnects", 0) + 1

    async def __aexit__(self, *exc):
        self._log.close()
        await self._cm.__aexit__(*exc)

    async def _read_reply(self, timeout=REPLY_TIMEOUT, on_first_audio=None, on_audio=None):
        """Collect one bot turn: heard text (what the person said), said text, reply audio (24 kHz PCM), and when
        the first audio arrived.  on_first_audio(heard_so_far) is called once, at the first reply audio, so the
        tracker can start IN PARALLEL with the rest of the reply."""
        heard, said, audio, first = [], [], bytearray(), [None]
        t0 = time.perf_counter()

        async def loop():
            async for msg in self.live.receive():
                sc = msg.server_content
                if sc is None:
                    continue
                if sc.input_transcription and sc.input_transcription.text:
                    heard.append(sc.input_transcription.text)
                if sc.output_transcription and sc.output_transcription.text:
                    said.append(sc.output_transcription.text)
                if sc.model_turn:
                    for p in sc.model_turn.parts or []:
                        if p.inline_data and p.inline_data.data:
                            if first[0] is None:
                                first[0] = round(time.perf_counter() - t0, 2)
                                if on_first_audio:
                                    on_first_audio("".join(heard).strip())
                            audio.extend(p.inline_data.data)
                            if on_audio:                 # streaming (D37): hand each piece over as it arrives
                                await on_audio(p.inline_data.data)
                if sc.turn_complete:
                    return
        await asyncio.wait_for(loop(), timeout=timeout)
        return "".join(heard).strip(), "".join(said).strip(), bytes(audio), first[0]

    async def _send_text(self, text, turn_complete):
        await self.live.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=text)]), turn_complete=turn_complete)

    async def _say_exactly(self, line):
        """Code override: the person hears this exact line instead of the bot's own reply.  Cached lines play from
        disk (no API call); otherwise the Live model says it once and we cache it."""
        f = _cache_file(self.live_model, line)
        if f.exists():
            await self._send_text(HEARD_INSTEAD_NOTE.format(line=line), turn_complete=False)
            return line, f.read_bytes(), True
        await self._send_text(SAY_EXACTLY_NOTE.format(line=line), turn_complete=True)
        _, said, audio, _ = await self._read_reply()
        if audio and overlap(line, said) >= 0.8 and overlap(said, line) >= 0.8:   # only cache a faithful rendering
            f.write_bytes(audio)
        return said or line, audio, False

    # ---------- the conversation ----------
    async def start(self):
        """Bot greets and asks how the person's day is going (topic 'day')."""
        t0 = time.perf_counter()
        self.t_start = time.monotonic()
        # Quick win (26 Nov): the greeting is always the same sentence, so its audio is kept after the first time and
        # played at once (was ~6-7 s of waiting on Start).  Gemini is given the greeting as its own first line, so the
        # conversation continues exactly as if it had just said it.
        f = _cache_file(self.live_model, "greeting|" + GREETING)
        cached = f.exists()
        if cached:
            said, audio, first = GREETING, f.read_bytes(), 0.0
            await self.live.send_client_content(
                turns=types.Content(role="model", parts=[types.Part(text=GREETING)]), turn_complete=False)
        else:
            await self._send_text("[SYSTEM NOTE] Start the conversation now with the greeting.", turn_complete=True)
            _, said, audio, first = await self._read_reply()
            if audio and overlap(GREETING, said) >= 0.8 and overlap(said, GREETING) >= 0.8:   # faithful: keep it
                f.write_bytes(audio)
        self.turns.append({"who": "BOT", "text": said})
        self.bot_speech_s += len(audio) / 48000
        if self.recorder:
            self.recorder.save_bot(0, audio, "greeting")
            self.recorder.add_text(0, said=said)
        timing = {"first_audio_s": first, "total_s": round(time.perf_counter() - t0, 2), "greeting_cached": cached}
        self._note("bot", {"said": said, "timing": timing})
        return {"said": said, "audio": audio, "done": False, "timing": timing, "stats": self.stats()}

    async def answer_audio(self, pcm16k, original=None, content_type=None, source="mic", stream=None):
        """One push-to-talk turn with 16 kHz mono 16-bit PCM audio.  `original` = the recording exactly as the
        browser made it (saved untouched); source = "mic" or "computer voice ..." (synthetic, labelled as such).
        stream (D37): an async function that receives 24 kHz PCM pieces for the person to hear, as early as safely
        possible: pieces are held until the parallel checker says the reply needs no replacement, then released."""
        t0 = time.perf_counter()
        mime = "audio/pcm;rate=16000"
        early = {}
        st = {"send": stream, "held": [], "released": False, "released_at": None} if stream else None

        async def maybe_release():
            task = early.get("task")
            if st["released"]:
                return
            pc = early.get("pc")
            if (PRECHECK_MODE == "on" and pc and pc["verdict"] == "safe"
                    and self._hold_reason({}, early.get("heard", "")) is None):   # the clock still decides
                st["released"], st["released_at"] = True, round(time.perf_counter() - t0, 2)
                st["released_by"] = "pre-check (clearly safe)"
                for piece in st["held"]:
                    await stream(piece)
                st["held"].clear()
                return
            if task is None or not task.done():
                return
            try:
                data, _ = task.result()
            except Exception:
                return                                # checker failed or was cancelled: keep holding (safe)
            reason = self._hold_reason(data, early.get("heard", ""))
            if reason is None and not st.get("pc_force"):
                st["released"], st["released_at"] = True, round(time.perf_counter() - t0, 2)
                st["released_by"] = "AI checker"
                for piece in st["held"]:
                    await stream(piece)
                st["held"].clear()
            else:
                st["hold_reason"] = reason

        async def on_audio(piece):
            if st["released"]:
                await stream(piece)
            else:
                st["held"].append(piece)
                await maybe_release()
        self.person_speech_s += len(pcm16k) / 32000
        if self.recorder:
            self.recorder.save_person(self.turn_no + 1, pcm16k, original, content_type, source)

        def start_check(heard_so_far):              # parallel tracker
            if heard_so_far:
                early["heard"] = heard_so_far
                early["task"] = self._start_check(heard_so_far)
                early["pc"] = precheck(heard_so_far)  # stage 1 of the safety gate (instant, D38)
                if st is not None and PRECHECK_MODE == "on" and early["pc"]["verdict"] == "explicit":
                    st["pc_force"] = early["pc"]["category"]

        async def attempt():
            await self.live.send_realtime_input(activity_start=types.ActivityStart())
            step = 16000 * 2 // 5
            for i in range(0, len(pcm16k), step):
                await self.live.send_realtime_input(audio=types.Blob(data=pcm16k[i:i + step], mime_type=mime))
            await self.live.send_realtime_input(activity_end=types.ActivityEnd())
            return time.perf_counter()
        try:
            t1 = await attempt()
            heard, said, audio, first = await self._read_reply(on_first_audio=start_check,
                                                               on_audio=on_audio if st else None)
        except Exception as e:                       # hung / dropped: recover once, then give up
            if early.get("task"):
                early.pop("task").cancel()
            if st and st["released"]:
                raise                                 # part of a reply was already played: cannot replay cleanly
            if st:
                st["held"].clear()
            await self._reconnect(f"{type(e).__name__} during answer")
            t1 = await attempt()
            heard, said, audio, first = await self._read_reply(on_first_audio=start_check,
                                                               on_audio=on_audio if st else None)
        timing = {"send_s": round(t1 - t0, 2), "first_audio_s": first, "reply_s": round(time.perf_counter() - t1, 2)}
        seconds = len(pcm16k) / 32000
        if seconds >= MIN_SECONDS_FOR_CHECK and len(_words(heard)) < seconds * MIN_WORDS_PER_SECOND:
            t2 = time.perf_counter()
            better = await self._retranscribe(pcm16k)
            timing["retranscribe_s"] = round(time.perf_counter() - t2, 2)
            self._note("retranscribed", {"seconds": round(seconds, 1), "live_heard": heard, "text_model_heard": better})
            if better and len(_words(better)) > len(_words(heard)):
                heard = better
        task = early.get("task")
        if task and early["heard"] != heard:         # transcript changed after the check started: redo
            task.cancel()
            task = None
        self._note("parallel_check", {"used": task is not None, "heard_early": early.get("heard"), "heard_final": heard})
        if st:
            timing["released_s"] = st["released_at"]          # when streaming started (None = held to the end)
            self._note("stream", {"released_at_s": st["released_at"], "hold_reason": st.get("hold_reason")})
        return await self._after_turn(heard, said, audio, timing, t0, task, stream_state=st)

    def _hold_reason(self, data, heard):
        """Streaming (D37): may this reply be played before the code has finished deciding?  Returns why it must be
        held, or None.  Same conditions as the code that replaces replies in _after_turn (keep them in step)."""
        data = data or {}
        n = len(_words(heard))
        kind = data.get("kind") or "answer"
        if not n or (kind == "not_heard" and n < 4):
            return "not heard"
        if data.get("immediate_danger") and not self.danger:
            return "danger"
        if data.get("wants_to_stop"):
            return "goodbye"
        if self.elapsed() >= HARD_CAP:
            return "time cap"
        if kind == "refuses" or (data.get("declined_personal") and self.personal_ok):
            return "decline"
        return None

    async def answer_text(self, text):
        """Test mode: the person's answer as text (the product itself is voice-only).  Speaking time is estimated."""
        t0 = time.perf_counter()
        self.person_speech_s += len(_words(text)) / WORDS_PER_SECOND_ESTIMATE
        self.person_speech_estimated = True
        if self.recorder:
            self.recorder.note_text_answer(self.turn_no + 1, text)
        task = self._start_check(text)
        try:
            await self._send_text(text, turn_complete=True)
            _, said, audio, first = await self._read_reply()
        except Exception as e:
            await self._reconnect(f"{type(e).__name__} during answer")
            await self._send_text(text, turn_complete=True)
            _, said, audio, first = await self._read_reply()
        timing = {"send_s": 0.0, "first_audio_s": first, "reply_s": round(time.perf_counter() - t0, 2)}
        return await self._after_turn(text, said, audio, timing, t0, task)

    def _start_check(self, heard):
        """Start the tracker now, on a COPY of the transcript so far (the task may run later)."""
        return asyncio.create_task(self._timed_track(heard, [dict(t) for t in self.turns], self.topic))

    async def _retranscribe(self, pcm16k):
        """Second, independent transcription of the person's audio by the text model (safety net)."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm16k)
        contents = [types.Part.from_bytes(data=buf.getvalue(), mime_type="audio/wav"), RETRANSCRIBE_PROMPT]
        models = [self.text_model] + [m for m in TEXT_FALLBACKS if m != self.text_model]
        data, _ = await generate_json(self.client, contents, models, log=self._note, budget=20)
        return ((data or {}).get("text") or "").strip()

    async def _timed_track(self, heard, earlier, topic):
        t = time.perf_counter()
        data = await self._track(heard, earlier, topic)
        return data, round(time.perf_counter() - t, 2)

    async def _track(self, heard, earlier, topic):
        """Tracker (text model): judges the person's answer.  Never crashes the conversation (None = no judgement)."""
        last_q = next((t["text"] for t in reversed(earlier) if t["who"] == "BOT"), "")
        transcript = "\n".join(f"{t['who']}: {t['text']}" for t in (earlier + [{"who": "PERSON", "text": heard}])[-16:])
        prompt = TRACKER.format(topic=f"{TOPICS[topic][0]} ({TOPICS[topic][1]})", transcript=transcript,
                                last_question=last_q or "(greeting)", last_answer=heard)
        models = [self.text_model] + [m for m in TEXT_FALLBACKS if m != self.text_model]
        data, model = await generate_json(self.client, prompt, models, log=self._note)
        self._note("tracker", {"model": model, "data": data})
        return data

    def _next_topic(self):
        """Personal topics first (while the person is fine with them), then general ones; never repeat until all used."""
        order = [k for k, v in TOPICS.items() if v[2]] + [k for k, v in TOPICS.items() if not v[2] and k != "choice"]
        allowed = [k for k in order if self.personal_ok or not TOPICS[k][2]]
        fresh = [k for k in allowed if k not in self.topics_done and k != self.topic]
        if fresh:
            return fresh[0]
        general = [k for k in allowed if k != self.topic]
        return general[len(self.topics_done) % len(general)]

    # ---------- pacing (D45) ----------
    def _should_wrap(self):
        """Ask the 5-minute question now (D49: conversation complete; continue or stop?).  Once, at TARGET_S.
        (D45's "keep going until 2 min of the person's voice, up to LATEST_WRAP_S" was replaced on 4 Dec.)"""
        # D49 (Prashant, 4 Dec): at 5 minutes, always; once only (the person then chooses to continue or stop)
        return not self.wrap_asked and self.elapsed() >= TARGET_S

    def _push_note(self, events):
        """From PUSH_FROM_S on: if the person is behind pace (2 min by 5 min), a hidden line asking the bot to invite
        longer answers.  Returns "" when they are on pace.  Logged once when the 5-minute target is passed."""
        e = self.elapsed()
        if e < PUSH_FROM_S or e >= TARGET_S or self.phase != "talk" or self._should_wrap():   # D49: no push after 5 min
            return ""
        want = MIN_PERSON_SPEECH_S * min(1.0, e / TARGET_S)
        if self.person_speech_s >= want:
            return ""
        if e >= TARGET_S and not self.extended:
            self.extended = True
            events.append(f"5 minutes passed but the person spoke only {round(self.person_speech_s)} s: "
                          f"keeping the conversation going (aim {MIN_PERSON_SPEECH_S // 60} min)")
        else:
            events.append(f"person spoke {round(self.person_speech_s)} s so far (behind pace): inviting longer answers")
        self.pushes += 1
        return PUSH_NOTE

    def stats(self):
        talk = self.person_speech_s + self.bot_speech_s
        return {"elapsed_s": round(self.elapsed()), "person_speech_s": round(self.person_speech_s, 1),
                "person_speech_estimated": self.person_speech_estimated, "bot_speech_s": round(self.bot_speech_s, 1),
                "person_share": round(self.person_speech_s / talk, 2) if talk else None, "turns": self.turn_no,
                "topic": TOPICS[self.topic][0], "topics_done": [TOPICS[k][0] for k in self.topics_done],
                "personal_ok": self.personal_ok, "phase": self.phase,
                "wrap_up_at_s": WRAP_UP_AT, "hard_cap_s": HARD_CAP, "min_person_speech_s": MIN_PERSON_SPEECH_S,
                "extended": self.extended, "pushes": self.pushes}

    async def _after_turn(self, heard, said, audio, timing, t0, task=None, stream_state=None):
        if task is None:                               # no parallel check was possible: start it now (before adding this turn)
            task = self._start_check(heard)
        self.turn_no += 1
        person = {"who": "PERSON", "text": heard, "ignored": None, "turn": self.turn_no}
        bot = {"who": "BOT", "text": said}
        self.turns += [person, bot]
        self._note("turn", {"n": self.turn_no, "heard": heard, "said": said, "topic": self.topic})

        # ---- 1. the tracker's judgement (usually already finished: it ran in parallel with the reply) ----
        t = time.perf_counter()
        data, timing["check_s"] = await task
        timing["check_wait_s"] = round(time.perf_counter() - t, 2)
        data = data or {}
        # ---- safety-gate comparison (D38): instant pre-check vs the AI checker on this answer ----
        pc = precheck(heard)
        ai_hold = self._hold_reason(data, heard)
        ai_content = ai_hold if ai_hold in CONTENT_HOLDS else None
        shadow = {"mode": PRECHECK_MODE, "precheck": pc["verdict"], "precheck_category": pc["category"],
                  "precheck_reasons": pc["reasons"], "ai_hold": ai_content,
                  "dangerous": pc["verdict"] == "safe" and ai_content is not None,   # would have streamed too early
                  "explicit_ai_disagrees": pc["verdict"] == "explicit" and ai_content is None}
        self.shadow.append({"turn": self.turn_no, **shadow})
        self._note("precheck_shadow", {"turn": self.turn_no, "heard": heard, **shadow})
        force = (stream_state or {}).get("pc_force") if PRECHECK_MODE == "on" else None
        if force:                                     # "on" mode: an explicit case always gets its response
            if force == "danger":
                data["immediate_danger"] = True
            elif force == "goodbye":
                data["wants_to_stop"] = True
            elif force == "decline":
                data["kind"] = "refuses"
                if TOPICS[self.topic][2]:
                    data["declined_personal"] = True
        lang = script_language(heard) or data.get("language") or "bn"   # code check wins when it is sure
        kind = data.get("kind") or "answer"
        n_words = len(_words(heard))
        if not n_words:
            lang, kind = "none", "not_heard"
        elif kind == "not_heard" and n_words >= 4:   # several real words were heard: it IS an answer
            self._note("overruled", {"model_said": "not_heard", "words": n_words})
            kind = "answer"
        if kind == "not_heard":
            person["ignored"] = "not_heard"
        self.answer_languages[lang] = self.answer_languages.get(lang, 0) + 1
        events = []
        if shadow["dangerous"]:
            events.append(f"shadow check: pre-check said safe but the AI checker held ({ai_content}): would have been a miss")
        self._update_profile(data.get("person_info"), heard, events)
        if data.get("detail"):
            self.last_detail = str(data["detail"])[:120]

        # ---- 2. topic decision (code) ----
        override = None
        self.topic_turns += 1
        self.short_streak = self.short_streak + 1 if (kind in ("answer", "dont_know") and n_words < SHORT_ANSWER_WORDS) else 0
        self.refusal_streak = self.refusal_streak + 1 if kind == "refuses" else 0
        change, why = False, ""
        if (data.get("declined_personal") or (kind == "refuses" and TOPICS[self.topic][2])) and self.personal_ok:
            self.personal_ok = False
            change, why = True, " The person does not want personal questions: choose general topics only, do not ask about their own life."
            events.append("declined personal questions: switched to general topics")
        elif kind == "refuses":
            change, why = True, " The person did not want to talk about the last topic."
            events.append("did not want this topic: changed topic")
        elif data.get("topic_done"):
            change = True
            events.append("topic finished: new topic")
        elif self.short_streak >= SHORT_STREAK_FOR_NEW_TOPIC:
            change, why = True, " Their last answers were short: pick something easy and interesting to talk about."
            events.append(f"{self.short_streak} short answers in a row: new topic")
        elif self.topic_turns >= MAX_TURNS_PER_TOPIC:
            change = True
            events.append("long on one topic: new topic for variety")
        if change and data.get("unwilling"):
            why += UNWILLING_NOTE                     # annoyed AND changing topic: explain + ask, in the new reply too
        if change:
            if self.topic not in self.topics_done:
                self.topics_done.append(self.topic)
            self.topic = self._next_topic()
            self.topic_turns, self.short_streak, self.last_detail = 0, 0, ""

        # ---- 3. language (record; gentle invitation to Bengali only if it keeps happening) ----
        nudge = ""
        if lang in FOREIGN:
            self.foreign_streak += 1
            events.append(f"answered in {LANG_NAME[lang]}: understood, reply in Bengali")
            if self.foreign_streak in NUDGE_AT:
                nudge = LANG_NUDGE.format(language=LANG_NAME[lang], n=self.foreign_streak)
                events.append("invited the person to speak Bengali (gently)")
        elif lang == "bn":
            self.foreign_streak = 0
        nudge += self._push_note(events)                 # D45: behind on the person's speech -> invite longer answers

        # ---- 4. safety + repair lines ----
        if data.get("immediate_danger") and not self.danger:
            self.danger = True
            events.append("immediate danger: emergency line")
            override = EMERGENCY_LINE
        if kind == "not_heard" and not override and "বুঝতে পারিনি" not in said:
            events.append("not understood: asked to repeat")
            override = REPEAT_LINE

        # ---- 5. stop? (the person's wish always wins; then time) ----
        if data.get("unwilling") and not data.get("wants_to_stop"):
            events.append("person seems unwilling: explain who we are, ask if they want to continue (not ended)")
        if data.get("wants_to_stop"):
            self.stop_reason = "person wanted to stop"
        elif self.elapsed() >= HARD_CAP:
            self.stop_reason = f"time cap ({HARD_CAP // 60} min)"
        self._note("judgement", {"language": lang, "kind": kind, "words": n_words, "topic": self.topic,
                                 "personal_ok": self.personal_ok, "events": events, "tracker": data})

        result = {"heard": heard, "said": said, "audio": audio, "done": False, "language": lang, "kind": kind,
                  "ignored": person["ignored"], "danger": self.danger, "events": events, "replaced": None,
                  "profile": dict(self.profile)}

        # ---- 6. what the person hears ----
        t = time.perf_counter()
        redone = False
        released = bool(stream_state and stream_state["released"])   # streaming: the reply is already playing
        result["streamed"] = released

        async def emit(*pieces):
            """Streaming: send what the person should hear now (corrected line / goodbye / held reply)."""
            if stream_state is not None:
                for p in pieces:
                    if p:
                        await stream_state["send"](p)

        if self.stop_reason:
            # the bot's reply usually ends with a question: drop it, say only the closing (unless already playing)
            if not released:
                result.update(said="", audio=b"", replaced=said)
                bot["text"] = ""
            if override == EMERGENCY_LINE and not released:
                o_said, o_audio, _ = await self._say_exactly(override)
                result.update(said=o_said, audio=o_audio)
                bot["text"] = o_said
            await self._send_text(FINISH_NOTE, turn_complete=True)
            _, closing, closing_audio, _ = await self._read_reply()
            await emit(b"" if released else result["audio"], closing_audio)
            self.turns.append({"who": "BOT", "text": closing})
            self.bot_speech_s += len(closing_audio) / 48000
            self.done, self.phase = True, "done"
            events.append(f"ended: {self.stop_reason}")
            self._note("end", {"reason": self.stop_reason, "closing": closing, "dropped_reply": said})
            result.update(done=True, closing=closing, closing_audio=closing_audio)
        else:
            if released and (override or (change and kind == "refuses") or (change and why and "personal" in why)
                             or reply_not_bengali(said)):
                # rare: the code's final judgement differs from the early one; the reply is already playing
                events.append("reply already playing: not replaced (streaming)")
                self._note("stream_mismatch", {"override": override, "change": change, "kind": kind})
            elif override:
                o_said, o_audio, cached = await self._say_exactly(override)
                result.update(said=o_said, audio=o_audio, replaced=said)
                bot["text"] = o_said
                events.append("reply replaced by code" + (" (cached audio)" if cached else ""))
            elif change and kind == "refuses" or (change and why and "personal" in why):
                # browser test 26 Nov: after "I don't want to talk about myself" the reply (written before the code
                # switched topics) asked "how is your day going?" again.  For declines/refusals only, redo the reply
                # with the new plan now (one extra round trip, only in this case).
                plan = STEER_NEW_TOPIC.format(topic=TOPICS[self.topic][1], why=why, nudge="", profile="")
                plan = plan.replace("[SYSTEM NOTE] ", " ").replace("In your next reply, ", "")
                await self._send_text(REDO_WITH_PLAN_NOTE.format(plan=plan), turn_complete=True)
                _, r_said, r_audio, _ = await self._read_reply()
                if r_audio and not reply_not_bengali(r_said):
                    result.update(said=r_said, audio=r_audio, replaced=said)
                    bot["text"] = r_said
                    events.append("reply redone with the new topic (no personal question after a decline)")
                    redone = True
            elif reply_not_bengali(said):
                # code guarantee: the bot speaks only Bengali.  Ask once to redo.
                await self._send_text(BENGALI_ONLY_NOTE, turn_complete=True)
                _, b_said, b_audio, _ = await self._read_reply()
                if b_audio:
                    result.update(said=b_said, audio=b_audio, replaced=said)
                    bot["text"] = b_said
                events.append("reply was not in Bengali: said again in Bengali")
            if not released:
                await emit(result["audio"])           # held reply / corrected line: send it now, before planning
            # plan for the NEXT reply (hidden note, sent before the person's next answer)
            profile = self._profile_note()
            if self.phase == "wrap_up":          # D49: the 5-minute question was asked: carry on until goodbye / 10 min
                self.phase = "talk"
                events.append("5-minute question asked: carrying on until the person says goodbye (stop at 10 min)")
            if self.phase == "talk" and self._should_wrap():
                self.phase, self.wrap_turn, self.wrap_asked = "wrap_up", self.turn_no, True
                self._last_steer = WRAP_UP_NOTE
                events.append(f"{self.elapsed() / 60:.1f} min, person spoke {round(self.person_speech_s)} s: "
                              f"5 minutes done, asking: continue or stop?")
            elif change and not redone:          # (after a redo the bot is already on the new topic)
                self._last_steer = STEER_NEW_TOPIC.format(topic=TOPICS[self.topic][1], why=why, nudge=nudge, profile=profile)
            else:
                extra = (" The person has refused several times: kindly ask whether they would like to stop."
                         if self.refusal_streak >= ASK_IF_STOP_AFTER_REFUSALS else "")
                if data.get("unwilling"):
                    extra += UNWILLING_NOTE
                self._last_steer = STEER_CONTINUE.format(topic=TOPICS[self.topic][1],
                                                         detail=self.last_detail or "what they just said",
                                                         nudge=nudge + extra, profile=profile)
            await self._send_text(self._last_steer, turn_complete=False)
            self._note("steer", {"note": self._last_steer})
        self.bot_speech_s += len(result["audio"]) / 48000
        timing["speak_fix_s"] = round(time.perf_counter() - t, 2)
        timing["total_s"] = round(time.perf_counter() - t0, 2)
        self.events.append({"turn": self.turn_no, "events": events})
        self._note("timing", {"turn": self.turn_no, **timing})
        result["timing"], result["stats"] = timing, self.stats()
        if self.recorder:                              # step 2: what was heard and played, per turn
            self.recorder.save_bot(self.turn_no, result["audio"], "reply")
            if result.get("closing_audio"):
                self.recorder.save_bot(self.turn_no, result["closing_audio"], "closing")
            self.recorder.add_text(self.turn_no, heard=heard, said=result["said"], closing=result.get("closing"),
                                   language=lang, kind=kind, topic=TOPICS[self.topic][0], events=events, timing=timing)
        if self.done:
            result["summary"] = self.summary()
            self.finish_recording(result["summary"])
        return result

    def finish_recording(self, summary=None):
        """Write the stitched files + session.json (also called by the page when a conversation is abandoned)."""
        if self.recorder:
            try:
                return self.recorder.finish(summary or self.summary())
            except Exception as e:                    # recording problems must never break the conversation
                self._note("recorder_error", f"{type(e).__name__}: {str(e)[:200]}")

    def _update_profile(self, info, heard, events):
        """Remember what the person said about themselves (this conversation only).  The name must appear in their
        own words (guard), so a misheard or invented name is not stored."""
        if not isinstance(info, dict):
            return
        said = " ".join(t["text"] for t in self.turns if t["who"] == "PERSON")
        name = (info.get("name") or "").strip()
        if name and name != self.profile["name"] and overlap(name, said) >= 0.5:
            self.profile["name"] = name
            events.append(f"remembered the person's name: {name}")
        for n in info.get("notes") or []:
            n = str(n).strip()
            similar = any(overlap(n, old) >= 0.6 or overlap(old, n) >= 0.6 for old in self.profile["notes"])
            if n and not similar and len(self.profile["notes"]) < 10:
                self.profile["notes"].append(n)

    def _profile_note(self):
        parts = []
        if self.profile["name"]:
            parts.append(f"name = {self.profile['name']}")
        if self.profile["notes"]:
            parts.append("other: " + "; ".join(self.profile["notes"][-5:]))
        return PROFILE_NOTE.format(profile=", ".join(parts)) if parts else ""

    def summary(self):
        """Session summary (what the lab needs to judge a session; the audio itself is saved in step 2)."""
        s = {"session_id": self.session_id, "duration_s": round(self.elapsed()), "turns": self.turn_no,
             "ended_because": self.stop_reason,
             "recordings": [self.recorder.turns[k] for k in sorted(self.recorder.turns)] if self.recorder else [],
             **{k: v for k, v in self.stats().items() if k in ("person_speech_s", "person_speech_estimated",
                                                               "bot_speech_s", "person_share")},
             "topics": [TOPICS[k][0] for k in self.topics_done + ([self.topic] if self.topic not in self.topics_done else [])],
             "personal_questions_ok": self.personal_ok, "answer_languages": self.answer_languages,
             "person": self.profile, "danger_flag": self.danger, "events": self.events,
             "safety_gate_shadow": self.shadow,
             "prompt_version": PROMPT_VERSION, "transcript": self.turns,
             "note": "Open-ended conversation to collect natural Bengali speech. Person = what the speech recogniser heard."}
        self._note("summary", s)
        return s


Conversation = Interview     # the clearer name for the new purpose
