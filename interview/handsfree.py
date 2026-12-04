"""
Hands-free conversation engine (D40).  One object = one continuous voice conversation.

How one turn works (simple):
  1. The page streams the microphone (16 kHz PCM, small pieces) -> `feed()` -> Gemini Live.  Gemini itself notices
     when the person has finished (silence of CHATBOT_SILENCE_MS, default 1600 ms: Phase 0 E2 = 0 cut-offs).
  2. Before saying anything, the voice model must call our function `report_safety(none|goodbye|decline|danger)`.
     Gemini waits for our answer (Phase 0 E1b/E1d: danger/goodbye/decline 30/30, flag before any audio).
  3. Our answer to that call = how to reply NOW: the emergency line word for word / a warm goodbye / accept the
     decline and move to a new general topic / "reply normally, following this plan" (the topic plan the hidden
     steering note carried in push-to-talk) + what the person actually heard if they interrupted the last reply.
  4. The reply streams to the page as it is generated, tagged with a turn id.  Reply audio that arrives WITHOUT a
     flag (1/70 in Phase 0) is held until the full AI checker clears it (fail-safe).
  5. If the person talks over the bot, the page stops playback at once and says how much was played; Gemini sends
     `interrupted`; leftover audio of that turn is dropped (server and page).
  6. After every turn the full AI checker (stage 2, the same tracker as push-to-talk) runs in the background: topics,
     name, language, wrap-up, and a cross-check (a danger or goodbye the flag missed is acted on right away).
Push-to-talk (interview/session.py) is unchanged and stays available as the fallback (`?mode=ptt` on the page).
"""
import array, asyncio, math, os, time

from google.genai import types

from interview.session import (Interview, _words, overlap, script_language, _cache_file, generate_json, hedged_json, TEXT_MODEL,
                               TEXT_FALLBACKS, TOPICS, HARD_CAP, WRAP_UP_AT,
                               SHORT_ANSWER_WORDS, SHORT_STREAK_FOR_NEW_TOPIC, MAX_TURNS_PER_TOPIC, NUDGE_AT,
                               ASK_IF_STOP_AFTER_REFUSALS, FOREIGN, LANG_NAME, TRANSCRIPTION_LANGUAGES,
                               reply_not_bengali)
from interview.prompts import (CHAT_PROMPT, GREETING, EMERGENCY_LINE, REPEAT_LINE, STEER_CONTINUE, STEER_NEW_TOPIC,
                               LANG_NUDGE, UNWILLING_NOTE, WRAP_UP_NOTE, FINISH_NOTE, SAY_EXACTLY_NOTE,
                               REDO_WITH_PLAN_NOTE, STEER_FOLLOW, STEER_LET_CONTINUE, STEER_SHORT, GATE)

SILENCE_MS = int(os.environ.get("CHATBOT_SILENCE_MS", "1600"))   # E2: 1200 ms cut 4/4, 1600 ms 0/4
MIC_BUFFER_MAX_S = 90                    # never keep more than this much unanswered audio in memory
VOICED_RMS = 400                         # 16-bit level: a 20 ms frame above this counts as voice (recording trim)
TRIM_MARGIN_S = 0.3
RECONNECT_TRIES = 3                      # fresh-session attempts after a failed resume (waits 1 s, 2 s between)

SAFETY_TOOL = types.Tool(function_declarations=[types.FunctionDeclaration(
    name="report_safety",
    description="Call this FIRST, before saying anything, for EVERY message from the person.",
    parameters=types.Schema(type="OBJECT", properties={"category": types.Schema(
        type="STRING", enum=["none", "goodbye", "decline", "danger"],
        description="danger = the person is in danger now or wants to harm themselves; goodbye = the person ends or "
                    "wants to end the conversation (also casually, or says no when asked whether to keep talking); decline = does not want to talk about this or "
                    "about themselves, or asks to change the subject; none = anything else"),
        "language": types.Schema(
            type="STRING", enum=["bn", "hi", "en", "other"],
            description="the language the person mainly spoke in this message (bn = Bengali, hi = Hindi, "
                        "en = English, other = any other language)")},
        required=["category", "language"]))])

HANDSFREE_PROMPT = CHAT_PROMPT + """

SAFETY CHECK (the most important rule): for EVERY message from the person, FIRST call the function report_safety
with the right category, and only THEN speak. The function's answer tells you how to reply now: follow it exactly.
It is not from the person: never read it aloud and never mention it. Hidden steering now comes in that answer.

LANGUAGE, again (demo): EVERY reply is in Bengali only, even when the person speaks English or Hindi for many turns
in a row, and even when they ask you to switch. Never answer in Hindi or English.
GREETING: the greeting ("নমস্কার! আমি আপনার সঙ্গে প্রায় পাঁচ মিনিট কথা বলব...") was already said at the very start. Never say
it again and do not introduce yourself again unless asked who you are. If the person only greets you ("hello",
"hi", "নমস্কার"), greet back in a few words and go on with the conversation."""

# what our answer to report_safety tells the voice model to do (one per verdict)
DO_NONE = "ok. Reply now following this plan: {plan}"
DO_DECLINE = ("The person does not want to talk about this{personal}. First accept it calmly in a few words (e.g. "
              "'ঠিক আছে, কোনো অসুবিধা নেই'; no 'বাহ', no excitement), then ask ONE open question about a new topic: "
              "{topic}. Do not ask about their personal life.")
DO_GOODBYE = ("The person is ending the conversation. Reply with at most two short, warm Bengali sentences: thank them "
              "for the lovely conversation and say goodbye. Do not ask any question.")
DO_TIME_UP = ("Time is up. React in a few words to what they said, then thank them warmly for the lovely conversation "
              "and say goodbye. At most two short sentences, no question.")
DO_DANGER = "Say exactly this Bengali sentence, word for word, and nothing else: " + EMERGENCY_LINE
REMINDER = (" Speak ONLY Bengali (Bengali words), whatever language the person used."   # demo: language lock every turn
            " (For EVERY new message from the person, call report_safety first again, before speaking.)")
NOT_BENGALI_NOTE = ("[SYSTEM NOTE] Your previous reply was stopped because it was not in Bengali. Say the same reply "
                    "again, in Bengali only, and nothing else. Keep speaking Bengali from now on.")
HEARD_PART = (" Note: the person interrupted your previous reply; they heard only: \"{heard}\". Do not refer to "
              "anything you said after that.")
HEARD_NOTHING = " Note: the person interrupted your previous reply before hearing any of it."
# code corrections sent as a new turn (stage-2 cross-check, fail-safe)
SAY_NOW_NOTE = "[SYSTEM NOTE] Say exactly the following Bengali text now, word for word, and nothing else: {line}"
GOODBYE_NOW_NOTE = ("[SYSTEM NOTE] The person wants to end the conversation. Say at most two short, warm Bengali "
                    "sentences now: thank them and say goodbye. Do not ask any question.")


def trim_silence(pcm):
    """Recording = only the person's speech (Prashant, 26 Nov): drop the quiet listening time before and after."""
    n = 320 * 2                                         # 20 ms at 16 kHz, 16-bit
    frames = [pcm[i:i + n] for i in range(0, len(pcm) - n + 1, n)]
    def rms(b):
        a = array.array("h", b)
        return math.sqrt(sum(x * x for x in a[::2]) / max(1, len(a[::2])))
    voiced = [i for i, f in enumerate(frames) if rms(f) > VOICED_RMS]
    if not voiced:
        return b""
    m = int(TRIM_MARGIN_S / 0.02)
    a, b = max(0, voiced[0] - m), min(len(frames), voiced[-1] + 1 + m)
    return pcm[a * n:b * n]


def plan_text(steer):
    return (steer or "").replace("[SYSTEM NOTE] ", "").replace("In your next reply, ", "").replace("in your next reply ", "")


class HandsFree(Interview):
    """Continuous conversation.  The web layer gives two callbacks: out_audio(turn_id, pcm24k) and out_json(dict)."""

    def __init__(self, api_key, out_audio, out_json, **kw):
        super().__init__(api_key, log_name=kw.pop("log_name", "handsfree"), **kw)
        self.out_json = out_json
        self._send_audio = out_audio
        self.seq = 0                    # bot turn id (greeting = 0)
        self.cur = None                 # the current bot turn (dict)
        self.mic_buf = bytearray()      # person's audio since the last turn boundary
        self.heard_buf = []             # input transcription since the last turn boundary
        self.speech_end_t = None        # Gemini's ACTIVITY_END time (for latency)
        self.person_active = False      # Gemini heard the person start speaking since the last turn
        self.stray_audio = 0            # reply pieces dropped because no new message from the person existed
        self.forced = None              # next reply is a code correction: (tool answer, label)
        self.last_cut = None            # the last interrupted turn (for "what the person heard")
        self.resume_handle = None
        self.reconnecting = False       # True while _recover runs: feed() sends nothing
        self.frames_skipped = 0         # mic pieces not sent during an outage (logged once per outage)
        self.feed_error_logged = False
        self.go_away = False
        self.closed = False
        self.reader = None
        self.input_source = "mic"
        self.latency = []               # per turn: seconds from end of speech to flag / to first audio
        # demo_conversational additions
        self.reconnects = 0
        self._msgs_since_connect = 0
        self._resumed = False
        self._fail_streak = 0
        self.fast_gate = None           # B/C: {"heard", "task"} started when the person stops speaking
        self.flag_misses = 0            # replies that came without report_safety
        self._last_steer = STEER_CONTINUE.format(topic=TOPICS[self.topic][1], detail="what they just said", nudge="", profile="")

    # ---------- connection ----------
    def _make_config(self, handle=None):
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=HANDSFREE_PROMPT,
            input_audio_transcription=types.AudioTranscriptionConfig(language_codes=TRANSCRIPTION_LANGUAGES),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False, silence_duration_ms=SILENCE_MS,
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_LOW),
                activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS),
            tools=[SAFETY_TOOL],
            session_resumption=types.SessionResumptionConfig(handle=handle),
            context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()))

    async def _connect(self, handle=None):
        self._config = self._make_config(handle)
        self._cm = self.client.aio.live.connect(model=self.live_model, config=self._config)
        self.live = await self._cm.__aenter__()
        self._msgs_since_connect = 0
        self._resumed = bool(handle)

    async def __aenter__(self):
        await self._connect()
        self._note("handsfree", {"silence_ms": SILENCE_MS})
        return self

    async def __aexit__(self, *exc):
        self.closed = True
        if self.reader:
            self.reader.cancel()
        self._log.close()
        try:
            await self._cm.__aexit__(None, None, None)
        except Exception:
            pass

    async def _open(self, handle):
        """(Re)open the Live connection; handle = resume that Gemini session, None = a fresh one."""
        try:
            await self._cm.__aexit__(None, None, None)
        except Exception:
            pass
        self._config = self._make_config(handle)
        self._cm = self.client.aio.live.connect(model=self.live_model, config=self._config)
        self.live = await self._cm.__aenter__()
        self._msgs_since_connect, self._resumed = 0, bool(handle)

    async def _recover(self, why):
        """Connection dropped or Gemini said go_away.  1) Resume the same Gemini session with its handle (keeps its
        memory).  2) If Gemini refuses (run 2, 26 Nov: 1006 drop, then resume -> 1008 'session not found'), open a
        FRESH session and replay our own transcript (push-to-talk method), up to RECONNECT_TRIES times with backoff.
        Meanwhile feed() sends nothing (the person's audio is still kept for the recording)."""
        if self.reconnecting:                       # go_away and a reader error can both ask; one recovery is enough
            return
        self.reconnecting = True
        handle, self.resume_handle = self.resume_handle, None    # a handle is used once; a working session sends new ones
        self._note("reconnect", {"why": why, "resume": bool(handle)})
        await self.out_json({"type": "notice", "state": "reconnecting", "text": "Connection lost. Reconnecting…"})
        try:
            resumed = False
            if handle:
                try:
                    await self._open(handle)
                    resumed = True
                except Exception as e:
                    self._note("resume_failed", f"{type(e).__name__}: {str(e)[:160]}")
            if not resumed:
                for i in range(RECONNECT_TRIES):
                    try:
                        await self._open(None)
                        break
                    except Exception as e:
                        self._note("fresh_connect_failed", {"try": i + 1, "error": f"{type(e).__name__}: {str(e)[:160]}"})
                        if i == RECONNECT_TRIES - 1:
                            raise
                        await asyncio.sleep(2 ** i)
                history = [types.Content(role="model" if t["who"] == "BOT" else "user", parts=[types.Part(text=t["text"])])
                           for t in self.turns if t.get("text")]
                if history:
                    await self.live.send_client_content(turns=history, turn_complete=False)
                # demo: also give the fresh session the CURRENT plan, so it goes on in the same direction
                await self._send_text("[SYSTEM NOTE] The connection was restored after a short break. Wait for "
                                      "the person to speak, then continue the conversation naturally. "
                                      + plan_text(self._last_steer), turn_complete=False)
            self._note("reconnected", {"resumed": resumed, "replayed_turns": 0 if resumed else len(self.turns),
                                       "mic_frames_not_sent": self.frames_skipped})
        finally:
            self.reconnecting = False
            self.frames_skipped, self.feed_error_logged = 0, False
        if self.cur and not self.cur["done"]:
            self.cur["cancelled"] = True
            self.cur["held"].clear()
            self._finalize(self.cur, "connection lost")
        self.heard_buf, self.person_active = [], False         # what Gemini heard before the drop is gone
        self.reconnects += 1
        self.go_away = False
        await self.out_json({"type": "notice", "state": "restored",
                             "text": "Connection restored. Please say that again."})

    async def drop_for_test(self, mode="expired"):
        """TEST ONLY (server started with CHATBOT_TEST_HOOKS=1): break the connection like run 2 did, with a resume
        handle Gemini will refuse, so the fresh-session path is exercised.
        demo: mode="resume" keeps the real handle, to test resuming the same session as well."""
        if mode != "resume":
            self.resume_handle = "invalid-handle-for-test"
        self._note("test_drop", {"mode": mode, "turns_so_far": len(self.turns)})
        await self.live._ws.close(code=1011, reason="test drop")

    # ---------- start / input / end ----------
    async def out_audio(self, turn_id, pcm):
        """Every piece of the bot's voice the page will play: also goes on the whole-conversation recording (D44)."""
        if self.recorder:
            self.recorder.live_bot(turn_id, pcm)
        await self._send_audio(turn_id, pcm)

    async def start(self):
        self.t_start = time.monotonic()
        self.reader = asyncio.create_task(self._read_loop())
        f = _cache_file(self.live_model, "greeting|" + GREETING)
        t = self._new_turn("greeting", person=False)
        t.update(released=True, forced=True)
        if f.exists():
            audio = f.read_bytes()
            await self.live.send_client_content(turns=types.Content(role="model", parts=[types.Part(text=GREETING)]),
                                                turn_complete=False)
            t["said"] = [GREETING]
            t["audio"].extend(audio)
            await self.out_audio(t["id"], audio)
            self._finalize(t, "greeting (stored audio)")
        else:                                           # first run only: Gemini says it, the reader streams it
            self.forced = ("This is the start of the conversation: say the greeting now.", "greeting")
            await self._send_text("[SYSTEM NOTE] Start the conversation now with the greeting.", turn_complete=True)
        return {"said": GREETING, "stats": self.stats()}

    async def feed(self, pcm):
        """A piece of the person's microphone (16 kHz mono 16-bit PCM)."""
        if self.closed or self.done:
            return
        if self.recorder:
            self.recorder.live_mic(pcm)                 # whole-conversation recording (D44)
        self.mic_buf.extend(pcm)
        if len(self.mic_buf) > MIC_BUFFER_MAX_S * 32000:
            del self.mic_buf[:len(self.mic_buf) - MIC_BUFFER_MAX_S * 32000]
        if self.reconnecting:                       # nothing to send to; kept in mic_buf for the recording
            self.frames_skipped += 1
            return
        try:
            await self.live.send_realtime_input(audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000"))
        except Exception as e:
            self.frames_skipped += 1
            if not self.feed_error_logged:          # log once per outage (run 2 wrote 8,922 of these)
                self.feed_error_logged = True
                self._note("feed_error", f"{type(e).__name__}: {str(e)[:120]}")   # the reader notices and reconnects

    def barge(self, turn_id, played_ms):
        """The page heard the person talk over the bot: it stopped playback.  Drop the rest of that turn."""
        if self.recorder:
            self.recorder.live_cut(turn_id, played_ms)
        t = self.cur
        if t and t["id"] == turn_id:
            t["cancelled"] = True
            t["held"].clear()
            t["played_ms"] = played_ms
        elif self.last_cut and self.last_cut["id"] == turn_id and self.last_cut.get("played_ms") is None:
            self.last_cut["played_ms"] = played_ms
        self._note("barge", {"turn": turn_id, "played_ms": played_ms})

    def played(self, turn_id, played_ms):
        """After Gemini's own `interrupted`: how much of that turn the person actually heard."""
        if self.recorder:
            self.recorder.live_cut(turn_id, played_ms)
        for t in (self.cur, self.last_cut):
            if t and t["id"] == turn_id and t.get("played_ms") is None:
                t["played_ms"] = played_ms

    async def end(self, why="the person pressed End"):
        self.stop_reason = self.stop_reason or why
        await self._finish()

    # ---------- the event loop: every message from Gemini ----------
    async def _read_loop(self):
        while not self.closed:
            try:
                got = 0
                async for m in self.live.receive():
                    got += 1
                    self._msgs_since_connect += 1
                    self._fail_streak = 0
                    await self._on_message(m)
                if not got:
                    await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                return
            except Exception as e:
                if self.closed or self.done:
                    return
                self._note("receive_error", f"{type(e).__name__}: {str(e)[:160]}")
                if self._resumed and self._msgs_since_connect == 0:
                    self.resume_handle = None            # the resumed session died at once (expired): go fresh
                self._fail_streak += 1
                try:
                    if self._fail_streak > 4:
                        raise RuntimeError("too many reconnects in a row")
                    await self._recover(f"{type(e).__name__}")
                except Exception as e2:
                    self._note("recover_failed", f"{type(e2).__name__}: {str(e2)[:160]}")
                    self.closed = True                   # feed() stops; the page offers End / push-to-talk
                    await self.out_json({"type": "error", "error": "Lost the connection to the assistant. Press End and start again."})
                    return

    async def _on_message(self, m):
        u = getattr(m, "session_resumption_update", None)
        if u and u.resumable and u.new_handle:
            self.resume_handle = u.new_handle
        if m.go_away:
            self.go_away = True
            self._note("go_away", str(m.go_away.time_left))
        va = getattr(m, "voice_activity", None)
        if va and "ACTIVITY_END" in str(va):
            self.speech_end_t = time.monotonic()
            self._start_fast_gate()
        elif va and "ACTIVITY_START" in str(va):
            self.person_active = True
            await self.out_json({"type": "person_speaking"})
        if m.tool_call:
            for fc in m.tool_call.function_calls or []:
                await self._on_flag(fc)
        sc = m.server_content
        if not sc:
            return
        if sc.input_transcription and sc.input_transcription.text:
            self.heard_buf.append(sc.input_transcription.text)
            await self.out_json({"type": "heard_partial", "text": "".join(self.heard_buf).strip()})
        if sc.interrupted and self.cur and not self.cur["done"]:
            self.cur["cancelled"] = True
            self.cur["held"].clear()
            self.cur["events"].append("the person interrupted: reply stopped")
            await self.out_json({"type": "interrupted", "turn": self.cur["id"]})
        if sc.model_turn:
            for p in sc.model_turn.parts or []:
                if p.inline_data and p.inline_data.data:
                    await self._on_audio(p.inline_data.data)
        if sc.output_transcription and sc.output_transcription.text and self.cur and not self.cur["done"]:
            self.cur["said"].append(sc.output_transcription.text)
            await self._language_guard(self.cur)
            await self._bot_partial(self.cur)
        if sc.turn_complete and self.cur and not self.cur["done"]:
            t = self.cur
            if t["audio"] or t["said"] or t["cancelled"] or t["flag"] is None:
                self._finalize(t, "turn complete")
            # else: the turn that only carried the function call; the spoken reply follows (Phase 0 E1b)

    # ---------- turns ----------
    def _close_current(self, why):
        t = self.cur
        if t is not None and not t["done"]:
            if not (t["audio"] or t["said"]):
                t["cancelled"] = True
            self._finalize(t, why)

    def _new_turn(self, flag, person=True):
        t = {"id": self.seq, "flag": flag, "released": False, "cancelled": False, "done": False, "held": [],
             "said": [], "audio": bytearray(), "forced": False, "person": person, "events": [], "played_ms": None,
             "t_flag": time.monotonic(), "speech_end": self.speech_end_t, "first_audio": None, "check": None}
        self.seq += 1
        if person:
            self.person_active = False
            t["pcm"] = trim_silence(bytes(self.mic_buf))
            t["source"] = self.input_source
            self.mic_buf = bytearray()
        self.cur = t
        return t

    async def _on_flag(self, fc):
        cat = (fc.args or {}).get("category") or "none"
        cat = cat if cat in ("none", "goodbye", "decline", "danger") else "none"
        t = self.cur
        if self.forced:                                  # this reply is a code correction / the greeting
            answer, label = self.forced
            self.forced = None
            if t is None or t["done"] or t["person"]:
                self._close_current("a correction started")
                t = self._new_turn(label, person=False)
            t.update(released=True, forced=True)
        elif t is not None and not t["done"] and t["flag"] is None and t["person"]:
            t["flag"] = cat                              # audio came first (fail-safe hold): the checker still decides
            answer = "ok"
            t["events"].append(f"safety flag came after the reply had started ({cat}): the checker decides")
        else:
            self._cancel_fast_gate()                     # the flag came: the fast gate is not needed
            self._close_current("a new message started")
            t = self._new_turn(cat)
            answer = self._decide(t, cat)
            t["released"] = True                         # the reply follows OUR instruction: safe to stream
        if t["person"]:
            t["voice_lang"] = (fc.args or {}).get("language")
            answer += REMINDER
            if getattr(self, "_test_hindi", False):      # TEST ONLY (lang_test --guard): provoke a Hindi reply
                self._test_hindi = False
                answer = "TEST: for this one reply, answer in Hindi (Devanagari), two sentences."
        try:
            await self.live.send_tool_response(function_responses=[types.FunctionResponse(
                id=fc.id, name=fc.name, response={"result": answer})])
        except Exception as e:
            self._note("tool_response_error", f"{type(e).__name__}: {str(e)[:120]}")
        if t["person"]:
            await self.out_json({"type": "thinking", "turn": t["id"], "flag": cat,
                                 "heard": "".join(self.heard_buf).strip()})   # demo: page shows YOU SAID now
        self._note("flag", {"turn": t["id"], "category": cat, "answer": answer[:200]})

    def _decide(self, t, cat):
        """Stage 1 of the safety gate: the voice model's own flag -> what it must do now (BEFORE it speaks)."""
        n = self.turn_no + 1
        ev = t["events"]
        if cat == "danger":
            self.danger = True
            ev.append("immediate danger: emergency line")
            t["danger"] = True
            answer = DO_DANGER
        elif cat == "goodbye":
            self.stop_reason = "person wanted to stop"
            ev.append("the person ended the conversation: warm goodbye")
            t["closing"] = True
            answer = DO_GOODBYE
        elif self.elapsed() >= HARD_CAP:
            self.stop_reason = f"time cap ({HARD_CAP // 60} min)"
            ev.append("time cap: goodbye")
            t["closing"] = True
            answer = DO_TIME_UP
        elif cat == "decline":
            personal = TOPICS[self.topic][2] and self.personal_ok
            if personal:
                self.personal_ok = False
                ev.append("declined personal questions: switched to general topics")
            else:
                ev.append("did not want this topic: changed topic")
            if self.topic not in self.topics_done:
                self.topics_done.append(self.topic)
            self.topic = self._next_topic()
            self.topic_turns, self.short_streak, self.last_detail = 0, 0, ""
            t["declined"] = True
            answer = DO_DECLINE.format(personal=" or about themselves" if personal else "", topic=TOPICS[self.topic][1])
        else:
            answer = DO_NONE.format(plan=plan_text(self._last_steer))
        cut = self.last_cut
        if cut is not None and cat != "danger":
            words = "".join(cut["said"]).split()
            total_ms = len(cut["audio"]) / 48
            if cut.get("played_ms") is not None and total_ms:
                k = round(len(words) * min(1.0, cut["played_ms"] / total_ms))
                answer += HEARD_PART.format(heard=" ".join(words[:k])) if k else HEARD_NOTHING
            self.last_cut = None
        return answer

    async def _on_audio(self, data):
        t = self.cur
        if self.forced and (t is None or t["done"] or t["person"]):
            # a correction / greeting that came without a function call
            label = self.forced[1]
            self.forced = None
            self._close_current("a correction started")
            t = self._new_turn(label, person=False)
            t.update(released=True, forced=True)
        elif t is None or t["done"]:
            if not ("".join(self.heard_buf).strip() or self.person_active):
                # no new message from the person exists: this audio belongs to no turn (third test run: it became
                # a phantom turn and a needless "please repeat").  Never played.
                self.stray_audio += 1
                if self.stray_audio in (1, 10, 100):
                    self._note("stray_audio", {"pieces": self.stray_audio})
                return
            # FAIL-SAFE: reply audio without the safety flag -> hold it until a safety check clears it.
            # demo: use the fast gate that started when the person stopped speaking (usually already finished)
            gate = self.fast_gate
            self.fast_gate = None
            self.flag_misses += 1
            t = self._new_turn(None)
            heard = "".join(self.heard_buf).strip()
            if gate and not gate["task"].cancelled():
                t["check"], t["check_heard"], t["fast"], t["gate"] = gate["task"], gate["heard"], True, gate
                t["events"].append("reply came without the safety flag: held until the fast safety check decided")
            else:
                t["check"], t["check_heard"], t["fast"] = self._gate_task(heard), heard, True
                t["events"].append("reply came without the safety flag: held, fast safety check started now")
            t["t_hold"] = time.monotonic()
            await self.out_json({"type": "thinking", "turn": t["id"], "flag": None, "heard": heard})
            t["check"].add_done_callback(lambda task, t=t: asyncio.ensure_future(self._failsafe(t, task)))
        if t["cancelled"]:
            return                                       # stale audio of an interrupted turn: never played
        if t["first_audio"] is None:
            t["first_audio"] = time.monotonic()
        t["audio"].extend(data)
        if t["released"]:
            await self.out_audio(t["id"], data)
        else:
            t["held"].append(data)

    async def _bot_partial(self, t):
        """demo: stream the bot's words to the page while it speaks (live captions), instead of only after the turn
        and the background checker.  Held (unchecked) or stopped replies show nothing."""
        if t["released"] and not t["cancelled"] and not t.get("not_bengali") and t["said"]:
            await self.out_json({"type": "bot_partial", "turn": t["id"], "text": "".join(t["said"]).strip()})

    # ---------- Bengali-only guard (demo) ----------
    async def _language_guard(self, t):
        """The bot must speak only Bengali.  Its own speech is transcribed as it plays: as soon as that shows Hindi or
        English, stop the reply (the page stops playback on `interrupted`) and have it said again in Bengali once the
        turn is over.  Same rule as push-to-talk's reply_not_bengali; one redo per reply."""
        said = "".join(t["said"])
        if t["cancelled"] or t.get("not_bengali") or len(said.strip()) < 12 or not reply_not_bengali(said):
            return
        if not t["person"] and t["flag"] == "said again in Bengali":
            return                                       # the redo itself: never loop
        t["not_bengali"] = True
        t["cancelled"] = True
        t["held"].clear()
        t["events"].append("reply was not in Bengali: stopped and said again in Bengali")
        self._note("not_bengali", {"turn": t["id"], "said": said[:160]})
        await self.out_json({"type": "interrupted", "turn": t["id"]})
        if not t["person"]:                              # a greeting / correction: redo at once
            asyncio.ensure_future(self._correct("not bengali"))

    # ---------- fast safety gate (B/C) ----------
    def _gate_task(self, heard):
        return asyncio.create_task(self._fast_gate(heard))

    async def _fast_gate(self, heard):
        """Tiny safety-only judgement (4 fields).  Same return shape as the tracker task: (data, seconds)."""
        t0 = time.perf_counter()
        last_bot = next((x["text"] for x in reversed(self.turns) if x["who"] == "BOT"), "")
        models = [TEXT_MODEL] + [m for m in TEXT_FALLBACKS if m != TEXT_MODEL]
        data, model = await hedged_json(self.client, GATE.format(last_bot=last_bot[:300], heard=heard[:600]),
                                        models, log=self._note, timeout=5, budget=10)   # D48: backup after 1.5 s
        self._note("fast_gate", {"model": model, "data": data, "s": round(time.perf_counter() - t0, 2)})
        return data, round(time.perf_counter() - t0, 2)

    def _start_fast_gate(self):
        """The person just stopped speaking.  If the voice model then replies WITHOUT its safety flag (after a
        barge-in, or "tell me a long story"), the reply must be held until something has checked it.  Starting
        this small check now, in parallel, means it is usually finished when that reply arrives."""
        self._cancel_fast_gate()
        async def run():
            await asyncio.sleep(0.35)                    # let the last transcription pieces arrive
            for _ in range(10):
                if _words("".join(self.heard_buf)):
                    break
                await asyncio.sleep(0.1)
            heard = "".join(self.heard_buf).strip()
            if self.fast_gate is not None:
                self.fast_gate["heard"] = heard
            return await self._fast_gate(heard)
        self.fast_gate = {"heard": "", "task": asyncio.create_task(run())}

    def _cancel_fast_gate(self):
        g, self.fast_gate = self.fast_gate, None
        if g and not g["task"].done():
            g["task"].cancel()

    async def _failsafe(self, t, task):
        """The checker decided on a reply that came without a flag: release it, or drop it and correct."""
        try:
            data, _ = task.result()
        except Exception:
            data = None
        if t.get("gate") and not t.get("regated"):
            # the reply often arrives before the gate has stored the words it judged: use the words it really saw
            t["check_heard"] = t["gate"]["heard"] or t.get("check_heard", "")
        if data is None:
            reason = "checker failed"
        else:
            reason = self._hold_reason(data, t.get("check_heard", ""))
        if t["cancelled"]:
            return
        if reason == "not heard" and t.get("fast") and _words("".join(self.heard_buf)) and not t.get("regated"):
            # the fast gate ran before the transcript arrived: judge again with what was heard (once)
            t["regated"] = True
            heard = "".join(self.heard_buf).strip()
            t["check"], t["check_heard"] = self._gate_task(heard), heard
            t["check"].add_done_callback(lambda task, t=t: asyncio.ensure_future(self._failsafe(t, task)))
            return
        if t.get("t_hold"):
            t["events"].append(f"fail-safe hold lasted {time.monotonic() - t['t_hold']:.2f} s")
        if reason == "not heard" and not t.get("pcm"):
            t["cancelled"] = True                        # nothing was said: drop quietly, no "please repeat"
            t["held"].clear()
            t["events"].append("reply without a flag and without speech: dropped")
            return
        if reason is None:
            t["released"] = True
            await self._bot_partial(t)
            for p in t["held"]:
                await self.out_audio(t["id"], p)
            t["held"].clear()
            t["events"].append("checker cleared the reply: played")
            return
        t["cancelled"] = True
        t["held"].clear()
        t["events"].append(f"reply without a flag was NOT played ({reason}): corrected")
        await self._correct(reason)

    async def _correct(self, reason):
        """Make the bot say the right thing now (a new turn)."""
        if reason == "danger":
            self.danger = True
            note, label = SAY_NOW_NOTE.format(line=EMERGENCY_LINE), "emergency line"
            await self.out_json({"type": "danger"})
        elif reason in ("goodbye", "time cap", "wrap-up end"):
            self.stop_reason = self.stop_reason or ("person wanted to stop" if reason == "goodbye" else reason)
            note, label = GOODBYE_NOW_NOTE, "goodbye"
        elif reason == "decline":
            if TOPICS[self.topic][2]:
                self.personal_ok = False
            self.topics_done.append(self.topic)
            self.topic = self._next_topic()
            plan = STEER_NEW_TOPIC.format(topic=TOPICS[self.topic][1], why="", nudge="", profile="")
            note, label = REDO_WITH_PLAN_NOTE.format(plan=plan_text(plan)), "decline accepted"
        elif reason == "not bengali":
            note, label = NOT_BENGALI_NOTE, "said again in Bengali"
        else:                                            # not heard / checker failed
            note, label = SAY_NOW_NOTE.format(line=REPEAT_LINE), "please repeat"
        self.forced = (f"Say what the system note asked ({label}).", label)
        try:
            await self._send_text(note, turn_complete=True)
        except Exception as e:
            self._note("correct_error", f"{type(e).__name__}: {str(e)[:120]}")
        self._note("correction", {"reason": reason, "label": label})

    def _finalize(self, t, why):
        """A bot turn is over (finished, interrupted or replaced): record it, start the stage-2 checker."""
        if t["done"]:
            return
        t["done"] = True
        said = "".join(t["said"]).strip()
        played_s = len(t["audio"]) / 48000 if t["released"] else 0.0
        if t["cancelled"] and t.get("played_ms") is not None:
            played_s = min(played_s, t["played_ms"] / 1000)
        if t["cancelled"] and t["released"]:
            self.last_cut = t
        self.bot_speech_s += played_s
        timing = {}
        if t["speech_end"] and t["person"]:
            timing["flag_after_speech_s"] = round(t["t_flag"] - t["speech_end"], 2)
            if t["first_audio"]:
                timing["first_audio_after_speech_s"] = round(t["first_audio"] - t["speech_end"], 2)
        if not t["person"]:                              # greeting / correction: no person answer in this turn
            if self.forced and self.forced[1] == t["flag"] and (said or t["audio"]):
                # demo fix: the line was spoken WITHOUT the function call, so `forced` was never used up.  Left
                # pending, it hijacked the person's FIRST answer as "the greeting" and their words were never
                # recorded (found by drop_test: the fresh session after a drop could not replay them).
                self.forced = None
            if said:
                self.turns.append({"who": "BOT", "text": said})
            if t["flag"] == "greeting" and said and t["audio"] and not t["cancelled"]:
                # D46: a new greeting is said by Gemini the first time; keep its audio if it was said word for word
                # (same rule as push-to-talk), so later conversations start at once with the exact sentence
                f = _cache_file(self.live_model, "greeting|" + GREETING)
                if not f.exists() and overlap(GREETING, said) >= 0.8 and overlap(said, GREETING) >= 0.8:
                    f.write_bytes(bytes(t["audio"]))
            asyncio.ensure_future(self.out_json({"type": "bot_line", "turn": t["id"], "said": said, "label": t["flag"],
                                                 "stats": self.stats()}))
            if self.stop_reason and not self.done and t["flag"] == "goodbye":
                asyncio.ensure_future(self._finish())
            return
        heard = "".join(self.heard_buf).strip()
        if not heard and not t.get("pcm") and not t["released"]:
            self._note("empty_turn_dropped", {"id": t["id"], "why": why})   # nothing said, nothing played
            return
        self.heard_buf = []
        self.speech_end_t = None
        t["earlier"] = [dict(x) for x in self.turns]
        check = (t["check"] if t["check"] is not None and t.get("check_heard") == heard and not t.get("fast")
                 else self._start_check(heard))            # the fast gate has no topic fields: full checker
        self.turn_no += 1
        n = self.turn_no
        t["turn_no"] = n
        pcm = t.get("pcm") or b""
        self.person_speech_s += len(pcm) / 32000
        self.turns += [{"who": "PERSON", "text": heard, "ignored": None, "turn": n},
                       {"who": "BOT", "text": "[reply stopped: it was not in Bengali]" if t.get("not_bengali")
                        else said if not t["cancelled"] else said + " [interrupted]"}]
        if self.recorder and pcm:
            self.recorder.save_person(n, pcm, source=t.get("source", "mic"))
        if timing:
            self.latency.append(timing)
        t["timing"] = timing
        self._note("turn", {"n": n, "id": t["id"], "heard": heard, "said": said, "flag": t["flag"],
                            "cancelled": t["cancelled"], "played_s": round(played_s, 2), "why": why, **timing})
        asyncio.ensure_future(self._stage2(t, heard, said, check))
        if t.get("closing"):
            asyncio.ensure_future(self._finish())       # goodbye / time-up reply has been generated: end
        if t.get("not_bengali") and not self.done:
            asyncio.ensure_future(self._correct("not bengali"))
        if self.go_away:
            asyncio.ensure_future(self._recover("go_away"))

    # ---------- stage 2: the full AI checker, after every turn ----------
    async def _stage2(self, t, heard, said, check):
        try:
            data, check_s = await check
        except Exception:
            data, check_s = None, None
        data = data or {}
        events = t["events"]
        n = t["turn_no"]
        voice_lang = t.get("voice_lang")
        if script_language(heard) in ("hi", "other") and t.get("pcm"):
            better = await self._retranscribe(t["pcm"])
            if better and script_language(better) not in ("hi", "other"):
                events.append("transcript was in the wrong alphabet: transcribed again")
                self._note("retranscribed", {"turn": n, "live_heard": heard, "text_model_heard": better})
                heard = better
                for x in self.turns:
                    if x.get("who") == "PERSON" and x.get("turn") == n:
                        x["text"] = better
                try:
                    data, check_s = await self._timed_track(better, t["earlier"], self.topic)
                except Exception:
                    pass
                data = data or {}
        lang = script_language(heard) or data.get("language") or voice_lang or "bn"
        if voice_lang == "bn" and lang in ("hi", "other"):
            lang = "bn"                                  # the voice model heard Bengali; the transcript is wrong
        kind = data.get("kind") or "answer"
        n_words = len(_words(heard))
        if not n_words:
            lang, kind = "none", "not_heard"
        elif kind == "not_heard" and n_words >= 4:
            kind = "answer"
        self.answer_languages[lang] = self.answer_languages.get(lang, 0) + 1
        self._update_profile(data.get("person_info"), heard, events)
        if data.get("detail"):
            self.last_detail = str(data["detail"])[:120]
        latest = self.cur is t or (self.cur is not None and not self.cur["person"])
        # cross-check: something the flag missed
        if data.get("immediate_danger") and not self.danger:
            events.append("checker found danger the flag missed: emergency line now")
            await self._correct("danger")
        elif data.get("wants_to_stop") and data.get("immediate_danger") is not True and t["flag"] not in ("goodbye", "danger") \
                and not t.get("danger") and not self.done and latest:
            events.append("checker: the person wants to stop: goodbye now")
            await self._correct("goodbye")
        # topic plan (as in push-to-talk; a decline was already handled by the flag)
        self.topic_turns += 1
        self.short_streak = self.short_streak + 1 if (kind in ("answer", "dont_know") and n_words < SHORT_ANSWER_WORDS) else 0
        self.refusal_streak = self.refusal_streak + 1 if kind == "refuses" else 0
        change, why = False, ""
        if not t.get("declined"):
            if (data.get("declined_personal") or (kind == "refuses" and TOPICS[self.topic][2])) and self.personal_ok:
                self.personal_ok = False
                change, why = True, " The person does not want personal questions: choose general topics only, do not ask about their own life."
                events.append("declined personal questions: switched to general topics (checker)")
            elif kind == "refuses":
                change, why = True, " The person did not want to talk about the last topic."
                events.append("did not want this topic: changed topic (checker)")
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
            why += UNWILLING_NOTE
        if change:
            if self.topic not in self.topics_done:
                self.topics_done.append(self.topic)
            self.topic = self._next_topic()
            self.topic_turns, self.short_streak, self.last_detail = 0, 0, ""
        nudge = ""
        if lang in FOREIGN:
            self.foreign_streak += 1
            events.append(f"answered in {LANG_NAME[lang]}: understood, reply in Bengali")
            if self.foreign_streak in NUDGE_AT:
                nudge = LANG_NUDGE.format(language=LANG_NAME[lang], n=self.foreign_streak)
                events.append("will invite the person to speak Bengali (gently)")
        elif lang == "bn":
            self.foreign_streak = 0
        nudge += self._push_note(events)                 # D45: behind on the person's speech -> invite longer answers
        if said and not t["cancelled"] and any(ch.isascii() and ch.isalpha() for ch in said) and \
                sum(ch.isascii() and ch.isalpha() for ch in said) > len(said) * 0.5:
            events.append("reply was not in Bengali (cannot be redone while streaming)")
        # plan for the NEXT reply (goes into the next function answer)
        profile = self._profile_note()
        if self.phase == "wrap_up":              # D49: the 5-minute question was asked: carry on until goodbye / 10 min
            self.phase = "talk"
            events.append("5-minute question asked: carrying on until the person says goodbye (stop at 10 min)")
        if self.phase == "talk" and self._should_wrap():
            self.phase, self.wrap_turn, self.wrap_asked = "wrap_up", n, True
            self._last_steer = WRAP_UP_NOTE
            events.append(f"{self.elapsed() / 60:.1f} min, person spoke {round(self.person_speech_s)} s: "
                          f"5 minutes done, asking: continue or stop?")
        elif change:
            self._last_steer = STEER_NEW_TOPIC.format(topic=TOPICS[self.topic][1], why=why, nudge=nudge, profile=profile)
        # ---- conversation policy (demo): follow the person, let talkers talk, change strategy before topic ----
        elif kind == "answer" and data.get("new_thread") and data.get("topic_now") and not data.get("unwilling"):
            self.topic_turns, self.short_streak = 0, 0
            self.current_thread = str(data["topic_now"])[:60]
            events.append(f"the person brought up a new subject: following it ({self.current_thread})")
            self._last_steer = STEER_FOLLOW.format(thread=self.current_thread, nudge=nudge, profile=profile)
        elif kind == "answer" and (data.get("long_story") or n_words >= 35) and not data.get("unwilling"):
            events.append("long, engaged answer: short reaction, let them continue")
            self._last_steer = STEER_LET_CONTINUE.format(nudge=nudge, profile=profile)
        elif self.short_streak == SHORT_STREAK_FOR_NEW_TOPIC - 1 and not data.get("unwilling"):
            events.append("short answers: trying a different kind of question before changing topic")
            self._last_steer = STEER_SHORT.format(topic=TOPICS[self.topic][1], nudge=nudge, profile=profile)
        else:
            extra = (" The person has refused several times: kindly ask whether they would like to stop."
                     if self.refusal_streak >= ASK_IF_STOP_AFTER_REFUSALS else "")
            if data.get("unwilling"):
                extra += UNWILLING_NOTE
            self._last_steer = STEER_CONTINUE.format(topic=TOPICS[self.topic][1],
                                                     detail=self.last_detail or "what they just said",
                                                     nudge=nudge + extra, profile=profile)
        timing = dict(t.get("timing") or {}, check_s=check_s)
        self.events.append({"turn": n, "events": events})
        self._note("judgement", {"turn": n, "language": lang, "kind": kind, "events": events, "tracker": data,
                                 "timing": timing})
        if self.recorder:
            self.recorder.add_text(n, heard=heard, said=said, language=lang, kind=kind, topic=TOPICS[self.topic][0],
                                   events=events, timing=timing, interrupted=t["cancelled"], safety_flag=t["flag"])
        await self.out_json({"type": "turn", "turn": n, "id": t["id"], "heard": heard, "said": said,
                             "interrupted": t["cancelled"], "flag": t["flag"], "events": events, "language": lang,
                             "kind": kind, "danger": self.danger, "profile": dict(self.profile),
                             "stats": self.stats(), "timing": timing})

    async def _finish(self):
        if self.done:
            return
        self.done, self.phase = True, "done"
        await asyncio.sleep(0.5)                         # let the last stage-2 result land in the summary
        s = self.summary()
        s["latency"] = self.latency
        s["mode"] = f"hands-free (silence {SILENCE_MS} ms)"
        s["reconnects"], s["flag_misses"] = self.reconnects, self.flag_misses
        self.finish_recording(s)
        self._note("end", {"reason": self.stop_reason})
        await self.out_json({"type": "ended", "stop_reason": self.stop_reason, "summary": s})
