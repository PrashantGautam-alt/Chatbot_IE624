"""
Session recorder (D34, amended 26 Nov: ONE audio file per conversation, only the person's voice).

    interview/out/sessions/<session_id>/          (git-ignored: recordings never go to GitHub)
        person_16k.wav     everything the person said, in order, joined with 0.5 s pauses; 16 kHz mono 16-bit WAV
                           (the standard input for speech models)
        session.json       text only: where each answer starts/ends inside person_16k.wav, what was heard, language,
                           source (mic / computer voice), timing, plus the session summary

        conversation_24k.wav   (D44, Sir 3 Dec) the WHOLE conversation, person + bot, 24 kHz mono 16-bit WAV
                           (the bot's own rate; the person's 16 kHz voice is resampled up)

Prashant (26 Nov): "I want one file, only what the user is speaking" -> no per-turn clips; person_16k.wav is still
exactly that.  Sir (3 Dec) added the second file with the complete interaction (D44):
  * hands-free: built from the live streams.  A clock starts at the first sound; every mic piece goes on a person
    track at the moment it arrived (a real gap, e.g. mute, is filled with silence); every bot piece goes on a bot track
    right after the previous one, the way the page queues playback.  When the person interrupts, the bot's turn is cut
    where the page says playback stopped.
  * push-to-talk: the conversation really is one turn after another, so the turns are joined in order with 0.4 s gaps.
  The two tracks are mixed by ffmpeg (already needed by the page).
Computer-voice turns are still labelled in session.json so synthetic speech is never mistaken for a real person.
"""
import json, re, secrets, subprocess, time, wave
from pathlib import Path

SESSIONS_DIR = Path(__file__).resolve().parent / "out" / "sessions"
AUDIO_FILE = "person_16k.wav"
GAP_SECONDS = 0.5                     # pause between answers so words from different turns do not run together
CONVO_FILE = "conversation_24k.wav"
CONVO_RATE = 24000
TURN_GAP = 0.4                        # push-to-talk: pause between turns in the conversation file
JITTER_S = 0.25                       # hands-free: a mic gap longer than this is real (mute, reconnect), not network jitter
SAFE_NAME = re.compile(r"^[a-z0-9_]+\.(wav|json)$")
SAFE_ID = re.compile(r"^[a-f0-9]{12}$")


def write_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)


def place(track, at_s, pcm, rate):
    """Put `pcm` into `track` (bytearray of 16-bit samples) starting at `at_s` seconds, padding with silence."""
    i = int(at_s * rate) * 2
    if len(track) < i:
        track.extend(b"\x00" * (i - len(track)))
    track[i:i + len(pcm)] = pcm                   # overwrites, or grows the track at the end


def mix_to_wav(path, person16k, bot24k, tmp_dir):
    """person (16 kHz) + bot (24 kHz) -> one 24 kHz mono WAV.  Plain sum (normalize=0): the voices rarely overlap."""
    inputs = []
    if person16k:
        write_wav(tmp_dir / "_person_track.wav", person16k, 16000)
        inputs.append(tmp_dir / "_person_track.wav")
    if bot24k:
        write_wav(tmp_dir / "_bot_track.wav", bot24k, CONVO_RATE)
        inputs.append(tmp_dir / "_bot_track.wav")
    if not inputs:
        return False
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for f in inputs:
        cmd += ["-i", str(f)]
    if len(inputs) == 2:
        cmd += ["-filter_complex", f"[0:a]aresample={CONVO_RATE}[p];[p][1:a]amix=inputs=2:duration=longest:normalize=0"]
    cmd += ["-ar", str(CONVO_RATE), "-ac", "1", "-c:a", "pcm_s16le", str(path)]
    try:
        subprocess.run(cmd, capture_output=True, check=True, timeout=60)
    finally:
        for f in inputs:
            f.unlink(missing_ok=True)
    return True


class SessionRecorder:
    def __init__(self, root=SESSIONS_DIR):
        self.session_id = secrets.token_hex(6)            # anonymous: no name, no date in the id
        self.dir = Path(root) / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.turns = {}                                   # turn number -> metadata (text only)
        self._person = []                                 # (turn, pcm16k) in the order spoken
        # whole conversation (D44)
        self._order = []                                  # push-to-talk: ("bot", pcm24k) / ("person", pcm16k) in order
        self._t0 = None                                   # hands-free: clock start (first sound), monotonic seconds
        self._mic = bytearray()                           # hands-free: person track, 16 kHz, from the live mic stream
        self._bot = []                                    # hands-free: [turn_id, at_s, pcm24k] in the order sent
        self._bot_end = 0.0                               # where the page's playback queue ends (seconds)
        self._cut = {}                                    # turn_id -> (seconds heard or None, clock time of the cut)
        self.finished = False
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")

    def _turn(self, n):
        return self.turns.setdefault(n, {"turn": n})

    def save_person(self, n, pcm16k, original=None, content_type=None, source="mic"):
        """Keep the answer (16 kHz PCM) for the one session file; `original` is no longer stored separately."""
        self._turn(n).update(person_seconds=round(len(pcm16k) / 32000, 2), source=source)
        self._person.append((n, pcm16k))
        self._order.append(("person", pcm16k))

    def note_text_answer(self, n, text):
        """Test mode: the answer was typed, so there is no audio."""
        self._turn(n).update(source="text (test mode, no audio)", typed=text)

    def save_bot(self, n, pcm24k, label="reply"):
        """Push-to-talk: the bot's reply (24 kHz), only for the whole-conversation file (D44)."""
        if pcm24k:
            self._order.append(("bot", pcm24k))

    # ---------- hands-free: live streams (D44) ----------
    def _now(self):
        if self._t0 is None:
            self._t0 = time.monotonic()
        return time.monotonic() - self._t0

    def live_mic(self, pcm16k):
        """A piece of the live mic stream (16 kHz).  Placed right after the previous piece, unless there was a real
        gap (mute / reconnect): then silence fills it up to the moment this piece started."""
        now = self._now()
        start = now - len(pcm16k) / 32000
        have = len(self._mic) / 32000
        if start - have > JITTER_S:
            self._mic.extend(b"\x00\x00" * int((start - have) * 16000))
        self._mic.extend(pcm16k)

    def live_bot(self, turn_id, pcm24k):
        """A piece of the bot's voice sent to the page (24 kHz).  The page plays pieces back to back, so this one
        starts now or when the previous one ends, whichever is later.  Pieces of a stopped turn are not played."""
        if not pcm24k or turn_id in self._cut:
            return
        at = max(self._now(), self._bot_end)
        self._bot.append([turn_id, at, pcm24k])
        self._bot_end = at + len(pcm24k) / 48000

    def live_cut(self, turn_id, played_ms=None):
        """The page stopped this bot turn (the person interrupted); played_ms = how much the person heard."""
        heard = played_ms / 1000 if isinstance(played_ms, (int, float)) and played_ms >= 0 else None
        old = self._cut.get(turn_id)
        if old is None:
            now = self._now()
            self._cut[turn_id] = (heard, now)
            self._bot_end = min(self._bot_end, now)       # the page empties its playback queue
        elif old[0] is None and heard is not None:
            self._cut[turn_id] = (heard, old[1])          # a later message told us how much was heard

    def _bot_track(self):
        """The bot track for hands-free: every piece at its place, interrupted turns cut where playback stopped."""
        first = {}
        for tid, at, _ in self._bot:
            first.setdefault(tid, at)
        track = bytearray()
        for tid, at, pcm in self._bot:
            if tid in self._cut:
                heard, cut_at = self._cut[tid]
                stop = first[tid] + heard if heard is not None else cut_at
                keep = int(max(0.0, stop - at) * CONVO_RATE) * 2
                pcm = pcm[:keep]
            if pcm:
                place(track, at, pcm, CONVO_RATE)
        return bytes(track)

    def _sequential(self):
        """Push-to-talk: bot and person turns one after another, TURN_GAP apart."""
        person, bot, pos = bytearray(), bytearray(), 0.0
        for who, pcm in self._order:
            if who == "bot":
                place(bot, pos, pcm, CONVO_RATE)
                pos += len(pcm) / 48000 + TURN_GAP
            else:
                place(person, pos, pcm, 16000)
                pos += len(pcm) / 32000 + TURN_GAP
        return bytes(person), bytes(bot)

    def _write_conversation(self):
        if self._t0 is not None:                          # hands-free: live streams
            person, bot = bytes(self._mic), self._bot_track()
            how = "live timeline (hands-free): real pauses and interruptions kept"
        else:
            person, bot = self._sequential()
            how = f"turns in order (push-to-talk), {TURN_GAP} s apart"
        if mix_to_wav(self.dir / CONVO_FILE, person, bot, self.dir):
            return how
        return None

    def add_text(self, n, **fields):
        self._turn(n).update(fields)

    def finish(self, summary):
        """Write person_16k.wav + session.json.  Safe to call more than once (the last call wins)."""
        files, pcm, pos = {}, bytearray(), 0.0
        for n, p in self._person:
            if pcm:
                pcm += b"\x00\x00" * int(GAP_SECONDS * 16000)
                pos += GAP_SECONDS
            start = pos
            pcm += p
            pos += len(p) / 32000
            self._turn(n).update(start_s=round(start, 2), end_s=round(pos, 2))   # where this answer sits in the file
        if pcm:
            write_wav(self.dir / AUDIO_FILE, bytes(pcm), 16000)
            files["person"] = AUDIO_FILE
        convo_how, convo_error = None, None
        try:
            convo_how = self._write_conversation()
        except Exception as e:                            # never lose person_16k.wav / session.json over this file
            convo_error = f"{type(e).__name__}: {str(e)[:200]}"
        if convo_how:
            files["conversation"] = CONVO_FILE
        meta = {"session_id": self.session_id, "started": self.started, "folder": str(self.dir), "files": files,
                "audio_format": "16 kHz mono 16-bit WAV, person only, answers joined with 0.5 s pauses",
                "conversation_format": (f"24 kHz mono 16-bit WAV, person + bot, {convo_how}" if convo_how
                                        else f"not written ({convo_error or 'no audio'})"),
                "turns": [self.turns[k] for k in sorted(self.turns)],
                "real_speech_seconds": round(sum(t.get("person_seconds", 0) for t in self.turns.values()
                                                 if t.get("source") == "mic"), 1),
                "computer_voice_turns": sum(1 for t in self.turns.values() if str(t.get("source", "")).startswith("computer")),
                "summary": summary}
        (self.dir / "session.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        self.finished = True
        return meta
