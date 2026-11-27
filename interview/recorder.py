"""
Session recorder (D34, amended 26 Nov: ONE audio file per conversation, only the person's voice).

    interview/out/sessions/<session_id>/          (git-ignored: recordings never go to GitHub)
        person_16k.wav     everything the person said, in order, joined with 0.5 s pauses; 16 kHz mono 16-bit WAV
                           (the standard input for speech models)
        session.json       text only: where each answer starts/ends inside person_16k.wav, what was heard, language,
                           source (mic / computer voice), timing, plus the session summary

Prashant (26 Nov): "I want one file, only what the user is speaking" -> no per-turn clips, no bot audio, no
whole-conversation file.  Computer-voice turns are still labelled in session.json so synthetic speech is never
mistaken for a real person.
"""
import json, re, secrets, time, wave
from pathlib import Path

SESSIONS_DIR = Path(__file__).resolve().parent / "out" / "sessions"
AUDIO_FILE = "person_16k.wav"
GAP_SECONDS = 0.5                     # pause between answers so words from different turns do not run together
SAFE_NAME = re.compile(r"^[a-z0-9_]+\.(wav|json)$")
SAFE_ID = re.compile(r"^[a-f0-9]{12}$")


def write_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)


class SessionRecorder:
    def __init__(self, root=SESSIONS_DIR):
        self.session_id = secrets.token_hex(6)            # anonymous: no name, no date in the id
        self.dir = Path(root) / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.turns = {}                                   # turn number -> metadata (text only)
        self._person = []                                 # (turn, pcm16k) in the order spoken
        self.finished = False
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")

    def _turn(self, n):
        return self.turns.setdefault(n, {"turn": n})

    def save_person(self, n, pcm16k, original=None, content_type=None, source="mic"):
        """Keep the answer (16 kHz PCM) for the one session file; `original` is no longer stored separately."""
        self._turn(n).update(person_seconds=round(len(pcm16k) / 32000, 2), source=source)
        self._person.append((n, pcm16k))

    def note_text_answer(self, n, text):
        """Test mode: the answer was typed, so there is no audio."""
        self._turn(n).update(source="text (test mode, no audio)", typed=text)

    def save_bot(self, n, pcm24k, label="reply"):
        """The bot's voice is not recorded (Prashant: only what the person says)."""
        return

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
        meta = {"session_id": self.session_id, "started": self.started, "folder": str(self.dir), "files": files,
                "audio_format": "16 kHz mono 16-bit WAV, person only, answers joined with 0.5 s pauses",
                "turns": [self.turns[k] for k in sorted(self.turns)],
                "real_speech_seconds": round(sum(t.get("person_seconds", 0) for t in self.turns.values()
                                                 if t.get("source") == "mic"), 1),
                "computer_voice_turns": sum(1 for t in self.turns.values() if str(t.get("source", "")).startswith("computer")),
                "summary": summary}
        (self.dir / "session.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        self.finished = True
        return meta
