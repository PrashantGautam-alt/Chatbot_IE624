"""
Phase 0 shared helpers (D39).  ISOLATED experiments: nothing here is used by the production pipeline (interview/),
which is only imported read-only for the API key, the Mac voice and the model names.

What this gives the experiments:
  - make_utterance(): Mac-voice speech (Bengali "Piya", English "Rishi") joined with chosen pauses -> 16 kHz PCM
  - open_live(): a Gemini Live session with AUTOMATIC voice detection ON (the opposite of production), configurable
  - Recorder: one background task reads EVERY server message and timestamps it (transcripts, audio chunks,
    interrupted, generation/turn complete, voice-activity signals, usage metadata, go-away)
  - stream_realtime(): sends PCM in 20 ms frames at real speed (1x), like a microphone would
All times are seconds since the recorder started (time.perf_counter()).  FICTIONAL test speech only.
"""
import asyncio, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # repo root on the path for read-only imports

from google import genai                              # noqa: E402
from google.genai import types                        # noqa: E402
from interview.run_interview import load_key, speak_to_pcm16k   # noqa: E402  (read-only use)
from interview.session import LIVE_MODEL              # noqa: E402

RESULTS = HERE / "results"
FRAME = 640                                           # 20 ms of 16 kHz 16-bit mono
VOICE = {"bn": "Piya", "en": "Rishi", "hi": "Lekha"}


def silence(sec):
    return b"\x00\x00" * int(sec * 16000)


def make_utterance(parts, lang):
    """parts: list of str (spoken) and float (pause seconds), e.g. ["first half", 1.2, "second half"]."""
    out = bytearray()
    for p in parts:
        out += silence(p) if isinstance(p, (int, float)) else speak_to_pcm16k(p, VOICE[lang])
    return bytes(out)


def client():
    return genai.Client(api_key=load_key(), http_options={"api_version": "v1beta"})


def live_config(system="Reply in one or two short sentences.", aad=True, silence_ms=None, end_sens=None,
                start_sens=None, prefix_ms=None, interrupts=True, tools=None):
    if not aad:     # Gemini rejects tuning fields when detection is disabled (found in the first E1b/E4 run)
        silence_ms = end_sens = start_sens = prefix_ms = None
    aad_cfg = types.AutomaticActivityDetection(
        disabled=not aad,
        silence_duration_ms=silence_ms,
        end_of_speech_sensitivity=getattr(types.EndSensitivity, end_sens) if end_sens else None,
        start_of_speech_sensitivity=getattr(types.StartSensitivity, start_sens) if start_sens else None,
        prefix_padding_ms=prefix_ms)
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"], system_instruction=system,
        input_audio_transcription=types.AudioTranscriptionConfig(language_codes=["bn-IN", "hi-IN", "en-IN"]),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=aad_cfg,
            activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS if interrupts
            else types.ActivityHandling.NO_INTERRUPTION),
        tools=tools)


class Recorder:
    """Reads every server message in the background and keeps a timestamped event list."""

    def __init__(self, session, t0=None):
        self.s, self.t0, self.events, self.audio_bytes = session, t0 or time.perf_counter(), [], 0
        self.on_audio = None                          # optional callback(bytes) for each reply audio piece (echo test)
        self.task = asyncio.create_task(self._run())

    def now(self):
        return round(time.perf_counter() - self.t0, 3)

    def add(self, kind, **data):
        self.events.append({"t": self.now(), "kind": kind, **data})

    async def _run(self):
        try:
            while True:
                async for m in self.s.receive():
                    sc = m.server_content
                    if sc:
                        if sc.input_transcription and sc.input_transcription.text:
                            self.add("heard", text=sc.input_transcription.text)
                        if getattr(sc, "interim_input_transcription", None):
                            self.add("heard_interim", text=str(sc.interim_input_transcription)[:120])
                        if sc.output_transcription and sc.output_transcription.text:
                            self.add("said", text=sc.output_transcription.text)
                        if sc.model_turn:
                            for p in sc.model_turn.parts or []:
                                if p.inline_data and p.inline_data.data:
                                    self.audio_bytes += len(p.inline_data.data)
                                    self.add("audio", n=len(p.inline_data.data))
                                    if self.on_audio:
                                        self.on_audio(p.inline_data.data)
                        if sc.interrupted:
                            self.add("interrupted")
                        if sc.generation_complete:
                            self.add("generation_complete")
                        if getattr(sc, "waiting_for_input", None):
                            self.add("waiting_for_input")
                        if sc.turn_complete:
                            self.add("turn_complete", reason=str(getattr(sc, "turn_complete_reason", None)))
                    if getattr(m, "voice_activity", None):
                        self.add("voice_activity", v=str(m.voice_activity)[:120])
                    if getattr(m, "voice_activity_detection_signal", None):
                        self.add("vad_signal", v=str(m.voice_activity_detection_signal)[:120])
                    if m.usage_metadata:
                        u = m.usage_metadata
                        self.add("usage", prompt=u.prompt_token_count, response=u.response_token_count,
                                 total=u.total_token_count,
                                 prompt_details=[(d.modality.value if d.modality else None, d.token_count)
                                                 for d in (u.prompt_tokens_details or [])])
                    if m.tool_call:
                        self.add("tool_call", calls=[(f.name, f.args) for f in m.tool_call.function_calls or []])
                    if m.go_away:
                        self.add("go_away", left=str(m.go_away.time_left))
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.add("receive_error", error=f"{type(e).__name__}: {str(e)[:160]}")

    def of(self, kind, after=None):
        return [e for e in self.events if e["kind"] == kind and (after is None or e["t"] >= after)]

    async def stop(self):
        self.task.cancel()
        await asyncio.sleep(0)


async def stream_realtime(session, pcm, rec=None, label=None):
    """Send PCM like a live microphone: 20 ms frames, paced at real time.  Returns (t_start, t_end)."""
    t_start = rec.now() if rec else None
    t_next = time.perf_counter()
    for i in range(0, len(pcm), FRAME):
        await session.send_realtime_input(audio=types.Blob(data=pcm[i:i + FRAME], mime_type="audio/pcm;rate=16000"))
        t_next += 0.02
        await asyncio.sleep(max(0, t_next - time.perf_counter()))
    t_end = rec.now() if rec else None
    if rec and label:
        rec.add("sent", label=label, start=t_start, end=t_end)
    return t_start, t_end


def save(name, obj):
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / f"{name}_{time.strftime('%Y%m%d_%H%M')}.json"
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return p
