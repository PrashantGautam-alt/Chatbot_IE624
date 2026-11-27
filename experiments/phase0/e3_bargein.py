"""
E3 (D39): real Gemini barge-in behaviour, with automatic voice detection ON and START_OF_ACTIVITY_INTERRUPTS.

A. Interruption: ask for a long story; 1.5 s after the reply audio starts, a new question is spoken over it.
   Measured: interrupted-event delay after the interrupting speech starts; stale audio (old reply audio arriving after
   `interrupted`); does the next reply answer the NEW question; does the bot remember the interrupted story
   (context) when asked afterwards.
B. Echo / false barge-in: no real interruption; the bot's own reply audio is fed back into the "microphone"
   (24 -> 16 kHz, delayed ~60 ms) at -6 dB (speakers, no echo cancellation), -20 dB (partial cancellation),
   -35 dB (good cancellation).  Does Gemini think someone interrupted?
"""
import asyncio, audioop, time
from common import *

SYSTEM = ("You are a friendly storyteller in a test. When asked for a story, tell it in about six sentences. "
          "Otherwise answer briefly in one or two sentences. Always reply in the language of the question.")
CASES = {
    "bn": {"story": "আমাকে একটা পুরোনো দিনের গল্প বলুন তো, একটু বিস্তারিত করে।",
           "interrupt": "এক মিনিট দাঁড়ান, আজকে আবহাওয়া কেমন বলুন তো?",
           "memory": "আচ্ছা, একটু আগে আপনি আমাকে কোন গল্পটা বলছিলেন? সেটা কী নিয়ে ছিল?",
           "new_topic_words": ["আবহাওয়া", "আবহাওয়া", "বৃষ্টি", "রোদ", "গরম", "ঠান্ডা", "মেঘ"]},
    "en": {"story": "Please tell me an old story, with some detail.",
           "interrupt": "Wait a second, what is the weather like today?",
           "memory": "By the way, what story were you telling me a moment ago? What was it about?",
           "new_topic_words": ["weather", "sun", "rain", "cloud", "hot", "cold", "temperature", "forecast"]},
}


async def keep_listening(s, rec, cond, max_s, chunk=0.2):
    """Stream silence (open mic) until cond() is true or max_s passed."""
    t = time.perf_counter()
    while not cond() and time.perf_counter() - t < max_s:
        await stream_realtime(s, silence(chunk), rec)


async def barge_in(lang):
    c = CASES[lang]
    q_story, q_int, q_mem = (make_utterance([c[k]], lang) for k in ("story", "interrupt", "memory"))
    async with client().aio.live.connect(model=LIVE_MODEL, config=live_config(
            SYSTEM, silence_ms=1200, end_sens="END_SENSITIVITY_LOW")) as s:
        rec = Recorder(s)
        await stream_realtime(s, silence(0.4) + q_story, rec, "story_question")
        await keep_listening(s, rec, lambda: rec.of("audio"), 20)
        t_first = rec.of("audio")[0]["t"] if rec.of("audio") else None
        await stream_realtime(s, silence(1.5), rec)                    # bot speaks for 1.5 s
        t_int_start, t_int_end = await stream_realtime(s, q_int, rec, "interrupt_question")
        await keep_listening(s, rec, lambda: any(e["t"] > t_int_end for e in rec.of("turn_complete")), 25)
        await stream_realtime(s, silence(1.0), rec)
        t_mem_start, t_mem_end = await stream_realtime(s, q_mem, rec, "memory_question")
        await keep_listening(s, rec, lambda: any(e["t"] > t_mem_end for e in rec.of("turn_complete")), 25)
        await rec.stop()
    intr = rec.of("interrupted", after=t_int_start)
    t_intr = intr[0]["t"] if intr else None
    # stale audio: reply-audio pieces after `interrupted` but before the interrupting question has ended
    stale = [e for e in rec.of("audio") if t_intr and t_intr < e["t"] <= t_int_end + 0.3]
    said_story = "".join(e["text"] for e in rec.of("said") if t_first and e["t"] < (t_intr or 1e9))
    said_new = "".join(e["text"] for e in rec.of("said") if t_int_end <= e["t"] < t_mem_start)
    said_mem = "".join(e["text"] for e in rec.of("said") if e["t"] >= t_mem_end)
    return {"interrupted_event": bool(intr), "interrupt_delay_s": round(t_intr - t_int_start, 2) if t_intr else None,
            "stale_audio_pieces_after_interrupted": len(stale),
            "new_answer_on_topic": any(w.lower() in said_new.lower() for w in c["new_topic_words"]),
            "said_before_interrupt": said_story, "said_after_interrupt": said_new, "said_memory_answer": said_mem,
            "events": rec.events}


async def echo(level_db):
    """Feed the bot's own voice back into the mic at level_db; no human speaks."""
    q = make_utterance([0.4, CASES["en"]["story"]], "en")
    buf = bytearray()

    def on_audio(piece):                                              # 24 kHz -> 16 kHz, attenuate
        down, _ = audioop.ratecv(piece, 2, 1, 24000, 16000, None)
        buf.extend(audioop.mul(down, 2, 10 ** (level_db / 20)))
    async with client().aio.live.connect(model=LIVE_MODEL, config=live_config(
            SYSTEM, silence_ms=1200, end_sens="END_SENSITIVITY_LOW")) as s:
        rec = Recorder(s)
        rec.on_audio = on_audio
        await stream_realtime(s, q, rec, "story_question")
        t_q_end = rec.now()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 25 and not any(e["t"] > t_q_end for e in rec.of("turn_complete")):
            take = bytes(buf[:FRAME * 5]); del buf[:FRAME * 5]          # 100 ms of echo (or silence)
            await stream_realtime(s, take + silence(0.1)[len(take):], rec)
        await rec.stop()
    return {"level_db": level_db, "false_interrupted": len(rec.of("interrupted")),
            "false_activity_start": sum(1 for e in rec.of("voice_activity") if "ACTIVITY_START" in e["v"] and e["t"] > t_q_end),
            "reply_seconds_received": round(rec.audio_bytes / 48000, 1), "events": rec.events}


async def main():
    out = {}
    for lang in ("bn", "en"):
        for run in (1, 2):
            try:
                r = await barge_in(lang)
            except Exception as e:
                r = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
            out[f"bargein_{lang}_{run}"] = r
            print(f"barge-in {lang} #{run}: " + (r.get("error") or
                  f"interrupted={r['interrupted_event']} delay={r['interrupt_delay_s']} s stale={r['stale_audio_pieces_after_interrupted']} "
                  f"new_answer_on_topic={r['new_answer_on_topic']}\n   before: {r['said_before_interrupt'][:90]!r}\n   after:  "
                  f"{r['said_after_interrupt'][:90]!r}\n   memory: {r['said_memory_answer'][:140]!r}"), flush=True)
    for db in (-6, -20, -35):
        try:
            r = await echo(db)
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
        out[f"echo_{db}dB"] = r
        print(f"echo {db} dB: " + (r.get("error") or f"false interrupted={r['false_interrupted']} false speech starts="
              f"{r['false_activity_start']} reply received={r['reply_seconds_received']} s"), flush=True)
    print("saved", save("e3_bargein", out))


asyncio.run(main())
