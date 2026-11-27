"""
E4 (D39): extra Gemini quota of continuous audio streaming, measured with Gemini's own usage_metadata.

The same two spoken answers (Bengali, ~4 s each), three ways:
  ptt        = today's push-to-talk: detection OFF, activity_start/end around each answer, only speech is sent
  continuous = mic always open: detection ON, speech + 10 s of listening silence between answers + silence while the
               bot talks, all streamed at real time
  gated      = detection ON, but the client only sends speech plus a 2 s silence tail (enough for end-of-speech)
Reports prompt tokens split by modality (AUDIO / TEXT), response tokens, and audio tokens per second sent, then
extrapolates a 10-minute session.  Prices are NOT assumed here (see the report: verify on the pricing page).
"""
import asyncio, time
from google.genai import types
from common import *

SYSTEM = "You are a friendly listener. Reply in one short sentence."
ANSWERS = ["আজ সকালে আমি বাজারে গিয়েছিলাম, অনেক ভিড় ছিল।", "বিকেলে বন্ধুদের সাথে নদীর ধারে হাঁটতে গিয়েছিলাম।"]


def last_usage(rec):
    u = rec.of("usage")
    return u[-1] if u else None


def totals(rec):
    """Sum usage over all turns (Gemini reports usage per turn)."""
    out = {"prompt": 0, "response": 0, "AUDIO_in": 0, "TEXT_in": 0, "turns": 0}
    for u in rec.of("usage"):
        out["turns"] += 1
        out["prompt"] += u["prompt"] or 0
        out["response"] += u["response"] or 0
        for mod, n in u["prompt_details"] or []:
            out[f"{mod}_in"] = out.get(f"{mod}_in", 0) + (n or 0)
    return out


async def wait_turn(s, rec, after, max_s=20, open_mic=False):
    t = time.perf_counter()
    while time.perf_counter() - t < max_s and not any(e["t"] > after for e in rec.of("turn_complete")):
        if open_mic:
            await stream_realtime(s, silence(0.2), rec)
        else:
            await asyncio.sleep(0.2)


async def run(mode):
    clips = [make_utterance([a], "bn") for a in ANSWERS]
    sent_seconds = 0.0
    cfg = live_config(SYSTEM, aad=(mode != "ptt"), silence_ms=1200, end_sens="END_SENSITIVITY_LOW")
    async with client().aio.live.connect(model=LIVE_MODEL, config=cfg) as s:
        rec = Recorder(s)
        for i, clip in enumerate(clips):
            if mode == "ptt":
                await s.send_realtime_input(activity_start=types.ActivityStart())
                for j in range(0, len(clip), FRAME * 10):
                    await s.send_realtime_input(audio=types.Blob(data=clip[j:j + FRAME * 10], mime_type="audio/pcm;rate=16000"))
                await s.send_realtime_input(activity_end=types.ActivityEnd())
                sent_seconds += len(clip) / 32000
                await wait_turn(s, rec, rec.now())
            elif mode == "continuous":
                pre = silence(10.0) if i else silence(0.5)                # listening silence before each answer
                await stream_realtime(s, pre + clip, rec)
                sent_seconds += (len(pre) + len(clip)) / 32000
                t = time.perf_counter()
                await wait_turn(s, rec, rec.now(), open_mic=True)         # mic stays open while the bot talks
                sent_seconds += time.perf_counter() - t
            else:  # gated
                await stream_realtime(s, silence(0.3) + clip + silence(2.0), rec)
                sent_seconds += (len(clip) / 32000) + 2.3
                await wait_turn(s, rec, rec.now())
        await asyncio.sleep(1.0)
        await rec.stop()
    t = totals(rec)
    return {"mode": mode, "seconds_of_audio_sent": round(sent_seconds, 1), **t,
            "audio_tokens_per_second_sent": round(t["AUDIO_in"] / sent_seconds, 1) if sent_seconds else None,
            "usage_events": rec.of("usage"), "said": "".join(e["text"] for e in rec.of("said"))}


async def main():
    out = {}
    for mode in (sys.argv[1:] or ["ptt", "continuous", "gated"]):
        try:
            r = await run(mode)
        except Exception as e:
            r = {"mode": mode, "error": f"{type(e).__name__}: {str(e)[:150]}"}
        out[mode] = r
        print(r if "error" in r else {k: v for k, v in r.items() if k not in ("usage_events",)}, flush=True)
    print("saved", save("e4_quota", out))


asyncio.run(main())
