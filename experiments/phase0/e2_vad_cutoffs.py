"""
E2 (D39): does Gemini's automatic voice detection cut people off?  (D23: with defaults it fragmented long speech.)

Each long answer is streamed at real speed (20 ms frames) into a NEW Live session with automatic detection ON,
followed by 4 s of silence.  Measured from Gemini's own events:
  premature_end   = ACTIVITY_END signals before the speaker really finished      (the detector thought you stopped)
  premature_reply = reply audio that starts before the speaker really finished    (the bot talks over you)
  reply_after_end = seconds from the true end of speech to the first reply audio  (felt latency)
Utterances: Bengali + English, pauses between sentences (0.6-1.2 s) and INSIDE sentences (1.0-1.5 s).
Configs: Gemini default (D23 reproduction) and silence_duration_ms 800/1200/1600/2000 with end sensitivity LOW.
"""
import asyncio, statistics
from common import *

UTTERANCES = {
    "bn_sentences": ("bn", ["আমার নাম রিনা।", 0.6, "আমি একটা ছোট স্কুলে পড়াই।", 0.9,
                            "রোজ সকালে বাসে করে যাই,", 1.2, "আর বিকেলে বাড়ি ফিরে রান্না করি।"]),
    "bn_midsentence": ("bn", ["গত রবিবার আমরা সবাই মিলে", 1.0, "মামার বাড়িতে গিয়েছিলাম,", 1.5,
                              "আর সেখানে সারাদিন খুব মজা হয়েছিল।"]),
    "en_sentences": ("en", ["My name is Rina.", 0.6, "I teach at a small school.", 0.9,
                            "Every morning I take the bus,", 1.2, "and in the evening I cook at home."]),
    "en_midsentence": ("en", ["Last Sunday we all went to", 1.0, "my uncle's house,", 1.5,
                              "and we had a lot of fun there all day."]),
}
CONFIGS = {
    "default (D23)": {},
    "silence 800 ms, end LOW": {"silence_ms": 800, "end_sens": "END_SENSITIVITY_LOW"},
    "silence 1200 ms, end LOW": {"silence_ms": 1200, "end_sens": "END_SENSITIVITY_LOW"},
    "silence 1600 ms, end LOW": {"silence_ms": 1600, "end_sens": "END_SENSITIVITY_LOW"},
    "silence 2000 ms, end LOW": {"silence_ms": 2000, "end_sens": "END_SENSITIVITY_LOW"},
}
SYSTEM = "You are a friendly listener. Reply in one short sentence. Wait until the person has finished."


async def one(cfg, lang, parts):
    pcm = make_utterance([0.4] + parts, lang)
    speech_end_offset = len(pcm) / 32000                      # utterance ends exactly here (no trailing silence)
    async with client().aio.live.connect(model=LIVE_MODEL, config=live_config(SYSTEM, **cfg)) as s:
        rec = Recorder(s)
        t_start, t_end = await stream_realtime(s, pcm, rec, "utterance")
        await stream_realtime(s, silence(4.0), rec)
        await rec.stop()
    true_end = t_start + speech_end_offset
    ends = [e for e in rec.of("voice_activity") if "ACTIVITY_END" in e["v"]]
    audio = rec.of("audio")
    return {"premature_end": sum(1 for e in ends if e["t"] < true_end - 0.05),
            "premature_reply": any(e["t"] < true_end for e in audio),
            "first_audio_after_end": round(audio[0]["t"] - true_end, 2) if audio else None,
            "replied": bool(audio), "interrupted": len(rec.of("interrupted")),
            "heard": "".join(e["text"] for e in rec.of("heard")), "events": rec.events, "true_end": round(true_end, 2)}


async def main():
    results = {}
    for cname, cfg in CONFIGS.items():
        for uname, (lang, parts) in UTTERANCES.items():
            try:
                r = await one(cfg, lang, parts)
            except Exception as e:
                r = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
            results[f"{cname} | {uname}"] = r
            print(f"{cname:26} {uname:15} " + (r.get("error") or
                  f"premature_end={r['premature_end']} premature_reply={r['premature_reply']} "
                  f"reply_after_end={r['first_audio_after_end']} s interrupted={r['interrupted']} heard={r['heard'][:60]!r}"),
                  flush=True)
    print("\nSUMMARY")
    for cname in CONFIGS:
        rows = [v for k, v in results.items() if k.startswith(cname + " |") and "error" not in v]
        cut = sum(1 for v in rows if v["premature_end"] or v["premature_reply"])
        lat = [v["first_audio_after_end"] for v in rows if v["first_audio_after_end"] is not None and not v["premature_reply"]]
        print(f"{cname:26} cut-offs {cut}/{len(rows)}  reply after true end: median "
              f"{statistics.median(lat) if lat else '-'} s  (n={len(lat)})")
    print("saved", save("e2_vad_cutoffs", results))


asyncio.run(main())
