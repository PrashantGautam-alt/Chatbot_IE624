import asyncio
from common import *
async def main():
    pcm = make_utterance([0.5, "আজ সকালে আমি বাজারে গিয়েছিলাম।", 3.0], "bn")
    async with client().aio.live.connect(model=LIVE_MODEL, config=live_config()) as s:
        rec = Recorder(s)
        await stream_realtime(s, pcm, rec, "utterance")
        await stream_realtime(s, silence(6), rec)        # keep the mic "open" with silence
        await rec.stop()
    seen = set()
    for e in rec.events:
        if e["kind"] == "audio":
            if "audio" in seen: continue
            seen.add("audio")
        print(e)
asyncio.run(main())
