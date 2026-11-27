"""
Live-text timing test (demo, 27 Nov): after the person stops speaking, when does the page get
  YOU SAID (thinking + heard), the bot's first words (bot_partial), the bot's first audio, and the old late `turn`?
Before this change the page showed both texts only on `turn` (after the whole reply + background checks).
    PORT=7863 .venv/bin/python -m interview.web &   then   .venv/bin/python -m interview.caption_timing_test --port 7863
FICTIONAL content.
"""
import argparse, asyncio, json, random, time
from websockets.asyncio.client import connect
from interview.handsfree_test import FakePage, utterance, OUT

SAY = [("bn", ["আজ সকালে আমি বাজারে গিয়েছিলাম, অনেক ভিড় ছিল।"]),
       ("en", ["Hello, I am feeling extremely tired today, I worked all night."]),
       ("bn", ["বিকেলে আমি বন্ধুদের সাথে একটা সিনেমা দেখেছি।"])]


async def main(port):
    random.seed(7)
    rows = []
    async with connect(f"ws://127.0.0.1:{port}/ws_live", max_size=None) as ws:
        p = FakePage(ws)
        rd = asyncio.create_task(p.reader())
        await ws.send(json.dumps({"type": "start"}))
        mic = asyncio.create_task(p.mic())
        await p.wait_reply_done(-1)
        for lang, parts in SAY:
            n = len(p.msgs)
            end = await p.say(utterance(parts, lang))
            await p.wait_reply_done(end)
            await asyncio.sleep(5)
            new = p.msgs[n:]
            t = lambda pred: next((round(m["_t"] - end, 2) for m in new if pred(m)), None)
            audio = next((round(ta - end, 2) for ta, _ in p.first_audio if ta > end), None)
            rows.append({"you_said_s": t(lambda m: m["type"] == "thinking" and m.get("heard")),
                         "bot_words_s": t(lambda m: m["type"] == "bot_partial"),
                         "bot_voice_s": audio,
                         "old_turn_msg_s": t(lambda m: m["type"] == "turn"),
                         "partials": sum(m["type"] == "bot_partial" for m in new)})
            print(json.dumps(rows[-1]), flush=True)
        await ws.send(json.dumps({"type": "end"}))
        try:
            await asyncio.wait_for(p.ended.wait(), 15)
        except asyncio.TimeoutError:
            pass
        mic.cancel(); rd.cancel()
    OUT.mkdir(exist_ok=True)
    (OUT / f"caption_timing_{time.strftime('%Y%m%d_%H%M')}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=7863)
    asyncio.run(main(ap.parse_args().port))
