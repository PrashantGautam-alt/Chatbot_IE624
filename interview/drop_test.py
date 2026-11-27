"""
Connection-drop test of the hands-free mode, WITHOUT a human (Mac voices play the person, like handsfree_test.py).
It kills Gemini's connection in the middle of a real conversation and checks that the bot comes back AND still
remembers what the person said before the drop.

  drop 1 "resume":  socket killed (1006), resume handle valid   -> Gemini resumes the same session (its own memory)
  drop 2 "expired": socket killed, resume handle made invalid    -> fresh session + our transcript replayed
  drop 3 "mid-reply": socket killed while the bot is speaking    -> the half reply is dropped, conversation goes on

The server must be started with the test hook on (it is ignored otherwise):
    CHATBOT_TEST_HOOKS=1 PORT=7863 .venv/bin/python -m interview.web &
    .venv/bin/python -m interview.drop_test --port 7863
FICTIONAL content.
"""
import argparse, asyncio, json, random, time
from pathlib import Path

from websockets.asyncio.client import connect

from interview.handsfree_test import FakePage, utterance, OUT

FACT = "আমার নাম রাহুল। আমি কলকাতার বেহালায় থাকি, আর আমার একটা বিড়াল আছে, তার নাম মিনু।"
ASK_CAT = "আচ্ছা, আমার বিড়ালের নাম কী বলেছিলাম, মনে আছে?"
ASK_HOME = "আর আমি কোথায় থাকি, বলুন তো?"
ON_GOING = "আজ বিকেলে আমি মিনুকে নিয়ে ছাদে বসেছিলাম, খুব সুন্দর হাওয়া ছিল।"


async def wait_for(p, pred, after_idx, max_s):
    t = time.perf_counter()
    while time.perf_counter() - t < max_s:
        for m in p.msgs[after_idx:]:
            if pred(m):
                return m
        await asyncio.sleep(0.05)
    return None


async def talk(p, pcm):
    n = len(p.msgs)
    end = await p.say(pcm)
    await p.wait_reply_done(end)
    await asyncio.sleep(3.0)                              # let the stage-2 checker report the turn
    first = next((ta for ta, _ in p.first_audio if ta > end), None)
    turns = [m for m in p.msgs[n:] if m["type"] == "turn"]
    said = " ".join(m.get("said") or "" for m in turns)
    heard = " ".join(m.get("heard") or "" for m in turns)
    return {"heard": heard, "said": said, "felt_wait_s": round(first - end, 2) if first else None,
            "events": [e for m in turns for e in m.get("events", [])]}


async def drop(p, ws, mode):
    n = len(p.msgs)
    t0 = time.perf_counter()
    await ws.send(json.dumps({"type": "test_drop", "mode": mode}))
    started = await wait_for(p, lambda m: m["type"] == "notice" and m.get("state") == "reconnecting", n, 10)
    back = await wait_for(p, lambda m: (m["type"] == "notice" and m.get("state") in ("listening", "restored")) or m["type"] == "error", n, 40)
    return {"mode": mode, "reconnecting_notice": bool(started),
            "restored": bool(back and back["type"] == "notice"), "recovery_s": round(time.perf_counter() - t0, 2),
            "notice": back.get("text") if back else None, "error": back.get("error") if back and back["type"] == "error" else None}


async def main(port):
    random.seed(41)
    res = {"steps": []}
    log = lambda row: (res["steps"].append(row), print(json.dumps(row, ensure_ascii=False), flush=True))
    async with connect(f"ws://127.0.0.1:{port}/ws_live", max_size=None) as ws:
        p = FakePage(ws)
        rd = asyncio.create_task(p.reader())
        await ws.send(json.dumps({"type": "start"}))
        mic = asyncio.create_task(p.mic())
        await p.wait_reply_done(-1)
        sid = next((m["session_id"] for m in p.msgs if m["type"] == "started"), None)

        log({"step": "1 tell facts", **await talk(p, utterance([FACT], "bn"))})
        log({"step": "2 DROP (resume)", **await drop(p, ws, "resume")})
        r = await talk(p, utterance([ASK_CAT], "bn"))
        log({"step": "3 remembers cat after resume", "remembered": "মিনু" in r["said"], **r})

        log({"step": "4 DROP (expired handle -> fresh + replay)", **await drop(p, ws, "expired")})
        r = await talk(p, utterance([ASK_HOME], "bn"))
        log({"step": "5 remembers home after fresh session", "remembered": any(w in r["said"] for w in ("বেহালা", "কলকাতা")), **r})

        # drop 3: while the bot is speaking
        n = len(p.msgs)
        end = await p.say(utterance([ON_GOING], "bn"))
        t = time.perf_counter()
        while not (any(ta > end for ta, _ in p.first_audio) and p.bot_playing()) and time.perf_counter() - t < 20:
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.6)
        cut_tid = p.first_audio[-1][1]
        log({"step": "6 DROP while the bot speaks", "bot_was_speaking": p.bot_playing(), **await drop(p, ws, "resume")})
        p.play_until = p.now()
        r = await talk(p, utterance(["হ্যাঁ, তারপর আমরা চা খেলাম।"], "bn"))
        log({"step": "7 conversation goes on", "replied": bool(r["said"]), **r})

        await ws.send(json.dumps({"type": "end"}))
        await asyncio.wait_for(p.ended.wait(), 20)
        summ = next(m for m in p.msgs if m["type"] == "ended")["summary"]
        mic.cancel(); rd.cancel()

    # what the engine log says (reconnect path, feed errors)
    logf = max(Path(__file__).parent.joinpath("out").glob("*_handsfree.jsonl"), key=lambda f: f.stat().st_mtime)
    kinds = [json.loads(l) for l in logf.read_text().splitlines() if l.strip()]
    res["engine"] = {
        "reconnects": summ.get("reconnects"),
        "reconnected": [k["data"] for k in kinds if k["kind"] == "reconnected"],
        "failed_attempts": [k["data"] for k in kinds if k["kind"] == "reconnect_attempt_failed"],
        "feed_errors_logged": sum(1 for k in kinds if k["kind"] == "feed_error"),
        "recover_failed": [k["data"] for k in kinds if k["kind"] == "recover_failed"],
        "turns": summ.get("turns"), "transcript_len": len(summ.get("transcript", [])),
        "recording_s": summ.get("person_speech_s"), "session_id": sid}
    print("engine:", json.dumps(res["engine"], ensure_ascii=False))
    OUT.mkdir(exist_ok=True)
    f = OUT / f"drop_{time.strftime('%Y%m%d_%H%M')}.json"
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("saved", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7863)
    asyncio.run(main(ap.parse_args().port))
