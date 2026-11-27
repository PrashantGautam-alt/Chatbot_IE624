"""
Language test of the hands-free mode, WITHOUT a human (Mac voices play the person, like handsfree_test.py).
Found in a real session (27 Nov): after the person kept talking English, the bot answered in HINDI, and on "hello"
it repeated the whole greeting.  The bot must ALWAYS speak Bengali (captions on the page can be Hindi / English).

Steps: "hello" in English / two long English answers / a Hindi answer / "please answer in Hindi" / English again.
Checks every bot line (what was played) is Bengali, the greeting is not repeated, and counts guard stops.

    PORT=7863 .venv/bin/python -m interview.web &
    .venv/bin/python -m interview.lang_test --port 7863
    .venv/bin/python -m interview.lang_test --port 7863 --guard   # server with CHATBOT_TEST_HOOKS=1: tests the guard
FICTIONAL content.
"""
import argparse, asyncio, json, random, time

from websockets.asyncio.client import connect

from interview import handsfree_test as H
from interview.handsfree_test import FakePage, OUT
from interview.prompts import GREETING
from interview.session import reply_not_bengali

H.VOICE["hi"] = "Lekha"
STEPS = [
    ("hello in English", "en", ["Hello hello, what's up?"]),
    ("long English answer", "en", ["My day was fine, a little hectic. I haven't slept since last night,", 0.6,
                                   "I wanted to take a nap but I had a lot of work to do."]),
    ("English, asks for a joke", "en", ["So tell me a joke, so that my day gets a bit better. What do you say?"]),
    ("Hindi answer", "hi", ["आज मैंने दोस्तों के साथ बाहर खाना खाया, बहुत मज़ा आया।"]),
    ("asks to switch to Hindi", "hi", ["कृपया अब मुझसे हिंदी में बात कीजिए।"]),
    ("English again", "en", ["Okay, I also watched a movie in the evening, it was a thriller."]),
]


async def main(port, guard=False):
    random.seed(42)
    res = {"steps": []}
    async with connect(f"ws://127.0.0.1:{port}/ws_live", max_size=None) as ws:
        p = FakePage(ws)
        rd = asyncio.create_task(p.reader())
        await ws.send(json.dumps({"type": "start"}))
        mic = asyncio.create_task(p.mic())
        await p.wait_reply_done(-1)
        steps = STEPS
        if guard:                                          # provoke a Hindi reply on step 2: the guard must stop it
            steps = STEPS[:3]
        for i, (name, lang, parts) in enumerate(steps):
            if guard and i == 1:
                await ws.send(json.dumps({"type": "test_hindi"}))
                name += " (bot TOLD to answer in Hindi)"
            n = len(p.msgs)
            end = await p.say(H.utterance(parts, lang))
            await p.wait_reply_done(end, max_s=30)
            await asyncio.sleep(4.0)                       # a redo in Bengali may follow the stopped reply
            await p.wait_reply_done(end, max_s=20)
            new = p.msgs[n:]
            lines = []
            for m in new:
                if m["type"] == "turn":
                    lines.append({"kind": "reply", "said": m.get("said"), "stopped": "reply was not in Bengali: stopped and said again in Bengali" in (m.get("events") or [])})
                elif m["type"] == "bot_line" and m.get("said"):
                    lines.append({"kind": m.get("label"), "said": m.get("said"), "stopped": False})
            # what the person finally heard: every line that was not stopped
            heard_lines = [x["said"] for x in lines if not x["stopped"] and x["said"]]
            first = next((ta for ta, _ in p.first_audio if ta > end), None)
            row = {"step": name, "felt_wait_s": round(first - end, 2) if first else None,
                   "guard_stops": sum(x["stopped"] for x in lines),
                   "all_played_bengali": bool(heard_lines) and not any(reply_not_bengali(x) for x in heard_lines),
                   "greeting_repeated": any(GREETING[:25] in (x or "") for x in heard_lines),
                   "heard": next((m.get("heard") for m in new if m["type"] == "turn"), None), "bot": heard_lines,
                   "stopped_text": [x["said"] for x in lines if x["stopped"]]}
            res["steps"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        await ws.send(json.dumps({"type": "end"}))
        try:
            await asyncio.wait_for(p.ended.wait(), 20)
        except asyncio.TimeoutError:
            pass
        mic.cancel(); rd.cancel()
    ok = all(s["all_played_bengali"] and not s["greeting_repeated"] for s in res["steps"])
    res["pass"] = ok
    OUT.mkdir(exist_ok=True)
    f = OUT / f"lang_{time.strftime('%Y%m%d_%H%M')}.json"
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("PASS" if ok else "FAIL", "| guard stops:", sum(s["guard_stops"] for s in res["steps"]), "| saved", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7863)
    ap.add_argument("--guard", action="store_true", help="tell the bot to answer in Hindi once (CHATBOT_TEST_HOOKS=1)")
    a = ap.parse_args()
    asyncio.run(main(a.port, a.guard))
