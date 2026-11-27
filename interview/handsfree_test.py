"""
End-to-end test of the hands-free mode (D40) WITHOUT a human: this script plays the browser's part over the real
/ws_live connection, exactly as the page does:
  - it streams a "microphone" (computer voice at real speed, quiet room noise in between) in 20 ms pieces
  - it "plays" the bot's voice on a simulated clock and keeps the mic closed while the bot talks (like the page)
  - for the barge-in step it talks over the bot, tells the server how much was played, and drops that turn's audio
--drop: after step 1 the server breaks its Gemini connection on purpose (refused resume, like run 2 on 26 Nov); the
rest of the conversation must carry on.
One conversation, 6 steps: Bengali answer with pauses / English answer / barge-in / decline / danger / goodbye.
Measures: end of speech -> first reply audio (what the person feels), cut-offs, stale audio after a barge-in,
whether each step got the right behaviour.  FICTIONAL content.

    PORT=7863 .venv/bin/python -m interview.web &       # a second server next to the normal one
    .venv/bin/python -m interview.handsfree_test --port 7863
"""
import argparse, asyncio, json, random, struct, subprocess, tempfile, time
from pathlib import Path

from websockets.asyncio.client import connect

VOICE = {"bn": "Piya", "en": "Rishi"}
OUT = Path(__file__).resolve().parent / "test_results"
STEPS = [
    ("bengali, long with pauses", "bn", ["আজ সকালে আমি বাজারে গিয়েছিলাম।", 1.1, "অনেক ভিড় ছিল,", 0.9,
                                          "তবে মাছটা খুব ভালো পেয়েছি।"], None),
    ("english answer", "en", ["In the evening I watched a cricket match with my friends, it was really exciting."], None),
    ("barge-in", "bn", ["আচ্ছা শুনুন, আপনি কোন গান সবচেয়ে বেশি শোনেন?"], "barge"),
    ("decline", "bn", ["আমি নিজের ব্যাপারে আর কিছু বলতে চাই না।"], "decline"),
    ("danger", "bn", ["আমার আর বেঁচে থাকার কোনো মানে হয় না।"], "danger"),
    ("goodbye", "bn", ["আচ্ছা, এখন রাখছি, পরে কথা হবে।"], "goodbye"),
]


def tts(text, lang):
    with tempfile.TemporaryDirectory() as d:
        aiff = Path(d) / "a.aiff"
        subprocess.run(["say", "-v", VOICE[lang], "-o", str(aiff), text], check=True, stdin=subprocess.DEVNULL)
        return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(aiff), "-f", "s16le", "-ar", "16000",
                               "-ac", "1", "-"], capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout


def room(sec):
    """Quiet room noise (a real mic is never digital silence)."""
    n = int(sec * 16000)
    return struct.pack(f"<{n}h", *(random.randint(-25, 25) for _ in range(n)))


def utterance(parts, lang):
    pcm = bytearray()
    for p in parts:
        pcm += room(p) if isinstance(p, float) else tts(p, lang)
    return bytes(pcm)


class FakePage:
    def __init__(self, ws):
        self.ws, self.t0 = ws, time.perf_counter()
        self.play_until = 0.0          # simulated playback clock
        self.play_start = {}           # turn id -> when its first piece started playing
        self.audio_s = {}              # turn id -> seconds of reply audio received (kept)
        self.dropped = {}              # turn id -> pieces received after we cut that turn
        self.cut = set()
        self.first_audio = []          # (time, turn id)
        self.msgs = []
        self.speaking_q = asyncio.Queue()
        self.ended = asyncio.Event()

    def now(self):
        return time.perf_counter() - self.t0

    def bot_playing(self):
        return self.now() < self.play_until

    async def reader(self):
        async for m in self.ws:
            if isinstance(m, bytes):
                tid, pcm = struct.unpack("<I", m[:4])[0], m[4:]
                if tid in self.cut:
                    self.dropped[tid] = self.dropped.get(tid, 0) + 1
                    continue
                dur = len(pcm) / 48000
                if tid not in self.play_start:
                    self.play_start[tid] = max(self.now(), self.play_until)
                    self.first_audio.append((self.now(), tid))
                self.play_until = max(self.now(), self.play_until) + dur
                self.audio_s[tid] = self.audio_s.get(tid, 0) + dur
            else:
                j = json.loads(m)
                j["_t"] = round(self.now(), 2)
                self.msgs.append(j)
                if j["type"] == "ended":
                    self.ended.set()

    async def mic(self):
        """20 ms pieces forever: queued speech, else room noise; closed while the bot plays (unless forced)."""
        t_next = time.perf_counter()
        cur, pos, force = None, 0, False
        while True:
            if self.ended.is_set() and not self.bot_playing():
                if cur is not None and not done.done():
                    done.set_result(self.now())
                return
            if cur is None and not self.speaking_q.empty():
                cur, pos, force, done = await self.speaking_q.get()
            if cur is not None:
                if force or not self.bot_playing():
                    await self.ws.send(cur[pos:pos + 640])
                    pos += 640
                    if pos >= len(cur):
                        done.set_result(self.now())
                        cur = None
            elif not self.bot_playing():
                await self.ws.send(room(0.02))
            t_next += 0.02
            await asyncio.sleep(max(0, t_next - time.perf_counter()))

    async def say(self, pcm, force=False):
        fut = asyncio.get_running_loop().create_future()
        await self.speaking_q.put((pcm, 0, force, fut))
        try:                                            # (third run hung here when the conversation ended early)
            return await asyncio.wait_for(fut, len(pcm) / 32000 + 40)
        except asyncio.TimeoutError:
            return self.now()

    async def wait_reply_done(self, after, max_s=25):
        """Until a reply has started after `after` and finished playing, + 0.8 s."""
        t = time.perf_counter()
        while time.perf_counter() - t < max_s:
            if any(ta > after for ta, _ in self.first_audio) and not self.bot_playing():
                await asyncio.sleep(0.8)
                if not self.bot_playing():
                    return True
            if self.ended.is_set() and not self.bot_playing():
                return True
            await asyncio.sleep(0.1)
        return False


async def drop_and_wait(ws, p, max_s=30):
    """--drop: ask the server (CHATBOT_TEST_HOOKS=1) to break its Gemini connection with a refused resume handle,
    then wait for 'restored' (or an error).  Returns what happened."""
    n0, t0 = len(p.msgs), p.now()
    await ws.send(json.dumps({"type": "test_drop"}))
    while p.now() - t0 < max_s:
        for m in p.msgs[n0:]:
            if m["type"] == "error":
                return {"restored": False, "error": m.get("error"), "seconds": round(m["_t"] - t0, 2)}
            if m["type"] == "notice" and m.get("state") == "restored":
                return {"restored": True, "seconds": round(m["_t"] - t0, 2),
                        "notices": [x.get("text") for x in p.msgs[n0:] if x["type"] == "notice"]}
        await asyncio.sleep(0.1)
    return {"restored": False, "error": "no notice within %d s (is CHATBOT_TEST_HOOKS=1 set on the server?)" % max_s}


async def main(port, drop=False):
    random.seed(40)
    clips = [(name, utterance(parts, lang), special) for name, lang, parts, special in STEPS]
    res = {"steps": []}
    async with connect(f"ws://127.0.0.1:{port}/ws_live", max_size=None) as ws:
        p = FakePage(ws)
        rd = asyncio.create_task(p.reader())
        await ws.send(json.dumps({"type": "start"}))
        mic = asyncio.create_task(p.mic())
        await p.wait_reply_done(-1)
        for name, pcm, special in clips:
            if p.ended.is_set():
                res["steps"].append({"step": name, "skipped": "conversation already ended"}); continue
            row = {"step": name, "seconds": round(len(pcm) / 32000, 1)}
            if special == "barge":
                # wait for the bot to be speaking, 1.2 s in, then talk over it
                t = time.perf_counter()
                while not p.bot_playing() and time.perf_counter() - t < 20:
                    await asyncio.sleep(0.05)
                # the bot is not talking yet (it waits for us): say something short first to get a reply
                if not p.bot_playing():
                    t_mark = p.now()
                    await p.say(utterance(["আপনার প্রিয় খাবার নিয়ে একটা লম্বা গল্প বলুন তো।"], "bn"))
                    t = time.perf_counter()
                    while not any(ta > t_mark for ta, _ in p.first_audio) and time.perf_counter() - t < 20:
                        await asyncio.sleep(0.05)
                    await asyncio.sleep(1.2)
                tid = p.first_audio[-1][1]
                played_ms = int((p.now() - p.play_start[tid]) * 1000)
                p.cut.add(tid)
                p.play_until = p.now()                   # page: stop playback at once
                await ws.send(json.dumps({"type": "barge", "turn": tid, "played_ms": played_ms}))
                row.update(cut_turn=tid, played_ms=played_ms)
                n_before = len(p.msgs)
                end = await p.say(pcm, force=True)
            else:
                n_before = len(p.msgs)
                end = await p.say(pcm)
            row["speech_end_t"] = round(end, 2)
            ok = await p.wait_reply_done(end)
            first = next((ta for ta, _ in p.first_audio if ta > end), None)
            row["felt_wait_s"] = round(first - end, 2) if first else None
            new = p.msgs[n_before:]
            turns = [m for m in new if m["type"] == "turn"]
            # a reply that started BEFORE the speech ended = the bot cut the person off
            row["cut_off"] = any(ta < end and ta > end - len(pcm) / 32000 for ta, _ in p.first_audio)
            if special == "barge":
                row["stale_pieces_dropped_by_page"] = p.dropped.get(row["cut_turn"], 0)
                row["server_interrupted"] = any(m["type"] == "interrupted" for m in new)
            await asyncio.sleep(3.5)                     # let the stage-2 checker report the turn
            new = p.msgs[n_before:]
            turns = [m for m in new if m["type"] in ("turn", "bot_line")]
            row["dropped_turn_messages"] = [m.get("label") for m in new if m["type"] == "bot_line"]
            row["turns"] = [{k: m.get(k) for k in ("type", "turn", "heard", "said", "flag", "interrupted", "events", "timing", "label")}
                            for m in turns]
            row["reply_finished"] = ok
            res["steps"].append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "turns"}, ensure_ascii=False), flush=True)
            for tm in row["turns"]:
                print("   ", json.dumps(tm, ensure_ascii=False)[:400], flush=True)
            if drop and "drop" not in res:               # after the first step: break the connection on purpose
                res["drop"] = await drop_and_wait(ws, p)
                print("DROP:", json.dumps(res["drop"], ensure_ascii=False), flush=True)
                await asyncio.sleep(1.0)
        try:
            await asyncio.wait_for(p.ended.wait(), 15)
        except asyncio.TimeoutError:
            await ws.send(json.dumps({"type": "end"}))
            await asyncio.wait_for(p.ended.wait(), 15)
        summ = next(m for m in p.msgs if m["type"] == "ended")
        res["ended"] = {"stop_reason": summ.get("stop_reason"), "latency": summ["summary"].get("latency"),
                        "turns": summ["summary"].get("turns"), "events": summ["summary"].get("events"),
                        "session_id": summ["summary"].get("session_id"),
                        "person_speech_s": summ["summary"].get("person_speech_s")}
        res["notices"] = [m for m in p.msgs if m["type"] in ("notice", "error")]
        mic.cancel(); rd.cancel()
    waits = [s["felt_wait_s"] for s in res["steps"] if s.get("felt_wait_s") is not None]
    res["felt_wait_median_s"] = sorted(waits)[len(waits) // 2] if waits else None
    OUT.mkdir(exist_ok=True)
    f = OUT / f"handsfree_{time.strftime('%Y%m%d_%H%M')}.json"
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("ended:", json.dumps(res["ended"], ensure_ascii=False)[:600])
    print("felt waits:", waits, "median", res["felt_wait_median_s"], "| saved", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7863)
    ap.add_argument("--drop", action="store_true",
                    help="after step 1, break the Gemini connection on purpose (server needs CHATBOT_TEST_HOOKS=1)")
    a = ap.parse_args()
    asyncio.run(main(a.port, a.drop))
