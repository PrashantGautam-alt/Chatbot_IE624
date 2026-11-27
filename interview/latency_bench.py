"""
Latency benchmark (quick wins, 26 Nov): acts like the page against a RUNNING server and measures how long the person
waits.  Same answers every time, so "before" and "after" a change can be compared fairly.

  1. start a server:   PORT=7862 .venv/bin/python -m interview.web
  2. run:              .venv/bin/python -m interview.latency_bench --port 7862 --sessions 3 --label before

Measures per session: Start -> greeting received (connect + greeting); per answer: audio sent -> reply received
(what the page waits for before it can play).  The page itself adds decoding (~0.1 s, measured in the browser:
page_timing.jsonl).  Answers are pre-recorded Mac Bengali voice (Piya), FICTIONAL, sent as WAV like a recording.
Report: interview/test_results/latency_bench_<label>_<stamp>.md
"""
import argparse, asyncio, io, json, statistics, time, urllib.request, wave
from pathlib import Path

from interview.run_interview import speak_to_pcm16k

ANSWERS = ["ভালোই কাটছে, আজ সকালে বাজারে গিয়েছিলাম, অনেক ভিড় ছিল।",
           "বাজার থেকে মাছ আর সবজি কিনেছি, বিকেলে মা রান্না করবেন।",
           "আমার সবচেয়ে প্রিয় খাবার হল সর্ষে ইলিশ, মায়ের হাতে খুব ভালো হয়।",
           "ছুটির দিনে বন্ধুদের সাথে নদীর ধারে হাঁটতে যাই।"]
RESULTS = Path(__file__).resolve().parent / "test_results"


def wav(pcm):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm)
    return b.getvalue()


def post(base, path, data=None, ctype=None, timeout=120):
    req = urllib.request.Request(base + path, data=data if data is not None else b"", method="POST",
                                 headers={"Content-Type": ctype} if ctype else {})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read())
    return body, round(time.perf_counter() - t, 2)


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


async def ws_session(port, clips):
    """Streaming mode (D37): like the page over the WebSocket.  Wait = answer sent -> FIRST audio piece arrives
    (the moment the page can start playing); also answer sent -> result message (reply complete)."""
    import websockets
    starts, firsts, fulls, server = [], [], [], []
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
        async def one(send):
            t = time.perf_counter()
            await send()
            first = None
            while True:
                m = await ws.recv()
                if isinstance(m, (bytes, bytearray)):
                    if first is None:
                        first = round(time.perf_counter() - t, 2)
                    continue
                return first, round(time.perf_counter() - t, 2), json.loads(m)
        first, full, r = await one(lambda: ws.send(json.dumps({"type": "start"})))
        starts.append(first if first is not None else full)
        print(f"  start: first audio {first} s, started msg {full} s", flush=True)
        for i, clip in enumerate(clips, 1):
            async def send(c=clip):
                await ws.send(json.dumps({"type": "answer", "mime": "audio/wav"}))
                await ws.send(c)
            first, full, r = await one(send)
            if r.get("type") == "error":
                print(f"  answer {i}: ERROR {r.get('error')}"); continue
            firsts.append(first if first is not None else full); fulls.append(full); server.append(r.get("timing") or {})
            print(f"  answer {i}: first audio {first} s, reply complete {full} s (released at {r['timing'].get('released_s')} s, "
                  f"streamed={r.get('streamed')})", flush=True)
            if r.get("done"):
                break
        await ws.send(json.dumps({"type": "end"}))
    return starts, firsts, fulls, server


def main(a):
    base = f"http://127.0.0.1:{a.port}"
    if a.ws:
        clips = [wav(speak_to_pcm16k(t, "Piya")) for t in ANSWERS]
        S, F, C, srv = [], [], [], []
        for s in range(a.sessions):
            print(f"session {s + 1} (WebSocket streaming)", flush=True)
            st, fi, fu, sv = asyncio.run(ws_session(a.port, clips))
            S += st; F += fi; C += fu; srv += sv
        rel = sum(1 for x in srv if x.get("released_s") is not None)
        lines = [f"# Latency benchmark (streaming): {a.label}, {time.strftime('%Y-%m-%d %H:%M')}", "",
                 f"{a.sessions} sessions × up to {len(ANSWERS)} answers over the WebSocket (port {a.port}); free-tier Gemini.", "",
                 "| Measure | median | slowest (p95) | n |", "|---|---|---|---|",
                 f"| Start → first greeting audio | {statistics.median(S):.2f} s | {pct(S, .95):.2f} s | {len(S)} |",
                 f"| **Answer sent → first reply audio (can start playing)** | **{statistics.median(F):.2f} s** | {pct(F, .95):.2f} s | {len(F)} |",
                 f"| Answer sent → reply complete | {statistics.median(C):.2f} s | {pct(C, .95):.2f} s | {len(C)} |",
                 f"| Turns released early (streamed) | {rel}/{len(srv)} | | |", ""]
        RESULTS.mkdir(exist_ok=True)
        out = RESULTS / f"latency_bench_{a.label}_{time.strftime('%Y%m%d_%H%M')}.md"
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n" + "\n".join(lines[4:]) + f"\nReport: {out}")
        return
    clips = [wav(speak_to_pcm16k(t, "Piya")) for t in ANSWERS]
    starts, waits, server = [], [], []
    for s in range(a.sessions):
        r, t = post(base, "/api/start")
        starts.append(t)
        print(f"session {s + 1}: start {t} s (connect {r['timing'].get('connect_s')} s, greeting cached: "
              f"{r['timing'].get('greeting_cached')})", flush=True)
        for i, clip in enumerate(clips, 1):
            r, t = post(base, "/api/answer", clip, "audio/wav")
            waits.append(t)
            server.append(r.get("timing") or {})
            print(f"  answer {i}: waited {t} s  (gemini first audio {r['timing'].get('first_audio_s')} s, full reply "
                  f"{r['timing'].get('reply_s')} s, checker wait {r['timing'].get('check_wait_s')} s)", flush=True)
            if r.get("done"):
                break
        post(base, "/api/end")
    first = [x.get("first_audio_s") for x in server if x.get("first_audio_s") is not None]
    lines = [f"# Latency benchmark: {a.label}, {time.strftime('%Y-%m-%d %H:%M')}", "",
             f"{a.sessions} sessions × up to {len(ANSWERS)} answers, Mac Bengali voice sent as WAV to the running server "
             f"(port {a.port}); free-tier Gemini. Small sample: compare medians, not single runs.", "",
             "| Measure | median | slowest (p95) | n |", "|---|---|---|---|",
             f"| Start → greeting received | {statistics.median(starts):.2f} s | {pct(starts, .95):.2f} s | {len(starts)} |",
             f"| Answer sent → reply received (the wait before the bot can speak) | {statistics.median(waits):.2f} s | {pct(waits, .95):.2f} s | {len(waits)} |",
             f"| …of which Gemini's first audio was ready after | {statistics.median(first):.2f} s | {pct(first, .95):.2f} s | {len(first)} |",
             "", "The gap between 'first audio ready' and 'reply received' is the time spent waiting for the complete "
             "reply: what streaming would remove."]
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"latency_bench_{a.label}_{time.strftime('%Y%m%d_%H%M')}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[4:]) + f"\n\nReport: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7862)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--label", default="run")
    ap.add_argument("--ws", action="store_true", help="streaming mode over the WebSocket (D37)")
    main(ap.parse_args())
