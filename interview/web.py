"""
Voice page for the interview engine (D25) with our own design (no Gradio).  Runs on this Mac only.

  cd chatbot && .venv/bin/python -m interview.web      -> open http://127.0.0.1:7861

How it works (simple):
  - The page (interview/web/index.html) records the answer in the browser (webm/opus) and POSTs it here.
  - We convert it with ffmpeg to 16 kHz mono PCM and call the SAME engine as the terminal test:
    Interview.answer_audio().  The reply comes back as text + voice (WAV, base64) + session stats (D33).
  - The page plays the voice, animates the orb, and shows the conversation, session panel and summary.
  - FastAPI runs on one event loop, so the engine's live connection simply stays open between requests.
    A lock makes sure only one turn runs at a time.  One conversation at a time (local use).
  - Robustness round (D28/D29, 26 Nov): observer captions (/api/translate, Hindi or English), silent/short
    recordings caught here without calling Gemini, per-stage timing in every reply, what the code decided
    (not Bengali / did not make sense / danger) sent to the page, computer voice in Bengali, Hindi or English.
FICTIONAL data only (free-tier API).  Fallback page: interview/page.py (Gradio).
"""
import array, asyncio, base64, io, json, math, os, struct, subprocess, time, wave, zipfile
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response

from google import genai

from interview.session import Interview
from interview.handsfree import HandsFree, SILENCE_MS
from interview.prompts import TOPICS
from interview.captions import translate
from interview.recorder import SESSIONS_DIR, SAFE_ID, SAFE_NAME
from interview.run_interview import load_key, speak_to_pcm16k, has_computer_voice

HERE = Path(__file__).resolve().parent
app = FastAPI()
LOCK = asyncio.Lock()
STATE = {"iv": None}
CAPTION_CLIENT = {"c": None}
VOICES = {"bn": "Piya", "hi": "Lekha", "en": "Rishi"}   # macOS voices, for testing without a speaker
MIN_SECONDS = 0.5                                       # shorter than this = not an answer
SILENCE_RMS = 60                                        # 16-bit level; quieter than this = nothing was said


def pcm_check(pcm):
    """Catch empty / too short / silent recordings HERE: no API call, instant, clear message (edge cases E1, E2)."""
    seconds = len(pcm) / 32000
    if seconds < MIN_SECONDS:
        return f"That recording was too short ({seconds:.1f} s). Keep the mic on while you speak."
    samples = array.array("h", pcm[: len(pcm) // 2 * 2])
    rms = math.sqrt(sum(s * s for s in samples[::4]) / max(1, len(samples[::4])))
    if rms < SILENCE_RMS:
        return "I could not hear anything. Please check the microphone and speak a little louder."
    return None


def wav_b64(pcm24k):
    """Gemini's reply voice (24 kHz mono 16-bit PCM) -> WAV file -> base64 text for the page."""
    if not pcm24k:
        return None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm24k)
    return base64.b64encode(buf.getvalue()).decode()


def to_pcm16k(data):
    """Browser recording (webm/opus or any format ffmpeg reads) -> 16 kHz mono 16-bit PCM."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ar", "16000", "-ac", "1", "pipe:1"],
                       input=data, capture_output=True, check=True)
    return r.stdout


def topics_meta():
    return [{"id": k, "en": en, "personal": personal} for k, (en, _, personal) in TOPICS.items()]


def error(msg, code=502):
    return JSONResponse({"error": msg}, status_code=code)


async def close():
    iv, STATE["iv"] = STATE["iv"], None
    if iv:
        if not iv.done:                               # abandoned (restart / new conversation): still keep the recordings
            iv.stop_reason = iv.stop_reason or "left before the end"
            iv.finish_recording()
        try:
            await iv.__aexit__(None, None, None)
        except Exception:
            pass


async def turn(pcm, via=None, t_req=None, prep_s=None, original=None, content_type=None, source="mic"):
    """One answer -> engine -> reply (+ closing and summary when the engine decides to stop)."""
    iv = STATE["iv"]
    if iv is None or iv.done:
        return error("No conversation is running. Press Start", 409)
    try:
        r = await iv.answer_audio(pcm, original=original, content_type=content_type, source=source)
    except asyncio.TimeoutError:
        return error("The assistant took too long to answer (free tier busy). Please answer again.", 504)
    except Exception as e:
        return error(f"The assistant did not answer ({type(e).__name__})")
    out = {"heard": r["heard"], "said": r["said"], "stats": r["stats"],
           "turn": iv.turn_no, "done": r["done"], "via": via, "events": r["events"], "language": r["language"],
           "kind": r["kind"], "ignored": r["ignored"], "danger": r["danger"], "replaced": r["replaced"],
           "profile": r.get("profile")}
    audio = r["audio"]
    if r["done"]:
        out.update(closing=r["closing"], summary=r["summary"], stop_reason=iv.stop_reason)
        audio += r["closing_audio"]
        await close()
    out["audio"] = wav_b64(audio)
    timing = dict(r.get("timing") or {})
    if prep_s is not None:
        timing["prep_s"] = prep_s                     # ffmpeg / computer voice on our side
    if t_req is not None:
        timing["server_total_s"] = round(time.perf_counter() - t_req, 2)
    out["timing"] = timing
    return out


@app.get("/")
async def index():
    """demo_conversational: the same page; hands-free by default, ?mode=ptt = push-to-talk (decided in the page)."""
    return FileResponse(HERE / "web" / "index.html")


@app.get("/api/topics")
async def topics():
    return {"topics": topics_meta()}


@app.post("/api/start")
async def start():
    async with LOCK:
        await close()
        try:
            t0 = time.perf_counter()
            iv = Interview(load_key(), log_name="web_chat")
            await iv.__aenter__()
            connect_s = round(time.perf_counter() - t0, 2)     # opening the Gemini Live connection
            STATE["iv"] = iv
            r = await iv.start()
        except Exception as e:
            await close()
            return error(f"Could not connect to the assistant ({type(e).__name__})")
    timing = dict(r.get("timing") or {}, connect_s=connect_s)
    return {"said": r["said"], "audio": wav_b64(r["audio"]), "stats": r["stats"], "timing": timing,
            "session_id": iv.session_id}


@app.post("/api/page_timing")
async def page_timing(request: Request):
    """The wait the PERSON felt, measured in the browser (finished speaking -> bot's voice starts).  Saved next to the
    recording as page_timing.jsonl, so latency is measured from real use, not only on the server."""
    body = await request.json()
    d = session_dir(str(body.get("session_id") or ""))
    if d is None:
        return error("No such session", 404)
    row = {k: body.get(k) for k in ("turn", "felt_s", "request_s", "decode_s", "via", "kind")}
    with open(d / "page_timing.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"ok": True}


@app.post("/api/answer")
async def answer(request: Request):
    t_req = time.perf_counter()
    data = await request.body()
    if len(data) < 1000:
        return error("That recording was too short", 400)
    try:
        pcm = await asyncio.to_thread(to_pcm16k, data)
    except subprocess.CalledProcessError:
        return error("Could not read the recording", 400)
    problem = pcm_check(pcm)
    if problem:
        return error(problem, 400)
    prep = round(time.perf_counter() - t_req, 2)
    async with LOCK:
        return await turn(pcm, t_req=t_req, prep_s=prep, original=data,
                          content_type=request.headers.get("content-type"), source="mic")


@app.post("/api/answer_tts")
async def answer_tts(request: Request):
    """Backup when nobody speaks Bengali: the Mac Bengali voice speaks the text, and that AUDIO is sent."""
    t_req = time.perf_counter()
    body = await request.json()
    text = (body.get("text") or "").strip()
    lang = body.get("voice") if body.get("voice") in VOICES else "bn"
    if not text:
        return error("Type a sentence first", 400)
    if not has_computer_voice():
        return error("The computer voice works only on macOS. Use the microphone.", 501)
    pcm = await asyncio.to_thread(speak_to_pcm16k, text, VOICES[lang])
    prep = round(time.perf_counter() - t_req, 2)
    async with LOCK:
        if STATE["iv"]:
            STATE["iv"]._note("computer_voice_text", {"text": text, "voice": VOICES[lang]})   # log what was typed
        via = "computer voice" + ("" if lang == "bn" else f" ({'Hindi' if lang == 'hi' else 'English'})")
        return await turn(pcm, via=via, t_req=t_req, prep_s=prep, source=f"computer voice ({VOICES[lang]})")


# ---------- recordings (step 2, D34): served by strict name only, no path tricks ----------
def session_dir(sid):
    if not SAFE_ID.match(sid or ""):
        return None
    d = SESSIONS_DIR / sid
    return d if d.is_dir() else None


@app.get("/api/session/{sid}/file/{name}")
async def session_file(sid: str, name: str):
    d = session_dir(sid)
    if d is None or not SAFE_NAME.match(name) or not (d / name).is_file():
        return error("No such recording", 404)
    return FileResponse(d / name)


@app.get("/api/session/{sid}/zip")
async def session_zip(sid: str):
    """Everything from one conversation in one file (to hand over to the lab)."""
    d = session_dir(sid)
    if d is None:
        return error("No such session", 404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()):
            if f.is_file() and SAFE_NAME.match(f.name):
                z.write(f, f"{sid}/{f.name}")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="session_{sid}.zip"'})


@app.post("/api/translate")
async def translate_api(request: Request):
    """Observer captions (D28): {"texts": [...], "lang": "hi"|"en"} -> {"captions": [...]}.  Runs outside the
    conversation lock, in parallel with the voice playing; on failure the page simply shows no caption."""
    body = await request.json()
    texts = [str(t or "") for t in (body.get("texts") or [])][:40]
    lang = body.get("lang", "hi")
    if lang not in ("hi", "en"):
        return error("lang must be hi or en", 400)
    if CAPTION_CLIENT["c"] is None:
        CAPTION_CLIENT["c"] = genai.Client(api_key=load_key(), http_options={"api_version": "v1beta"})
    try:
        return {"captions": await translate(CAPTION_CLIENT["c"], texts, lang)}
    except Exception as e:
        return error(f"Captions unavailable ({type(e).__name__})")


@app.get("/api/info")
async def info():
    return {"computer_voice": has_computer_voice()}


@app.post("/api/end")
async def end():
    async with LOCK:
        await close()
    return {"ok": True}


# ---------- streaming (D37): one live connection per page ----------
# page -> server: {"type":"start"} | {"type":"answer","mime":...} followed by one binary message (the recording)
#                 | {"type":"answer_tts","text":...,"voice":...} | {"type":"end"}
# server -> page: binary messages = pieces of the bot's voice (24 kHz 16-bit mono PCM), as early as safely possible
#                 (held until the safety gate allows), then ONE json message: started / result / error / ended
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    alive = {"ok": True}

    async def send_audio(piece):
        """Never raises: a closed page must not look like a Gemini failure to the engine (that would reconnect)."""
        if alive["ok"] and piece:
            try:
                await ws.send_bytes(piece)
            except Exception:
                alive["ok"] = False

    async def send_json(obj):
        if alive["ok"]:
            try:
                await ws.send_json(obj)
            except Exception:
                alive["ok"] = False

    async def ws_turn(pcm, via=None, t_req=None, prep_s=None, original=None, content_type=None, source="mic"):
        iv = STATE["iv"]
        if iv is None or iv.done:
            return await send_json({"type": "error", "status": 409, "error": "No conversation is running. Press Start"})
        try:
            r = await iv.answer_audio(pcm, original=original, content_type=content_type, source=source, stream=send_audio)
        except asyncio.TimeoutError:
            return await send_json({"type": "error", "status": 504,
                                    "error": "The assistant took too long to answer (free tier busy). Please answer again."})
        except Exception as e:
            return await send_json({"type": "error", "status": 502, "error": f"The assistant did not answer ({type(e).__name__})"})
        out = {"type": "result", "heard": r["heard"], "said": r["said"], "stats": r["stats"], "turn": iv.turn_no,
               "done": r["done"], "via": via, "events": r["events"], "language": r["language"], "kind": r["kind"],
               "ignored": r["ignored"], "danger": r["danger"], "replaced": r["replaced"], "profile": r.get("profile"),
               "streamed": r.get("streamed")}
        if r["done"]:
            out.update(closing=r["closing"], summary=r["summary"], stop_reason=iv.stop_reason)
            await close()
        timing = dict(r.get("timing") or {})
        if prep_s is not None:
            timing["prep_s"] = prep_s
        if t_req is not None:
            timing["server_total_s"] = round(time.perf_counter() - t_req, 2)
        out["timing"] = timing
        await send_json(out)

    pending = None
    try:
        while alive["ok"]:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                m = json.loads(msg["text"])
                kind = m.get("type")
                if kind == "start":
                    async with LOCK:
                        await close()
                        try:
                            t0 = time.perf_counter()
                            iv = Interview(load_key(), log_name="web_chat")
                            await iv.__aenter__()
                            connect_s = round(time.perf_counter() - t0, 2)
                            STATE["iv"] = iv
                            r = await iv.start()
                        except Exception as e:
                            await close()
                            await send_json({"type": "error", "status": 502,
                                             "error": f"Could not connect to the assistant ({type(e).__name__})"})
                            continue
                    await send_audio(r["audio"])
                    await send_json({"type": "started", "said": r["said"], "stats": r["stats"], "session_id": iv.session_id,
                                     "timing": dict(r.get("timing") or {}, connect_s=connect_s)})
                elif kind == "answer":
                    pending = m                       # the recording follows as a binary message
                elif kind == "answer_tts":
                    t_req = time.perf_counter()
                    text = (m.get("text") or "").strip()
                    lang = m.get("voice") if m.get("voice") in VOICES else "bn"
                    if not text or not has_computer_voice():
                        await send_json({"type": "error", "status": 400, "error": "Type a sentence first (computer voice: macOS only)"})
                        continue
                    pcm = await asyncio.to_thread(speak_to_pcm16k, text, VOICES[lang])
                    prep = round(time.perf_counter() - t_req, 2)
                    async with LOCK:
                        if STATE["iv"]:
                            STATE["iv"]._note("computer_voice_text", {"text": text, "voice": VOICES[lang]})
                        via = "computer voice" + ("" if lang == "bn" else f" ({'Hindi' if lang == 'hi' else 'English'})")
                        await ws_turn(pcm, via=via, t_req=t_req, prep_s=prep, source=f"computer voice ({VOICES[lang]})")
                elif kind == "end":
                    async with LOCK:
                        await close()
                    await send_json({"type": "ended"})
            elif msg.get("bytes") is not None and pending is not None:
                t_req = time.perf_counter()
                data, mime, pending = msg["bytes"], pending.get("mime"), None
                if len(data) < 1000:
                    await send_json({"type": "error", "status": 400, "error": "That recording was too short"})
                    continue
                try:
                    pcm = await asyncio.to_thread(to_pcm16k, data)
                except subprocess.CalledProcessError:
                    await send_json({"type": "error", "status": 400, "error": "Could not read the recording"})
                    continue
                problem = pcm_check(pcm)
                if problem:
                    await send_json({"type": "error", "status": 400, "error": problem})
                    continue
                prep = round(time.perf_counter() - t_req, 2)
                async with LOCK:
                    await ws_turn(pcm, t_req=t_req, prep_s=prep, original=data, content_type=mime, source="mic")
    except WebSocketDisconnect:
        pass


# ---------- hands-free (D40): the microphone streams continuously; Gemini notices turn ends ----------
# page -> server: binary = microphone, 16 kHz mono 16-bit PCM (small pieces, only when the page lets it through)
#                 json {"type":"start"} | {"type":"barge","turn":id,"played_ms":ms} (person talked over the bot)
#                 | {"type":"played","turn":id,"played_ms":ms} (after Gemini's own interruption)
#                 | {"type":"tts","text":...,"voice":"bn|hi|en"} (computer voice, for testing) | {"type":"end"}
# server -> page: binary = 4-byte turn id (little-endian) + reply voice (24 kHz mono 16-bit PCM)
#                 json started / person_speaking / heard_partial / thinking / interrupted / turn / bot_line /
#                 tts_done / notice / error / ended
@app.websocket("/ws_live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    alive = {"ok": True}
    me = {"hf": None, "tts": None}

    async def out_audio(turn_id, pcm):
        if alive["ok"] and pcm:
            try:
                await ws.send_bytes(struct.pack("<I", turn_id) + pcm)
            except Exception:
                alive["ok"] = False

    async def out_json(obj):
        if alive["ok"]:
            try:
                await ws.send_json(obj)
            except Exception:
                alive["ok"] = False
        if obj.get("type") == "ended" and STATE["iv"] is me["hf"]:
            asyncio.ensure_future(close())

    async def speak_tts(hf, text, lang):
        """Computer voice in place of the microphone (the page pauses its mic meanwhile), streamed at real speed,
        then 2 s of silence so Gemini notices the end of the turn."""
        pcm = await asyncio.to_thread(speak_to_pcm16k, text, VOICES[lang])
        hf.input_source = f"computer voice ({VOICES[lang]})"
        hf._note("computer_voice_text", {"text": text, "voice": VOICES[lang]})
        pcm += b"\x00\x00" * 32000
        t_next = time.perf_counter()
        for i in range(0, len(pcm), 640):
            await hf.feed(pcm[i:i + 640])
            t_next += 0.02
            await asyncio.sleep(max(0, t_next - time.perf_counter()))
        hf.input_source = "mic"
        await out_json({"type": "tts_done"})

    try:
        while alive["ok"]:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            hf = me["hf"]
            if msg.get("bytes") is not None:
                if hf is not None and STATE["iv"] is hf:
                    await hf.feed(msg["bytes"])
                continue
            if not msg.get("text"):
                continue
            m = json.loads(msg["text"])
            kind = m.get("type")
            if kind == "start":
                async with LOCK:
                    await close()
                    try:
                        t0 = time.perf_counter()
                        hf = HandsFree(load_key(), out_audio, out_json)
                        await hf.__aenter__()
                        connect_s = round(time.perf_counter() - t0, 2)
                        STATE["iv"], me["hf"] = hf, hf
                        r = await hf.start()
                    except Exception as e:
                        await close()
                        await out_json({"type": "error", "error": f"Could not connect to the assistant ({type(e).__name__})"})
                        continue
                await out_json({"type": "started", "said": r["said"], "stats": r["stats"], "session_id": hf.session_id,
                                "silence_ms": SILENCE_MS, "timing": {"connect_s": connect_s}})
            elif hf is None:
                await out_json({"type": "error", "error": "No conversation is running. Press Start"})
            elif kind == "barge":
                hf.barge(int(m.get("turn", -1)), m.get("played_ms"))
            elif kind == "played":
                hf.played(int(m.get("turn", -1)), m.get("played_ms"))
            elif kind == "tts":
                text = (m.get("text") or "").strip()
                lang = m.get("voice") if m.get("voice") in VOICES else "bn"
                if text and has_computer_voice() and not (me["tts"] and not me["tts"].done()):
                    me["tts"] = asyncio.create_task(speak_tts(hf, text, lang))
            elif kind == "end":
                if not hf.done:
                    await hf.end()
            elif kind == "test_hindi" and os.environ.get("CHATBOT_TEST_HOOKS") == "1":
                hf._test_hindi = True                    # lang_test --guard only: next reply is told to be Hindi
            elif kind == "test_drop" and os.environ.get("CHATBOT_TEST_HOOKS") == "1":
                await hf.drop_for_test(m.get("mode", "expired"))   # test only: simulate a dropped Gemini connection
    except WebSocketDisconnect:
        pass
    finally:
        alive["ok"] = False
        if me["hf"] is not None and STATE["iv"] is me["hf"]:
            await close()


# ---------- phones (D47): https with a certificate we make ourselves, only when HTTPS=1 ----------
# Phones allow the microphone only on https pages (localhost is the one exception), so a phone on the same Wi-Fi needs
# https.  The certificate is self-signed: the phone warns once ("not private"), the person taps Advanced -> Proceed.
CERT_DIR = HERE / "out" / "cert"                        # git-ignored (out/): the private key never leaves this laptop


def lan_ip():
    """This laptop's address on the Wi-Fi.  connect() on a UDP socket sends no packet: it only asks the OS which
    network interface it would use."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def ensure_cert(ip):
    """Make (once) a self-signed certificate for localhost + this laptop's Wi-Fi address; remade if the address changed."""
    key, crt, ips = CERT_DIR / "key.pem", CERT_DIR / "cert.pem", CERT_DIR / "ips.txt"
    want = " ".join(sorted({"127.0.0.1"} | ({ip} if ip else set())))
    if key.exists() and crt.exists() and ips.exists() and ips.read_text().strip() == want:
        return key, crt
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    san = ",".join(["DNS:localhost"] + [f"IP:{x}" for x in want.split()])
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825", "-subj",
                    "/CN=bengali-chat-local", "-addext", f"subjectAltName={san}", "-keyout", str(key), "-out", str(crt)],
                   check=True, capture_output=True)
    key.chmod(0o600)
    ips.write_text(want)
    return key, crt


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7861"))       # PORT=7862 for a second copy (tests) next to a running one
    if os.environ.get("HTTPS") == "1":               # phones (D47): reachable on the Wi-Fi, https
        ip = lan_ip()
        key, crt = ensure_cert(ip)
        print(f"Laptop: https://localhost:{port}", flush=True)
        print(f"Phone (same Wi-Fi): https://{ip}:{port}" if ip else "No Wi-Fi address found: is the laptop online?", flush=True)
        print("The phone warns that the certificate is not trusted (we made it ourselves). "
              "Chrome: Advanced -> Proceed.  iPhone Safari: Show Details -> visit this website.", flush=True)
        uvicorn.run(app, host="0.0.0.0", port=port, ssl_keyfile=str(key), ssl_certfile=str(crt), log_level="warning")
    else:
        print(f"Open http://127.0.0.1:{port}")
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
