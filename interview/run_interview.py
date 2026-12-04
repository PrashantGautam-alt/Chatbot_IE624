"""
Run one conversation in the terminal (D33: open-ended chat).  FICTIONAL test answers only.

  # answers spoken by the Mac's Bengali voice (Piya), one line = one push-to-talk turn
  .venv/bin/python -m interview.run_interview --script interview/scenarios/theft.txt --voice
  # same answers sent as text (fast debugging; the product itself is voice-only)
  .venv/bin/python -m interview.run_interview --script interview/scenarios/theft.txt

Prints each turn, saves the summary JSON and the bot's voice (all turns) in interview/out/.
"""
import argparse, asyncio, json, os, shutil, subprocess, sys, tempfile, wave
from pathlib import Path

from interview.session import Interview, OUT_DIR

CHATBOT_DIR = Path(__file__).resolve().parent.parent


def load_key():
    """GEMINI_API_KEY from the environment, else from chatbot/.env (git-ignored; never commit a key)."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    env = CHATBOT_DIR / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("No GEMINI_API_KEY: put it in chatbot/.env (see chatbot/.env.example) or set the environment variable")


def has_computer_voice():
    return shutil.which("say") is not None


def speak_to_pcm16k(text, voice="Piya"):
    """Mac voice (Piya = Bengali, Lekha = Hindi, Rishi = Indian English) -> 16 kHz mono PCM.
    Stands in for a person pressing the mic button.  macOS only."""
    if not has_computer_voice():
        raise RuntimeError("The computer voice needs macOS ('say' command); use the microphone instead")
    with tempfile.TemporaryDirectory() as d:
        aiff = Path(d) / "a.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(aiff), "-f", "s16le", "-ar", "16000", "-ac", "1", "-"],
                           capture_output=True, check=True)
        return r.stdout


async def main(a):
    answers = [l.strip() for l in Path(a.script).read_text(encoding="utf-8").splitlines()
               if l.strip() and not l.startswith("#")]
    name = Path(a.script).stem + ("_voice" if a.voice else "_text")
    bot_audio = bytearray()
    async with Interview(load_key(), log_name=name) as iv:
        r = await iv.start()
        bot_audio += r["audio"]
        print(f"\nBOT  : {r['said']}")
        for ans in answers:
            print(f"\nPERSON (script): {ans}")
            r = await (iv.answer_audio(speak_to_pcm16k(ans), source="computer voice (Piya)") if a.voice else iv.answer_text(ans))
            bot_audio += r["audio"]
            if a.voice:
                print(f"  heard: {r['heard']}")
            if r["said"]:
                print(f"BOT  : {r['said']}")
            if r.get("events"):
                print(f"  code: {'; '.join(r['events'])}")
            st = r["stats"]
            print(f"  topic: {st['topic']} | person speech {st['person_speech_s']} s | personal ok: {st['personal_ok']} | phase: {st['phase']}")
            print(f"  timing: {r.get('timing')}")
            if r["done"]:
                bot_audio += r["closing_audio"]
                print(f"\nBOT  : {r['closing']}\n\n=== STOPPED: {iv.stop_reason} after {iv.turn_no} turns ===")
                break
        else:
            print("\n(script ran out of answers before the interview finished)")
        s = iv.summary()
        log_path = iv.log_path
    print("\n=== SESSION SUMMARY ===")
    for k in ("duration_s", "turns", "ended_because", "person_speech_s", "bot_speech_s", "person_share", "topics",
              "personal_questions_ok", "answer_languages", "person"):
        print(f"  {k}: {s[k]}")
    if iv.recorder:
        print(f"  recordings: {iv.recorder.dir}")
    out = OUT_DIR / (log_path.stem + "_summary.json")
    out.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    wav = OUT_DIR / (log_path.stem + "_bot.wav")
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(bytes(bot_audio))
    print(f"\nsummary: {out}\nbot voice: {wav}\nlog: {log_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, help="text file, one answer per line")
    ap.add_argument("--voice", action="store_true", help="speak each answer with the Mac Bengali voice and send audio")
    asyncio.run(main(ap.parse_args()))
