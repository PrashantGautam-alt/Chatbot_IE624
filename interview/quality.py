"""
Recording-quality flags (D35, step 3).  Mentor: "ASR quality metrics, preferably telling if too much surrounding noise
or multiple persons are there".  Research use needs clean, single-speaker recordings.

1. noise_metrics(pcm16k)   - from the audio itself, instant, no AI, no install:
     cut the audio into 20 ms frames, measure each frame's loudness (dB);
     background level = the quiet frames between words (10th percentile), voice level = the loud frames (95th);
     SNR estimate = voice - background (dB).  Also: clipping (shouting into the mic) and too-quiet speech.
2. judge_audio(client, pcm16k) - Gemini text model listens: how many different voices, background voices, noise.
3. transcript_agreement(a, b) - two independent transcripts of the same audio; character error rate between them.
   Gemini gives no confidence score, so disagreement is our sign of shaky recognition.
Thresholds come from the calibration run on clips with known answers (interview/quality_eval.py), not guesses.
"""
import array, io, json, math, unicodedata, wave

FRAME = 320                      # samples = 20 ms at 16 kHz
CLIP_LEVEL = 32000               # |sample| at or above this counts as clipped (16-bit max is 32767)
DIGITAL_SILENCE_DB = -90.0       # frames quieter than this are digital zeros (padding, our 0.5 s joins), not the room:
                                 # first calibration run read every padded clip as "106 dB clean" because of them
# calibrated on synthetic clips (see quality_eval report); revisit with real recordings
SNR_CLEAN = 25.0                 # estimated SNR >= this: clean
SNR_NOISY = 15.0                 # estimated SNR < this: noisy ("some noise" in between)
TOO_QUIET_DBFS = -42.0           # voice level below this: too quiet / far from the mic
CLIPPED_SHARE = 0.002            # more than 0.2 % clipped samples: distorted


def _db(power):
    return 10 * math.log10(power) if power > 1e-9 else -120.0


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def noise_metrics(pcm16k):
    """Loudness statistics of 16 kHz mono 16-bit PCM.  Levels in dBFS (0 = loudest possible)."""
    s = array.array("h", pcm16k[: len(pcm16k) // 2 * 2])
    n = len(s)
    if n < FRAME * 5:
        return {"seconds": round(n / 16000, 2), "snr_db": None, "label": "too short"}
    full = 32768.0 ** 2
    frames = []
    for i in range(0, n - FRAME + 1, FRAME):
        chunk = s[i:i + FRAME]
        frames.append(_db(sum(x * x for x in chunk) / FRAME / full))
    frames = sorted(f for f in frames if f > DIGITAL_SILENCE_DB)
    if len(frames) < 5:
        return {"seconds": round(n / 16000, 2), "snr_db": None, "label": "silent"}
    noise = _percentile(frames, 0.10)
    voice = _percentile(frames, 0.95)
    snr = voice - noise
    clipped = sum(1 for x in s if x >= CLIP_LEVEL or x <= -CLIP_LEVEL) / n
    flags = []
    if voice < TOO_QUIET_DBFS:
        flags.append("too quiet")
    if clipped > CLIPPED_SHARE:
        flags.append("clipped (too loud)")
    label = "clean" if snr >= SNR_CLEAN else ("noisy" if snr < SNR_NOISY else "some noise")
    return {"seconds": round(n / 16000, 2), "snr_db": round(snr, 1), "voice_dbfs": round(voice, 1),
            "background_dbfs": round(noise, 1), "clipped_share": round(clipped, 4), "label": label, "flags": flags}


# ---------- Gemini listens (multi-speaker, background voices, noise) ----------
JUDGE_PROMPT = """Listen to this recording from a voice conversation (it should contain ONE person answering).
Judge the recording itself, not what is said. Return ONLY JSON:
{"distinct_voices": <number of different human voices you can hear, including quiet background ones>,
 "background_voices": true if any other person, TV or radio voice can be heard besides the main speaker, else false,
 "overlapping_speech": true if two voices speak at the same time, else false,
 "noise": "none" | "some" | "heavy"  (non-speech background noise: traffic, fan, hiss, crowd),
 "note": "<a few English words>"}"""


def wav_bytes(pcm16k):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(pcm16k)
    return buf.getvalue()


async def judge_audio(client, pcm16k, models, generate_json):
    """Gemini text model judges the audio.  Returns the JSON dict or None (never raises)."""
    from google.genai import types
    contents = [types.Part.from_bytes(data=wav_bytes(pcm16k), mime_type="audio/wav"), JUDGE_PROMPT]
    data, _ = await generate_json(client, contents, models, budget=40)
    return data


# ---------- transcript reliability ----------
def _chars(text):
    t = unicodedata.normalize("NFC", text or "").lower()
    return [c for c in t if unicodedata.category(c)[0] in "LMN"]


def cer(ref, hyp):
    """Character error rate (edit distance / length of ref), letters and digits only (any script)."""
    r, h = _chars(ref), _chars(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


def transcript_agreement(a, b):
    """Two transcripts of the same audio -> agreement label.  Low agreement = shaky recognition."""
    if not a or not b:
        return {"cer": None, "label": "unknown"}
    c = min(1.0, (cer(a, b) + cer(b, a)) / 2)
    return {"cer": round(c, 3), "label": "high" if c <= 0.15 else ("medium" if c <= 0.35 else "low")}
