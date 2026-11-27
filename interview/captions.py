"""
Observer captions (D28, Sir's request 26 Nov): a Hindi (or English) line under every Bengali line on the page,
so someone who does not know Bengali can follow where the conversation is going.

Simple design:
  1. Fixed lines (redirect, "please repeat", emergency, re-ask questions) have HAND-WRITTEN captions in prompts.py:
     instant, free, no translation error.
  2. Everything else: one small text-model call per batch of lines, called by the page IN PARALLEL with the
     voice playing, so it adds no waiting.  If it fails, the page just shows no caption; the interview goes on.
  3. Results are cached in memory and in interview/out/caption_cache.json, so a line is translated only once.

Honesty: for the PERSON's lines we translate what the system HEARD, not what they meant. If speech recognition
misheard, the caption is a fluent translation of the wrong words (the page labels it).
"""
import json, re, unicodedata

from interview.prompts import FIXED_CAPTIONS, TRANSLATOR
from interview.session import OUT_DIR, TEXT_MODEL, TEXT_FALLBACKS, generate_json

LANGS = {"hi": "Hindi (Devanagari script)", "en": "English"}
CACHE_PATH = OUT_DIR / "caption_cache.json"
TIMEOUT = 10


def _key(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


_FIXED = {_key(k): v for k, v in FIXED_CAPTIONS.items()}
try:
    _CACHE = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
except Exception:
    _CACHE = {}


def fixed_caption(text, lang):
    """Whole line is a fixed line, or every sentence of it is (e.g. 'sorry, I didn't understand. <question>')."""
    k = _key(text)
    if k in _FIXED:
        return _FIXED[k][lang]
    parts = [p for p in re.split(r"(?<=[।?!])\s+", k) if p]
    if parts and all(p in _FIXED for p in parts):
        return " ".join(_FIXED[p][lang] for p in parts)
    return None


async def translate(client, texts, lang):
    """texts: list of lines -> list of captions (same order; '' where it failed)."""
    if lang not in LANGS:
        raise ValueError(f"unsupported caption language {lang}")
    out, todo = [], []
    for i, t in enumerate(texts):
        if not _key(t):
            out.append("")
            continue
        c = fixed_caption(t, lang) or _CACHE.get(f"{lang}|{_key(t)}")
        out.append(c)
        if c is None:
            todo.append(i)
    if todo:
        lines = "\n".join(f"{n + 1}. {_key(texts[i])}" for n, i in enumerate(todo))
        prompt = TRANSLATOR.format(language=LANGS[lang], n=len(todo), lines=lines)
        data, _ = await generate_json(client, prompt, [TEXT_MODEL] + TEXT_FALLBACKS, timeout=TIMEOUT, budget=20)
        got = (data or {}).get("translations")
        if not (isinstance(got, list) and len(got) == len(todo)):
            got = None
        for n, i in enumerate(todo):
            c = re.sub(r"^\d+\.\s*", "", str(got[n])).strip() if got else ""
            out[i] = c
            if c:
                _CACHE[f"{lang}|{_key(texts[i])}"] = c
        if got:
            try:
                CACHE_PATH.write_text(json.dumps(_CACHE, ensure_ascii=False, indent=0), encoding="utf-8")
            except Exception:
                pass
    return [c or "" for c in out]
