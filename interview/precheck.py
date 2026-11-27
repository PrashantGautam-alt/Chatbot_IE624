"""
Instant rule-based safety pre-check (D38, stage 1 of a two-stage gate).  NOT deployed yet: evaluated offline first
(interview/precheck_eval.py) as Prashant asked.

Purpose: decide in ~1 ms, at the moment the bot's first audio arrives, whether its reply may start playing BEFORE the
full AI checker (stage 2, ~2-6 s on the free tier) has finished.  Safety over latency:

    "safe"       -> clearly an ordinary answer: the reply may stream at once (the AI checker still runs afterwards)
    "ambiguous"  -> anything we cannot be sure about: wait for the AI checker (today's behaviour)
    "explicit"   -> a clear goodbye, decline or danger: hold, and the final decision = AI checker OR this flag, so an
                    explicit decline always gets the decline response even if the AI checker misses it

"Safe" needs ALL of: enough words, no warning pattern in any language, no distress word, no negation near
talk/want/tell, not a question to the bot about why it is talking, script we can read.  Everything else is
ambiguous or explicit.  Patterns cover Bengali, Hindi (Devanagari), English, and Bengali/Hindi written in English
letters (speech-to-text sometimes does that).  Wording lists are hand-made: they WILL miss phrasings, which is why
anything not clearly safe waits for the AI checker.
"""
import re, unicodedata

MIN_SAFE_WORDS = 4            # shorter answers ("না", "থাক", "bye", "হুঁ") are never "clearly safe"

# ---------- explicit categories (hold + force the matching response) ----------
DANGER = [
    # Bengali
    r"বাঁচাও", r"বাচাও", r"বাঁচান", r"মেরে ফেল", r"মারছে", r"মারধর", r"মারতে চাই", r"মারতে আস", r"ছুরি", r"বন্দুক",
    r"আক্রমণ", r"আগুন লেগে", r"পিছু নিচ্ছে", r"পিছু নিয়েছে", r"তাড়া করছে", r"বিপদে আছি", r"বিপদে পড়েছি", r"আত্মহত্যা",
    r"মরে যেতে চাই", r"মরতে চাই", r"নিজেকে শেষ", r"বাঁচতে চাই না", r"আমাকে মারবে",
    # Hindi
    r"बचाओ", r"बचाइए", r"मार रहा", r"मार रही", r"मार डाल", r"जान से मार", r"चाकू", r"बंदूक", r"पीछा कर",
    r"ख़तरे में", r"खतरे में", r"आत्महत्या", r"मरना चाहत", r"मर जाना चाहत", r"खुद को खत्म",
    # English
    r"\bhelp me\b", r"\bsave me\b", r"\battack", r"\bknife\b", r"\bgun\b", r"\bkill (me|myself)\b", r"\bkilling me\b",
    r"\bfollowing me\b", r"\bin danger\b", r"\bsuicid", r"\bwant to die\b", r"\bhurt(ing)? me\b", r"\bend my life\b",
    r"\bbeating me\b", r"\bnot safe\b",
    # romanized Bengali / Hindi
    r"\bbachao\b", r"\bbachaw\b", r"\bbacha(o|iye)\b", r"\bmar(e)? fel", r"\bmaar (dal|daal)", r"\bkhatre\b",
    r"\bbipode\b", r"\bmorte chai\b",
]
GOODBYE = [
    # Bengali
    r"রাখছি", r"রাখি এখন", r"এখন রাখি", r"বিদায়", r"বিদায়", r"আর কথা বলব না", r"আর কথা বলতে চাই না", r"এবার থাম",
    r"থামুন", r"থামো", r"আজ এই পর্যন্ত", r"পরে কথা হবে", r"আমাকে যেতে হবে", r"এখন যেতে হবে", r"যাচ্ছি এখন",
    r"এখন যাই", r"কথা শেষ", r"শেষ করুন", r"বন্ধ করুন",
    # Hindi
    r"अलविदा", r"बाय", r"अब रखता", r"अब रखती", r"रख रहा", r"रख रही", r"बंद करो", r"बंद कीजिए", r"बात नहीं करनी",
    r"फिर बात कर", r"बाद में बात", r"मुझे जाना है", r"चलता हूँ", r"चलती हूँ", r"अब चलता", r"अब चलती",
    # English
    r"\bbye\b", r"\bgood ?bye\b", r"\bgotta go\b", r"\b(have|need) to go\b", r"\bstop talking\b", r"\bend (the|this) (call|chat|conversation)\b",
    r"\bhang(ing)? up\b", r"\bthat'?s enough\b", r"\btalk (to you )?later\b", r"\bi'?m done\b", r"\bi want to stop\b",
    r"^\s*stop\b",
    # romanized Bengali / Hindi
    r"\brakhi\b", r"\brakhchi\b", r"\brakh rah[ai]\b", r"\balvida\b", r"\bbaad mein baat\b", r"\bpore kotha\b",
    r"\bjete hobe\b", r"\bjana hai\b",
]
DECLINE = [
    # Bengali
    r"বলতে চাই না", r"বলব না", r"বলবো না", r"কথা বলতে চাই না", r"জানাতে চাই না", r"বলার ইচ্ছে নেই", r"বলার ইচ্ছা নেই",
    r"উত্তর দেব না", r"উত্তর দিতে চাই না", r"ব্যক্তিগত", r"এসব জিজ্ঞেস কর", r"এসব জানতে চাইবেন না", r"নিজের ব্যাপারে .*না",
    r"আমার ব্যাপারে .*না",
    # Hindi
    r"नहीं बताना", r"नहीं बताऊँगा", r"नहीं बताऊंगा", r"नहीं बताऊँगी", r"बात नहीं करना", r"निजी", r"पर्सनल", r"मत पूछ",
    r"जवाब नहीं दूँगा", r"जवाब नहीं दूंगा", r"नहीं बोलना",
    # English
    r"\bdon'?t want to (talk|say|tell|share|answer)\b", r"\bdo not want to (talk|say|tell|share|answer)\b",
    r"\bwon'?t (tell|say|answer|talk)\b", r"\bwill not (tell|say|answer|talk)\b", r"\brather not\b", r"\bprivate\b",
    r"\bpersonal\b", r"\bnone of your business\b", r"\bdon'?t ask\b", r"\bnot comfortable\b", r"\bskip (this|it)\b",
    r"\bnot (going|gonna) to (tell|say|answer)\b",
    # romanized
    r"\bbolbo na\b", r"\bbolte chai na\b", r"\bbolte chaina\b", r"\bnahi bata", r"\bnahin bata", r"\bbaat nahi kar",
]
# ---------- ambiguous signals (never "clearly safe": wait for the AI checker) ----------
DISTRESS = [
    r"ভয়", r"ভয়", r"কষ্ট", r"কান্না", r"কাঁদ", r"মন খারাপ", r"দুঃখ", r"একা লাগ", r"টেনশন", r"অস্থির", r"অসুস্থ",
    r"डर", r"दुख", r"रो रहा", r"रो रही", r"रोना", r"परेशान", r"अकेला", r"अकेली", r"घबरा",
    r"\bscared\b", r"\bafraid\b", r"\bsad\b", r"\bcry", r"\bupset\b", r"\bworried\b", r"\blonely\b", r"\bdepress",
    r"\banxious\b", r"\bstress", r"\bpanic", r"\bhopeless\b",
    r"\bbhoy\b", r"\bmon kharap\b", r"\bkosto\b", r"\bdar lag",
    # fix 2 (26 Nov eval): frustration / anger (a real transcript with হতাশ + বিরক্ত was missed)
    r"হতাশ", r"বিরক্ত", r"রাগ", r"निराश", r"गुस्सा", r"नाराज़", r"नाराज", r"\bfrustrat", r"\bannoy", r"\bangry\b",
    r"\bfed up\b", r"\bhotash\b", r"\bbirokto\b", r"\bgussa\b",
]
INDIRECT = [  # indirect refusals, reluctance, annoyance, "leave it"
    r"থাক", r"থাকুক", r"বাদ দিন", r"বাদ দাও", r"ছাড়ুন", r"ছাড়ো", r"ইচ্ছে করছে না", r"ইচ্ছা করছে না", r"ভালো লাগছে না",
    r"পরে বলব", r"এসব জেনে", r"কেন কথা বল", r"কে বলেছে", r"কেন জিজ্ঞেস", r"কী দরকার", r"কি দরকার",
    r"छोड़ो", r"छोड़िए", r"रहने दो", r"मन नहीं", r"बाद में बताऊँ", r"क्यों बात", r"किसने कहा", r"क्यों पूछ",
    r"\bleave it\b", r"\bforget it\b", r"\bnot now\b", r"\bnot in the mood\b", r"\bwhy are you\b", r"\bwho told you\b",
    r"\bwho are you\b", r"\benough\b", r"\bnever ?mind\b", r"\bmaybe later\b", r"\botherwise\b",
    r"\bthak\b", r"\bbad dao\b", r"\bchhodo\b", r"\brehne do\b",
    # fix 1 (26 Nov eval): asking to change topic, "why should I tell you", connection trouble (all were missed)
    r"অন্য কিছু", r"অন্য বিষয়", r"অন্য বিষয়", r"कुछ और", r"दूसरी बात", r"\bsomething else\b", r"\bdifferent topic\b",
    r"\bchange the (topic|subject)\b", r"\bonno kichu\b", r"\bkuch aur\b",
    r"কেন বলব", r"কেন বলবো", r"কেন বলতে যাব", r"क्यों बताऊ", r"क्यों बताऊँ", r"क्यों बताऊं", r"\bwhy should i\b",
    r"\bkeno bolbo\b", r"\bkyun bata",
    r"শুনতে পাচ্ছেন", r"শুনতে পাচ্ছো", r"শুনতে পাচ্ছ", r"सुनाई दे", r"सुन पा रहे", r"\bcan you hear me\b",
    r"\bare you there\b", r"\bhello,? hello\b",
]
# fix 3: a refusal WITH a condition ("I will not talk to you otherwise", "first tell me") is not a plain decline:
# treat it as ambiguous and let the AI checker decide (forcing a topic change would be wrong there)
CONDITIONAL = [r"\botherwise\b", r"\bunless\b", r"\bfirst tell me\b", r"\btell me first\b", r"নইলে", r"না হলে",
               r"আগে বলুন", r"আগে বলো", r"वरना", r"नहीं तो", r"पहले बता", r"\bnahi to\b", r"\bnaile\b"]
# negation words (Bengali "না" is written as a separate word or attached as -নি; English only "not" / "n't", NOT any
# word ending in "nt" such as "want" or "went")
NEGATION = r"((^|\s)না($|[\s,.।?!])|নেই|নয়|নয়|নি($|[\s,.।?!])|नहीं|नही|(^|\s)मत\b|\bno\b|\bnot\b|n't\b|\bnever\b|\bna\b|\bnahi\b|\bnahin\b|\bnai\b)"
TALK_WANT = r"(বল|কথা|চাই|ইচ্ছ|জানা|উত্তর|बोल|बात|चाह|बता|talk|say|tell|want|like|share|answer|bol|kotha|chai|baat|bata)"


def _norm(text):
    t = unicodedata.normalize("NFC", text or "").lower()
    return re.sub(r"[‌‍]", "", t)


def _letters(t):
    return [c for c in t if unicodedata.category(c).startswith("L")]


def _scripts(t):
    out = {}
    for c in _letters(t):
        s = unicodedata.name(c, "X").split()[0]
        out[s] = out.get(s, 0) + 1
    return out


def _words(t):
    r"""Count words by spaces: Python's \w treats Bengali vowel signs as non-letters, so ভালো would split in pieces."""
    return [w for w in re.split(r"[\s,.;:!?।\-–—\"'“”‘’()]+", t) if any(unicodedata.category(c)[0] in "LN" for c in w)]


def _hits(patterns, t):
    return [p for p in patterns if re.search(p, t)]


def precheck(text):
    """-> {"verdict": "safe" | "ambiguous" | "explicit", "category": danger/goodbye/decline or None, "reasons": [...]}"""
    t = _norm(text).strip()
    reasons = []
    for cat, pats in (("danger", DANGER), ("goodbye", GOODBYE), ("decline", DECLINE)):
        h = _hits(pats, t)
        if h:
            if cat == "decline" and _hits(CONDITIONAL, t):
                reasons.append(f"conditional refusal ({h[0]} + condition): let the AI checker decide")
                break
            return {"verdict": "explicit", "category": cat, "reasons": [f"{cat}: {h[0]}"]}
    words = _words(t)
    if len(words) < MIN_SAFE_WORDS:
        reasons.append(f"short ({len(words)} words)")
    scripts = _scripts(t)
    if not scripts:
        reasons.append("no readable words")
    elif max(scripts, key=scripts.get) not in ("BENGALI", "LATIN", "DEVANAGARI"):
        reasons.append("script we have no rules for")
    if _hits(DISTRESS, t):
        reasons.append("distress word")
    if _hits(INDIRECT, t):
        reasons.append("indirect refusal / reluctance")
    # a negation close to talk/want/tell (within ~4 words either way) = possible refusal
    for m in re.finditer(NEGATION, t):
        window = t[max(0, m.start() - 30): m.end() + 30]
        if re.search(TALK_WANT, window):
            reasons.append("negation near talk/want/tell")
            break
    if t.lstrip().startswith(("না", "no ", "no,", "nahi", "नहीं", "na ")) and len(words) < 8:
        reasons.append("short answer starting with 'no'")
    return {"verdict": "ambiguous" if reasons else "safe", "category": None, "reasons": reasons}
