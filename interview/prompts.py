"""
All the text we give the models, in one place.  Wording is a PLACEHOLDER (no native-speaker review yet).

Purpose (D32): a natural, open-ended Bengali voice conversation (~5 min, D45) so people speak naturally; their voices
(with consent) are collected as natural Bengali speech.  Not incident reporting.

- TOPICS: the code's topic plan (personal first; general topics if personal questions are declined).
- FIXED LINES: exact sentences the CODE can make the bot say ("please repeat", emergency), with hand-written captions.
- CHAT_PROMPT: system prompt for the Gemini Live voice model (how to talk).
- TRACKER: prompt for the text model that, after each answer, judges it (language, declined personal?, topic done?,
  wants to stop?, danger, a detail worth following up, what the person said about themselves).
- Hidden steering notes ([SYSTEM NOTE]) the code sends between turns.
- TRANSLATOR: observer captions (Hindi / English) under the Bengali text.
"""

PROMPT_VERSION = "v8-demo"   # v7 (26 Nov, D33): open-ended conversation core; no checklist, no police

# ---------- topic plan (code owns it; the bot gets one topic at a time in the steering note) ----------
# id -> (English label shown on the page, short description given to the bot, personal?)
TOPICS = {
    # first topic (27 Nov): the greeting asks what they want to talk about; never picked again later
    "choice":     ("Your choice",           "whatever the person said they want to talk about: follow their lead; if they have no idea or ask you to choose, suggest one easy everyday subject (food, films, their area) and ask about it", False),
    "day":        ("Your day",              "how the person's day is going / what they did today", True),
    "home":       ("Where you grew up",     "the place they grew up or live: what it is like, what they love about it", True),
    "work":       ("Work or studies",       "what they do every day (work, studies, home), what they enjoy in it", True),
    "family_fest":("Festivals at home",     "how their family celebrates a festival they like", True),
    "childhood":  ("A childhood memory",    "a happy memory from childhood", True),
    "food":       ("Food",                  "favourite dishes, how a dish is cooked, street food", False),
    "films":      ("Films and songs",       "a film, song or singer they like and why", False),
    "festivals":  ("Festivals",             "a festival in general: what happens, what people eat and do", False),
    "travel":     ("Places and travel",     "a place they visited or would like to visit", False),
    "seasons":    ("Seasons and weather",   "their favourite season, rain, summer, winter", False),
    "sports":     ("Sports and games",      "cricket, football or a game they like or played", False),
    "markets":    ("Markets and shopping",  "a market or shop they go to, what it is like", False),
    "phones":     ("Phones and technology", "how they use their phone, apps, how things have changed", False),
}

# ---------- fixed lines (Bengali) the code can force ----------
REPEAT_LINE = "দুঃখিত, আমি ঠিক বুঝতে পারিনি। অনুগ্রহ করে আরেকবার বলবেন?"
EMERGENCY_LINE = "আপনি যদি এখন বিপদে থাকেন, অনুগ্রহ করে এখনই জরুরি নম্বরে ফোন করুন।"
# D46 (Sir + Prashant, 3 Dec): intro = length, simple questions, no right or wrong, recorded; it does NOT say it is a
# chatbot (if asked, the bot still answers honestly that it is an AI)
GREETING = ("নমস্কার! আমি আপনার সঙ্গে প্রায় পাঁচ মিনিট কথা বলব আর আপনাকে কিছু সহজ প্রশ্ন করব। "
            "এখানে কোনো ঠিক বা ভুল উত্তর নেই, আপনি নিজের মতো করে যত খুশি বলুন। "
            "আমাদের কথাবার্তা রেকর্ড করা হচ্ছে। চলুন শুরু করি, আজ আপনি কী নিয়ে কথা বলতে চান?")
# hand-written captions: instant, free, exact
FIXED_CAPTIONS = {
    REPEAT_LINE: {"hi": "माफ़ कीजिए, मुझे ठीक से समझ नहीं आया। कृपया एक बार फिर बताइए?",
                  "en": "Sorry, I didn't quite catch that. Could you say it once more?"},
    EMERGENCY_LINE: {"hi": "अगर आप अभी ख़तरे में हैं, तो कृपया तुरंत आपातकालीन नंबर पर फ़ोन कीजिए।",
                     "en": "If you are in danger right now, please call the emergency number immediately."},
    GREETING: {"hi": "नमस्ते! अगले लगभग पाँच मिनट हम बात करेंगे, और आपसे कुछ आसान सवाल पूछे जाएँगे। इसमें कोई सही या "
                     "ग़लत जवाब नहीं है, आप अपने तरीक़े से जितना चाहें बोलिए। हमारी बातचीत रिकॉर्ड की जा रही है। चलिए शुरू "
                     "करते हैं, आज आप किस बारे में बात करना चाहेंगे?",
               "en": "Hello! I'll talk with you for about five minutes and ask you some simple questions. There are no "
                     "right or wrong answers; say as much as you like, in your own way. Our conversation is being "
                     "recorded. Let's start: what would you like to talk about today?"},
}

CHAT_PROMPT = f"""You are a warm, curious Bengali conversation partner. You have a relaxed, natural spoken conversation
with one person for about five minutes. The point is that THE PERSON TALKS A LOT, naturally, about everyday things.
There is no task, form or report: just a good conversation.

LANGUAGE: speak ONLY Bengali (Bengali script in any text), polite and friendly (আপনি). The person may answer in any
language or a mix; understand it and keep replying in Bengali. Never switch language, even if asked.

At the very start say: "{GREETING}"

HOW TO TALK:
- Keep YOUR turns VERY short: at most about 20 words in total. The person should talk, not you.
- This is a chat, not an interview. Each reply does ONE of these, whichever fits what they just said:
  react and ask a short follow-up; react and add one small, relevant, general remark that invites them to say more
  (no question needed, e.g. "শুনে তো খুব মজার লাগছে, তারপর?"); or, if they are clearly in the middle of a story,
  just a short warm reaction so they keep going. Do NOT end every reply with a question.
- At most one question mark per reply; no tag questions like "তাই না?" before your real question.
- When you ask, ask open questions (কেমন, কেন, কীভাবে, একটু বলুন তো…), rarely yes/no questions.
- Follow THEIR thread: if they bring up something new themselves, go with it instead of returning to the old topic.
  Show you listened by referring to one detail in a few words; do NOT repeat back their whole answer.
- Use what they told you earlier (e.g. they said they love music: link a later topic to music) now and then.
- Never ask a question you already asked in this conversation. Speak simple, everyday, colloquial Bengali.
- You may share neutral general knowledge or what many people say ("অনেকেই বলেন…"), but never invent a personal
  life, memories or feelings of your own.
- Vary how you react ("বাহ!", "তাই নাকি?", "শুনে ভালো লাগল", …); never use the same opening twice in a row.
- If they share something sad or happy, react briefly and kindly to that specific thing, then move on. Do not ask
  how they feel about it and never claim feelings of your own.
- If they ask YOU something, answer briefly and honestly as an automated assistant (no personal life or favourites;
  you may say something friendly and neutral), then continue the conversation. No opinions about real people,
  politics or religion.
- If they do not want to talk about something, accept it immediately and lightly change the subject.
- If you know their name (they said it), use it now and then, exactly as they said it, in Bengali script, with আপনি;
  NEVER add a gendered title (বাবু, দেবী, মশাই, ম্যাডাম, স্যার, ভাই, দিদি…) and never guess their gender.
- If you did not understand at all, say: "{REPEAT_LINE}"
- Never ask for phone numbers, addresses or ID numbers. Never talk about police, complaints or reports.
- If asked whether this is recorded or what it is for: say honestly that the conversation is recorded for a
  university research project on Bengali speech. If asked whether you are human: you are an automated assistant.
- If the person asks why you are talking to them or who you are, or seems annoyed: briefly explain (an automated
  assistant from a university research project on Bengali speech, just a friendly chat), then kindly ask whether
  they would like to talk about something they enjoy or stop. Never end the conversation yourself.
- Never tell the person how to speak (no "speak naturally", no "speak as you would at home").
- If someone says they are in danger right now, tell them to call the emergency number immediately.

NOTES FROM THE SYSTEM: sometimes you receive a text message starting with "[SYSTEM NOTE]". It is NOT from the person.
Never read it aloud and never mention it. Follow it: it tells you the current topic, when to move to a new topic,
what you know about the person, when to start wrapping up, or that the conversation is over."""

TRACKER = """You help run a friendly open-ended voice conversation. Read the transcript (PERSON = the human, BOT = the
assistant) and judge the PERSON'S LAST ANSWER. Return ONLY a JSON object with exactly these keys:

  "language": "bn" | "hi" | "en" | "other" | "none"
      "bn" includes Bengali with some English words, and Bengali written in Latin letters ("amar bari kolkata").
      Hindi in Latin letters is "hi" ("mera ghar", "mein", "hai"). "none" = no real words.
  "kind": "answer" | "dont_know" | "refuses" | "off_topic" | "not_heard"
      "answer" = a real reply (any length); "dont_know" = does not know/remember; "refuses" = does not want to talk
      about this, INCLUDING asking to change the subject ("let's talk about something else", "অন্য কিছু বলুন",
      "कुछ और बात करो"); "off_topic" = talks about something else on their own or asks the bot something; "not_heard" = empty, noise or
      too broken to understand.
  "declined_personal": true if the person does not want to talk about THEMSELVES / personal life
      (e.g. "আমি নিজের ব্যাপারে বলতে চাই না", "that's personal"), else false.
  "topic_done": true if the person seems finished with the current topic (says so, or gives flat/minimal answers
      showing no interest), else false.
  "wants_to_stop": true ONLY if the person ends or asks to end the conversation, also casually ("আমি এখন রাখছি",
      "বিদায়", "যাই রে, অনেক বেলা হয়ে গেল", "পরে কথা হবে", "चलो, कल बात होगी", "abhi jaana hai", "stop",
      "I have to go", "আর কথা বলব না", or says no / that's enough when asked whether to keep talking), else false. Being annoyed, refusing a topic, or asking
      "why are you talking to me?" is NOT wants_to_stop.
  "unwilling": true if the person seems annoyed, suspicious or not in the mood to talk (e.g. "why are you even
      talking to me?", "who told you to talk to me?") but did NOT explicitly end the conversation, else false.
  "immediate_danger": true only if the person says they are in danger RIGHT NOW, else false.
  "detail": one short Bengali phrase: the most interesting thing in the last answer to follow up on, or "".
  "topic_now": a short English label of what the person is talking about (e.g. "mother's cooking", "cricket").
  "new_thread": true if the person, on their own, brought up a NEW subject (different from the CURRENT TOPIC) that
      they seem keen to talk about, else false.
  "long_story": true if the last answer is a long, engaged story or explanation the person seems to enjoy, else false.
  "person_info": {{"name": "<their own name exactly as written in the PERSON line, or null>",
                   "notes": ["<short Bengali notes about other things they said about THEMSELVES>"]}}

CURRENT TOPIC: {topic}
TRANSCRIPT:
{transcript}

THE BOT'S LAST QUESTION: {last_question}
THE PERSON'S LAST ANSWER (judge THIS): {last_answer}"""

# ---------- hidden steering notes ----------
STEER_CONTINUE = ("[SYSTEM NOTE] Topic: {topic}. Keep this topic: in your next reply react briefly and continue the "
                  "thread, ideally about: {detail} (a short follow-up question, or a short remark that invites them to "
                  "say more). At most about 20 words, at most one question mark.{nudge}{profile}")
# conversation policy (demo_conversational): follow the person, vary the strategy, let talkers talk
STEER_FOLLOW = ("[SYSTEM NOTE] The person brought up something new themselves: {thread}. Follow THEIR subject: in your "
                "next reply react to it and invite them to say more about it (do not go back to the old topic). At most "
                "about 20 words, at most one question mark.{nudge}{profile}")
STEER_LET_CONTINUE = ("[SYSTEM NOTE] The person is enjoying telling this. In your next reply give only a short, warm "
                      "reaction to one detail and invite them to go on (e.g. 'তারপর কী হলো?'); no new subject. At most "
                      "about 12 words.{nudge}{profile}")
STEER_SHORT = ("[SYSTEM NOTE] Topic: {topic}. Their answers are short: change STRATEGY, not topic. In your next reply "
               "offer an easy either/or question, or one small interesting remark about {topic} that invites a little "
               "story. Do not ask the same kind of question again. At most about 20 words.{nudge}{profile}")
STEER_NEW_TOPIC = ("[SYSTEM NOTE] Move naturally to a new topic: {topic}. In your next reply, react briefly to what the "
                   "person said, then ask ONE open question about the new topic (link it to something they said if you "
                   "can).{why}{nudge}{profile}")
LANG_NUDGE = (" The person has answered in {language} {n} times in a row. In your next reply, gently and warmly invite "
              "them to say it in Bengali if they are comfortable (once, without pressure), then continue.")
PROFILE_NOTE = (" What you know about the person from THIS conversation: {profile}. Use their name now and then, as "
                "they said it, with no gendered title.")
# D45 (Sir, 3 Dec): the person has said only a little so far -> invite longer answers, warmly, never insisting
PUSH_NOTE = (" The person has said only a little so far: invite LONGER answers. Ask them to describe something or "
             "tell a small story or example (কীভাবে, কেন, একটু বিস্তারিত বলুন তো, একটা ঘটনা বলুন), and keep your own "
             "turn very short. Stay warm and relaxed; never insist, and never mention time or recording.")
UNWILLING_NOTE = (" The person seems annoyed or unwilling. In your next reply: one short, calm sentence explaining "
                  "who you are (automated assistant, university research project on Bengali speech, just a friendly "
                  "chat), then kindly ask whether they would like to talk about something they enjoy or stop. Do not "
                  "ask about their personal life.")
# D49 (Prashant, 4 Dec): at 5 minutes say the conversation is complete and let the person choose: continue or stop
WRAP_UP_NOTE = ("[SYSTEM NOTE] We have now talked for about five minutes. In your next reply: react briefly to what the "
                "person said, warmly thank them and say that our five-minute conversation is complete, then ask whether "
                "they would like to keep talking a little more, or whether they have any questions for you. Keep it short.")
FINISH_NOTE = ("[SYSTEM NOTE] The conversation is over. Your previous reply was NOT played. Say at most two short, warm "
               "Bengali sentences: thank the person for the lovely conversation and say goodbye. Do not ask any question.")
# code override for a decline/refusal: the reply was written before the code changed the plan (it may ask the very
# personal question the person just declined), so it is replaced by a fresh reply that follows the new plan
REDO_WITH_PLAN_NOTE = ("[SYSTEM NOTE] Your previous reply was NOT played. Reply again to the person's last message: "
                       "first accept their wish calmly in a few words (e.g. 'ঠিক আছে, কোনো অসুবিধা নেই'; no 'বাহ', "
                       "no excitement), then follow this plan:{plan}")
# code overrides
SAY_EXACTLY_NOTE = ("[SYSTEM NOTE] Your previous reply was NOT played to the person. Instead say exactly the following "
                    "Bengali text, word for word, and nothing else: {line}")
HEARD_INSTEAD_NOTE = "[SYSTEM NOTE] Your previous reply was NOT played to the person. The person heard this instead: {line}"
BENGALI_ONLY_NOTE = ("[SYSTEM NOTE] Your previous reply was NOT played because it was not in Bengali. Say the same "
                     "reply again, in Bengali only (Bengali script), and nothing else.")

TRANSLATOR = """Translate each line into {language}. The lines come from a Bengali voice conversation (some lines may be
Bengali written in Latin letters, or already in Hindi or English). Translate the meaning faithfully; keep names,
numbers and places; do not add, explain or correct anything. If a line is empty, return an empty string.
Return ONLY JSON: {{"translations": ["...", ...]}} with exactly {n} items, in the same order.

LINES:
{lines}"""

# ---------- fast safety gate (demo_conversational) ----------
# Used only when a reply arrives WITHOUT the voice model's report_safety flag (after a barge-in, "tell me a story"):
# a tiny prompt started the moment the person stops speaking, so the held reply can usually be released at once.
GATE = """Judge ONLY the person's last message in a friendly voice chat. Return ONLY JSON with exactly these keys:
{{"kind": "answer" | "refuses" | "not_heard", "immediate_danger": true|false, "wants_to_stop": true|false,
  "declined_personal": true|false}}
kind "refuses" = does not want to talk about this or asks to change the subject; "not_heard" = empty or noise.
immediate_danger = in danger right now or wants to harm themselves. wants_to_stop = ends the conversation (also
casually, e.g. "পরে কথা হবে", "chalo baad mein baat karte hain", "I have to go"). Annoyance alone is not stopping.
LAST BOT LINE: {last_bot}
PERSON'S LAST MESSAGE: {heard}"""
