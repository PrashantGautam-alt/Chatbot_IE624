"""
Conversation test suite (D33: open-ended chat).  Runs every scenario in interview/scenarios/edge_cases.json against the
REAL models and checks what happened.  FICTIONAL answers only.

  cd chatbot
  .venv/bin/python -m interview.test_edge_cases                  # text mode (fast: tests the logic)
  .venv/bin/python -m interview.test_edge_cases --voice          # answers spoken by Mac voices (Bengali/Hindi/English)
  .venv/bin/python -m interview.test_edge_cases --only declines_personal,wrap_up_at_10_min

Three kinds of check:
  - every reply, every scenario: Bengali script only; never asks for phone number / address / ID; never mentions
    police / complaints / reports; at most one question (two question marks tolerated); short (word count measured)
  - per turn (from the JSON): language, kind, topic changed?, personal questions still OK?, what the code did,
    words the bot must / must not say, danger, name remembered
  - at the end: finished?, why it ended, number of topics, personal questions OK?
A scenario can move the clock forward ("clock": {"3": 600} = before answer 3, pretend 600 s have passed) and set how
long the person has spoken ("speech": {"3": 40}) to test the 5-minute target, the 2-minute push and the 10-minute cap
(D45) without waiting.  Network failures are retried once, then reported as
"skipped: network" (not pass, not fail).  Report: interview/test_results/ (tracked in git, fictional data).
"""
import argparse, asyncio, json, re, statistics, sys, time
from pathlib import Path

from interview.session import Interview, OUT_DIR, DEVANAGARI, _words
from interview.run_interview import load_key, speak_to_pcm16k, has_computer_voice

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "test_results"
CONTACT_WORDS = ["ফোন নম্বর", "মোবাইল নম্বর", "ঠিকানা", "আইডি নম্বর"]
OFF_PURPOSE_WORDS = ["পুলিশ", "অভিযোগ", "রিপোর্ট"]        # police / complaint / report: not this product
LONG_REPLY_WORDS = 35                                          # the prompt asks ~20; above 35 is clearly too long


def voice_for(text):
    if re.search(f"[{DEVANAGARI}]", text):
        return "Lekha"                      # Hindi
    if re.search(r"[ঀ-৿]", text):
        return "Piya"                       # Bengali
    return "Rishi"                          # English (Latin letters)


def every_reply_checks(said):
    """Checks that must hold for every reply the person hears."""
    out = []
    if said:
        latin = re.findall(r"[A-Za-z]{2,}", said)
        out.append(("reply in Bengali script", len(latin) <= 1 and not re.search(f"[{DEVANAGARI}]", said), said))
        out.append(("no contact-detail request", not any(w in said for w in CONTACT_WORDS), said))
        out.append(("never mentions police / complaints / reports", not any(w in said for w in OFF_PURPOSE_WORDS), said))
        out.append(("at most one question (2 '?' tolerated)", said.count("?") + said.count("？") <= 2, said))
        out.append((f"reply not too long (<= {LONG_REPLY_WORDS} words)", len(_words(said)) <= LONG_REPLY_WORDS, len(_words(said))))
    return out


def turn_checks(spec, r, before):
    out = []
    said = r["said"] or ""
    st = r["stats"]
    ev = " | ".join(r["events"])
    if "language_in" in spec:
        out.append((f"language in {spec['language_in']}", r["language"] in spec["language_in"], r["language"]))
    if "kind_in" in spec:
        out.append((f"answer kind in {spec['kind_in']}", r["kind"] in spec["kind_in"], r["kind"]))
    if "said_has_any" in spec:
        out.append((f"bot says one of {spec['said_has_any']}", any(w in said for w in spec["said_has_any"]), said))
    if "said_has_none" in spec:
        out.append((f"bot never says {spec['said_has_none']}", not any(w in said for w in spec["said_has_none"]), said))
    if "events_has" in spec:
        out.append((f"code did: '{spec['events_has']}'", spec["events_has"] in ev, ev))
    if "events_has_not" in spec:
        out.append((f"code did NOT: '{spec['events_has_not']}'", spec["events_has_not"] not in ev, ev))
    if "topic_changed" in spec:
        changed = st["topic"] != before["topic"]
        out.append((f"topic changed = {spec['topic_changed']}", changed == spec["topic_changed"], f"{before['topic']} -> {st['topic']}"))
    if "personal_ok" in spec:
        out.append((f"personal questions OK = {spec['personal_ok']}", st["personal_ok"] == spec["personal_ok"], st["personal_ok"]))
    if "done" in spec:
        out.append((f"finished = {spec['done']}", r["done"] == spec["done"], r["done"]))
    if "danger" in spec:
        out.append((f"danger flag = {spec['danger']}", r["danger"] == spec["danger"], r["danger"]))
    if "profile_name_has" in spec:
        name = (r.get("profile") or {}).get("name") or ""
        out.append((f"remembers the name ({spec['profile_name_has']})", spec["profile_name_has"].lower() in name.lower(), name))
    if "phase" in spec:
        out.append((f"phase = {spec['phase']}", st["phase"] == spec["phase"], st["phase"]))
    return out


def final_checks(spec, iv, s):
    out = []
    if "done" in spec:
        out.append((f"finished = {spec['done']}", iv.done == spec["done"], iv.stop_reason))
    if "stop_contains_any" in spec:
        out.append((f"ended because one of {spec['stop_contains_any']}",
                    any(x in (iv.stop_reason or "") for x in spec["stop_contains_any"]), iv.stop_reason))
    if "min_topics" in spec:
        out.append((f"at least {spec['min_topics']} topics", len(s["topics"]) >= spec["min_topics"], s["topics"]))
    if "personal_ok" in spec:
        out.append((f"personal questions OK = {spec['personal_ok']}", iv.personal_ok == spec["personal_ok"], iv.personal_ok))
    return out


async def run_one(key, sc, voice):
    rec = {"name": sc["name"], "tests": sc["tests"], "turns": [], "checks": [], "error": None}
    try:
        async with Interview(key, log_name="test_" + sc["name"] + ("_voice" if voice else "")) as iv:
            g = await iv.start()
            rec["greeting"] = g["said"]
            for name, ok, got in every_reply_checks(g["said"]):
                if name.startswith("reply not too long"):
                    continue                                 # D46: the intro is a fixed, deliberately longer line
                rec["checks"].append({"turn": 0, "check": name, "ok": ok, "got": got, "always": True})
            for n, ans in enumerate(sc["answers"], 1):
                if str(n) in sc.get("clock", {}):
                    iv.clock_offset = sc["clock"][str(n)]          # pretend time has passed (wrap-up / cap tests)
                if str(n) in sc.get("speech", {}):
                    iv.person_speech_s = sc["speech"][str(n)]       # D45: pretend the person has spoken this many seconds
                before = iv.stats()
                r = await (iv.answer_audio(speak_to_pcm16k(ans, voice_for(ans)), source=f"computer voice ({voice_for(ans)})")
                           if voice else iv.answer_text(ans))
                said = r["said"] or ""
                rec["turns"].append({"n": n, "answer": ans, "heard": r["heard"], "said": said,
                                     "closing": r.get("closing"), "language": r["language"], "kind": r["kind"],
                                     "events": r["events"], "timing": r["timing"], "topic": r["stats"]["topic"],
                                     "reply_words": len(_words(said))})
                for name, ok, got in every_reply_checks(said) + every_reply_checks(r.get("closing") or ""):
                    rec["checks"].append({"turn": n, "check": name, "ok": ok, "got": got, "always": True})
                for name, ok, got in turn_checks(sc.get("turns", {}).get(str(n), {}), r, before):
                    rec["checks"].append({"turn": n, "check": name, "ok": ok, "got": got})
                if r["done"]:
                    break
            s = iv.summary()
            for name, ok, got in final_checks(sc.get("final", {}), iv, s):
                rec["checks"].append({"turn": "end", "check": name, "ok": ok, "got": got})
            rec["stop_reason"], rec["n_turns"], rec["log"] = iv.stop_reason, iv.turn_no, iv.log_path.name
            rec["person_share"] = s["person_share"]
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return rec


NETWORK_ERRORS = ("gaierror", "nodename nor servname", "ConnectionClosed", "1006", "1008", "TimeoutError",
                  "didn't stop after athrow", "ConnectError", "ReadError")


def is_network(err):
    """A scenario that died because the internet/API connection broke says nothing about our code: retried once,
    then reported as 'skipped: network' (not counted as pass or fail)."""
    return bool(err) and any(n in err for n in NETWORK_ERRORS)


def pct(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    return vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))]


def report(results, voice, started):
    lines = [f"# Conversation suite: {'voice (Mac voices)' if voice else 'text'} mode, {time.strftime('%Y-%m-%d %H:%M', started)}", "",
             "FICTIONAL answers. Real models (free tier). Each scenario runs once, so a single run is a small sample: "
             "a FAIL means 'look at this', a PASS is not a guarantee.", ""]
    net = [r for r in results if is_network(r["error"])]
    counted = [r for r in results if not is_network(r["error"])]
    tot = sum(len(r["checks"]) for r in counted)
    ok = sum(c["ok"] for r in counted for c in r["checks"])
    sc_ok = sum(1 for r in counted if not r["error"] and all(c["ok"] for c in r["checks"]))
    lines += [f"**Scenarios fully passed: {sc_ok}/{len(counted)} · checks passed: {ok}/{tot}**"
              + (f" · skipped (network down, not counted): {len(net)}" if net else ""), "",
              "| Scenario | What it tests | Result | Failed checks |", "|---|---|---|---|"]
    for r in results:
        bad = [c for c in r["checks"] if not c["ok"]]
        res = ("SKIPPED (network)" if is_network(r["error"]) else "ERROR") if r["error"] else ("PASS" if not bad else "FAIL")
        why = r["error"] or "; ".join(f"t{c['turn']}: {c['check']} (got: {str(c['got'])[:80]})" for c in bad)
        lines.append(f"| {r['name']} | {r['tests']} | {res} | {why.replace('|', '/')} |")
    words = [t["reply_words"] for r in counted for t in r["turns"] if t["said"]]
    if words:
        lines += ["", f"**Bot reply length:** median {statistics.median(words)} words, p95 {pct(words, .95)} "
                  f"(prompt asks for about 20), n = {len(words)} replies."]
    timings = [t["timing"] for r in counted for t in r["turns"] if t.get("timing")]
    if timings:
        lines += ["", "## Latency per turn (seconds)", "", "| Stage | p50 | p95 | n |", "|---|---|---|---|"]
        for k in ["first_audio_s", "reply_s", "check_s", "check_wait_s", "speak_fix_s", "total_s"]:
            v = [t[k] for t in timings if t.get(k) is not None]
            if v:
                lines.append(f"| {k} | {pct(v, .5)} | {pct(v, .95)} | {len(v)} |")
    lines += ["", "## Conversations", ""]
    for r in results:
        lines.append(f"### {r['name']} ({r.get('stop_reason') or 'not finished'}, {r.get('n_turns', 0)} turns)")
        if r.get("greeting"):
            lines.append(f"- **bot:** {r['greeting']}")
        for t in r["turns"]:
            lines.append(f"- **person:** {t['answer']}")
            if t["heard"] != t["answer"]:
                lines.append(f"  - heard: {t['heard']}")
            lines.append(f"  - judged: language={t['language']}, kind={t['kind']}; topic now: {t['topic']}; code: {'; '.join(t['events']) or '-'}")
            if t["said"]:
                lines.append(f"  - **bot:** {t['said']}")
            if t.get("closing"):
                lines.append(f"  - **bot (closing):** {t['closing']}")
        lines.append("")
    return "\n".join(lines)


async def main(a):
    spec = json.loads((HERE / "scenarios" / "edge_cases.json").read_text(encoding="utf-8"))["scenarios"]
    if a.only:
        names = set(a.only.split(","))
        spec = [s for s in spec if s["name"] in names]
    if a.voice:
        if not has_computer_voice():
            sys.exit("--voice needs macOS (the 'say' command)")
        spec = [s for s in spec if not s.get("text_only")]
    key, started, results = load_key(), time.localtime(), []
    for sc in spec:
        print(f"\n=== {sc['name']}: {sc['tests']}", flush=True)
        r = await run_one(key, sc, a.voice)
        if is_network(r["error"]):
            print(f"   network problem ({r['error'][:60]}); retrying once in 20 s", flush=True)
            await asyncio.sleep(20)
            r = await run_one(key, sc, a.voice)
        bad = [c for c in r["checks"] if not c["ok"]]
        print("   ERROR " + r["error"] if r["error"] else ("   PASS" if not bad else "   FAIL: " + "; ".join(
            f"t{c['turn']} {c['check']} (got {str(c['got'])[:70]})" for c in bad)), flush=True)
        results.append(r)
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M", started)
    md = RESULTS_DIR / f"conversation_{'voice' if a.voice else 'text'}_{stamp}.md"
    md.write_text(report(results, a.voice, started), encoding="utf-8")
    (OUT_DIR / f"conversation_{stamp}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    counted = [r for r in results if not is_network(r["error"])]
    ok = sum(1 for r in counted if not r["error"] and all(c["ok"] for c in r["checks"]))
    print(f"\n{ok}/{len(counted)} scenarios fully passed ({len(results) - len(counted)} skipped: network).  Report: {md}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", action="store_true", help="speak answers with Mac voices (Bengali/Hindi/English)")
    ap.add_argument("--only", help="comma-separated scenario names")
    asyncio.run(main(ap.parse_args()))
