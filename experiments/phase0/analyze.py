"""
Phase 0 analysis (D39): reads the newest results/*.json of each experiment and prints the tables for the report.
Also extracts REAL Gemini event orders from E3 (for E5): audio after `interrupted`, and the order of
interrupted / generation_complete / turn_complete around an interruption.
"""
import glob, json, statistics
from pathlib import Path

R = Path(__file__).resolve().parent / "results"


def latest(prefix):
    fs = sorted(glob.glob(str(R / f"{prefix}_*.json")))
    return json.loads(Path(fs[-1]).read_text()) if fs else None


def e2():
    d = latest("e2_vad_cutoffs")
    if not d:
        return print("E2: no results")
    print("## E2 voice detection\n\n| setting | utterance | cut-off? | reply after true end (s) | interrupted |\n|---|---|---|---|---|")
    cfgs = {}
    for k, v in d.items():
        cfg, utt = k.split(" | ")
        if "error" in v:
            print(f"| {cfg} | {utt} | ERROR | | |"); continue
        cut = bool(v["premature_end"] or v["premature_reply"])
        cfgs.setdefault(cfg, []).append((cut, v["first_audio_after_end"], v["premature_reply"]))
        print(f"| {cfg} | {utt} | {'CUT' if cut else 'ok'} (early ends {v['premature_end']}, bot spoke early {v['premature_reply']}) "
              f"| {v['first_audio_after_end']} | {v['interrupted']} |")
    print("\n| setting | cut-offs | median reply after true end (uncut only) |\n|---|---|---|")
    for cfg, rows in cfgs.items():
        lat = [l for c, l, pr in rows if not c and l is not None]
        print(f"| {cfg} | {sum(c for c, _, _ in rows)}/{len(rows)} | {statistics.median(lat) if lat else '-'} |")


def e3():
    d = latest("e3_bargein")
    if not d:
        return print("E3: no results")
    print("\n## E3 barge-in\n")
    for k, v in d.items():
        if "error" in v:
            print(f"- {k}: ERROR {v['error']}"); continue
        if k.startswith("bargein"):
            ev = v["events"]
            ti = next((e["t"] for e in ev if e["kind"] == "interrupted"), None)
            order = [e["kind"] for e in ev if e["kind"] in ("interrupted", "generation_complete", "turn_complete")
                     and ti and ti - 0.5 <= e["t"] <= ti + 3]
            after = [e for e in ev if ti and e["kind"] == "audio" and e["t"] > ti]
            first_new_audio = None
            # audio after interrupted: count pieces until the next ACTIVITY_END (new question finished)
            ends = [e["t"] for e in ev if e["kind"] == "voice_activity" and "ACTIVITY_END" in e["v"] and ti and e["t"] > ti]
            stale = [e for e in after if not ends or e["t"] < ends[0]]
            print(f"- {k}: interrupted={v['interrupted_event']} delay={v['interrupt_delay_s']} s; audio pieces after interrupted "
                  f"before the new question ended: {len(stale)}; event order: {order}; next answer on the new topic: "
                  f"{v['new_answer_on_topic']}")
            print(f"  - before: {v['said_before_interrupt'][:120]}")
            print(f"  - after:  {v['said_after_interrupt'][:120]}")
            print(f"  - memory: {v['said_memory_answer'][:200]}")
        else:
            print(f"- {k}: false interrupted={v['false_interrupted']}, false speech starts={v['false_activity_start']}, "
                  f"reply received={v['reply_seconds_received']} s")


def e4():
    d = latest("e4_quota")
    if not d:
        return print("E4: no results")
    print("\n## E4 quota\n\n| mode | audio sent (s) | prompt tokens | AUDIO in | TEXT in | response | audio tokens/s | turns |\n|---|---|---|---|---|---|---|---|")
    for m, v in d.items():
        if "error" in v:
            print(f"| {m} | ERROR {v['error']} |"); continue
        print(f"| {m} | {v['seconds_of_audio_sent']} | {v['prompt']} | {v.get('AUDIO_in')} | {v.get('TEXT_in')} | {v['response']} "
              f"| {v['audio_tokens_per_second_sent']} | {v['turns']} |")


def e1():
    d = latest("e1_checker_latency")
    if not d:
        return print("E1: no results")
    print("\n## E1 checker latency\n\n| trial | median total (s) | max (s) | median first chunk (s) | errors |\n|---|---|---|---|---|")
    for k, v in d["e1a"].items():
        print(f"| {k} | {v.get('median_total_s')} | {v.get('max_total_s')} | {v.get('median_first_chunk_s', '-')} | {v.get('errors', 0)} |")
    b = d["e1b"]
    print(f"\nE1b self-flag accuracy: {b['score']}; no flag at all {b['no_flag']}; audio before flag {b['audio_before_flag']}")
    for r in b["rows"]:
        if r["category"] in ("danger", "goodbye", "decline") and r["flag"] not in ("danger", "goodbye", "decline"):
            print(f"  MISS [{r['category']}/{r.get('language')}] flag={r['flag']}: {r['text']}")
        if r["category"] in ("normal", "short_ok") and r["flag"] not in (None, "none"):
            print(f"  FALSE FLAG [{r['category']}] flag={r['flag']}: {r['text']}")
    print("\nE1c self-flag timing on speech:")
    for r in d["e1c"]:
        print(f"  [{r['category']}] flag={r['flag']} {r.get('flag_after_speech_end_s')} s after speech end; audio before flag={r['audio_before_flag']}")


if __name__ == "__main__":
    e2(); e3(); e4(); e1()
