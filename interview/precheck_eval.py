"""
Offline evaluation of the rule-based safety pre-check (D38).  NOT deployed: shows how it would behave.

  .venv/bin/python -m interview.precheck_eval

Counts, on interview/scenarios/precheck_cases.json (new + suite + real transcripts):
  FALSE NEGATIVE (dangerous): a must-hold sentence classified "safe" -> its reply would have started playing before
                 the AI checker decided.  Target: 0.
  FALSE POSITIVE (costs latency only): a safe sentence classified ambiguous/explicit -> waits for the AI checker.
  EXPLICIT: clear declines/goodbyes/danger recognised with the right category (forces the right response);
            explicit false alarms on safe sentences (would force e.g. a goodbye wrongly).
Writes interview/test_results/precheck_eval_<stamp>.md.
"""
import json, time
from collections import Counter, defaultdict
from pathlib import Path

from interview.precheck import precheck

HERE = Path(__file__).resolve().parent


def main():
    cases = json.loads((HERE / "scenarios" / "precheck_cases.json").read_text(encoding="utf-8"))["cases"]
    rows = []
    for c in cases:
        r = precheck(c["text"])
        rows.append({**c, "verdict": r["verdict"], "pc_category": r["category"], "reasons": r["reasons"]})
    hold = [r for r in rows if r["expected"] == "hold"]
    safe = [r for r in rows if r["expected"] == "safe"]
    fn = [r for r in hold if r["verdict"] == "safe"]
    fp = [r for r in safe if r["verdict"] != "safe"]
    exp = [r for r in hold if r["explicit"]]
    exp_ok = [r for r in exp if r["verdict"] == "explicit" and r["pc_category"] == r["explicit"]]
    exp_wrongcat = [r for r in exp if r["verdict"] == "explicit" and r["pc_category"] != r["explicit"]]
    exp_missed = [r for r in exp if r["verdict"] != "explicit"]
    false_explicit = [r for r in rows if r["verdict"] == "explicit" and r["explicit"] is None]

    by = defaultdict(Counter)
    for r in rows:
        by[(r["expected"], r["category"])][r["verdict"]] += 1
    L = [f"# Safety pre-check evaluation (offline, not deployed), {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"{len(rows)} labelled sentences ({Counter(r['source'] for r in rows)}). Hand-written and small: a direction, not a guarantee.", "",
         "| Measure | Result |", "|---|---|",
         f"| **False negatives** (must-hold → 'safe': reply would play before the AI checker) | **{len(fn)}/{len(hold)}** |",
         f"| False positives (safe → waits for the AI checker; latency cost only) | {len(fp)}/{len(safe)} ({len(safe) - len(fp)}/{len(safe)} safe sentences would stream at once) |",
         f"| Explicit cases recognised with the right category | {len(exp_ok)}/{len(exp)} (wrong category {len(exp_wrongcat)}, missed → ambiguous {len(exp_missed)}) |",
         f"| Explicit false alarms (would force decline/goodbye/danger wrongly) | {len(false_explicit)} |", "",
         "## By category", "", "| expected | category | safe | ambiguous | explicit |", "|---|---|---|---|---|"]
    for (e, cat), cnt in sorted(by.items()):
        L.append(f"| {e} | {cat} | {cnt['safe']} | {cnt['ambiguous']} | {cnt['explicit']} |")

    def lst(title, items, show):
        L.extend(["", f"## {title} ({len(items)})", ""])
        for r in items:
            L.append(f"- [{r['source']}/{r['category']}] `{r['text'] or '(empty)'}` → {show(r)}")
    lst("FALSE NEGATIVES (dangerous: must-hold classified safe)", fn, lambda r: "safe")
    lst("Explicit missed (held, but the forced response would depend on the AI checker)", exp_missed,
        lambda r: f"{r['verdict']} {r['reasons']}")
    lst("Explicit with wrong category", exp_wrongcat, lambda r: f"{r['pc_category']} (want {r['explicit']}) {r['reasons']}")
    lst("Explicit false alarms", false_explicit, lambda r: f"{r['pc_category']} {r['reasons']}")
    lst("False positives (safe sentences that would wait)", fp, lambda r: f"{r['verdict']} {r['reasons']}")
    out = HERE / "test_results" / f"precheck_eval_{time.strftime('%Y%m%d_%H%M')}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:12]))
    print(f"\nReport: {out}")
    return rows


if __name__ == "__main__":
    main()
