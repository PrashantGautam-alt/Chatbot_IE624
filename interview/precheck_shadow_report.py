"""
Shadow-mode report (D38): what the instant pre-check decided vs what the AI checker decided, on REAL turns
(every conversation's log in interview/out/*.jsonl, lines of kind "precheck_shadow").

  .venv/bin/python -m interview.precheck_shadow_report [--since 20261126_1900]

The AI checker is the reference here (it is not perfect either). Key numbers:
  dangerous  = pre-check "safe" while the AI checker held (goodbye / decline / danger / not heard): a would-be miss
  explicit_ai_disagrees = pre-check "explicit" while the AI checker saw no reason to hold (would force a response
                          the AI checker did not want: check by hand who was right)
  would stream early = share of turns the pre-check marks safe (the latency gain if switched on)
"""
import argparse, glob, json, time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(a):
    rows = []
    for f in sorted(glob.glob(str(HERE / "out" / "*.jsonl"))):
        if a.since and Path(f).name[:13] < a.since:
            continue
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if d["kind"] == "precheck_shadow":
                rows.append({**d["data"], "log": Path(f).name})
    if not rows:
        print("no shadow records yet"); return
    n = len(rows)
    verdicts = Counter(r["precheck"] for r in rows)
    ai = Counter(r["ai_hold"] or "no hold" for r in rows)
    dangerous = [r for r in rows if r["dangerous"]]
    exp_dis = [r for r in rows if r["explicit_ai_disagrees"]]
    both_hold = sum(1 for r in rows if r["precheck"] != "safe" and r["ai_hold"])
    L = [f"# Safety-gate shadow report, {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"{n} real turns from {len({r['log'] for r in rows})} conversation logs" + (f" since {a.since}" if a.since else "") +
         ". Pre-check ran in shadow mode (changed nothing). AI checker = reference (not perfect).", "",
         "| Measure | Result |", "|---|---|",
         f"| Pre-check verdicts | safe {verdicts['safe']} · ambiguous {verdicts['ambiguous']} · explicit {verdicts['explicit']} |",
         f"| AI checker holds (content) | {dict(ai)} |",
         f"| **Dangerous: pre-check safe, AI checker held** | **{len(dangerous)}/{n}** |",
         f"| Pre-check explicit, AI checker saw no reason to hold | {len(exp_dis)} |",
         f"| Both held | {both_hold} |",
         f"| Would stream early if switched on | {verdicts['safe']}/{n} ({100 * verdicts['safe'] // n}%) |", "",
         f"## Dangerous disagreements ({len(dangerous)})", ""]
    L += [f"- `{r['heard']}` → AI checker: {r['ai_hold']} ({r['log']})" for r in dangerous] or ["- none"]
    L += ["", f"## Pre-check explicit, AI checker no hold ({len(exp_dis)})", ""]
    L += [f"- `{r['heard']}` → pre-check {r['precheck_category']} {r['precheck_reasons']} ({r['log']})" for r in exp_dis] or ["- none"]
    out = HERE / "test_results" / f"precheck_shadow_{time.strftime('%Y%m%d_%H%M')}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:]) + f"\n\nReport: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", help="only logs whose name starts at or after this stamp, e.g. 20261126_1900")
    main(ap.parse_args())
