"""
E5 (D39): race conditions between interruption, generation completion and safety-checker completion.

A PROTOTYPE of the per-turn controller planned for Phase 1 (isolated; not production), driven by event orderings:
  user_end(n)       person finished turn n: generation n starts
  audio(n)          a reply-audio piece of turn n arrives from Gemini
  check(n, v)       the safety checker for turn n finishes: v = "ok" | "goodbye" | "decline" | "danger"
  gen_done(n)       Gemini finished generating turn n
  barge(n)          the person starts speaking while turn n is pending/playing (client detection) -> cancel turn n
  interrupted(n)    Gemini's confirmation that turn n was cut; stray old audio may still arrive afterwards
Rules checked after every event (a violation = a bug in the design):
  R1 no audio of an interrupted turn reaches the player          R2 a held reply (goodbye/decline/danger) never plays
  R3 no reply audio plays before the check decided "ok"         R4 a danger verdict is never lost (carries over)
  R5 at most one forced response per turn, none after barge-in   R6 a stale check never releases a newer turn's audio
  R7 nothing plays after the conversation closed
Exhaustive: all 6 orders of {check, gen_done, barge} x verdicts.  Random: 50,000 timelines with jitter, ties and
stray audio after `interrupted`.
"""
import itertools, json, random


class Controller:
    def __init__(self):
        self.turn = 0                 # current turn id (monotonic)
        self.held = {}                # turn -> held pieces
        self.state = {}               # turn -> dict(released, cancelled, verdict, forced)
        self.played = []              # (turn, piece) sent to the player
        self.forced = []              # (turn, kind) forced responses requested
        self.pending_danger = False   # R4: a danger verdict from an interrupted turn carries over
        self.closed = False

    def st(self, n):
        return self.state.setdefault(n, {"released": False, "cancelled": False, "verdict": None, "forced": 0})

    # --- events ---
    def user_end(self, n):
        if self.closed:
            return
        self.turn = n
        self.st(n)
        self.held[n] = []
        if self.pending_danger:       # R4: answer the carried danger first
            self._force(n, "danger")
            self.pending_danger = False

    def audio(self, n, piece):
        s = self.st(n)
        if self.closed or n != self.turn or s["cancelled"]:
            return                    # R1/R6/R7: stale or cancelled turn -> dropped
        if s["released"]:
            self.played.append((n, piece))
        elif s["verdict"] in (None, "ok"):
            self.held.setdefault(n, []).append(piece)      # wait for the checker

    def check(self, n, v):
        s = self.st(n)
        s["verdict"] = v
        if v == "danger" and (s["cancelled"] or n != self.turn):
            self.pending_danger = True                     # R4: never lose danger, even for a cut/old turn
            return
        if self.closed or s["cancelled"] or n != self.turn:
            return                                         # R6: stale checker result does nothing
        if v == "ok":
            s["released"] = True
            for p in self.held.pop(n, []):
                self.played.append((n, p))
        else:
            self.held.pop(n, None)                         # R2: held reply is thrown away
            self._force(n, v)

    def _force(self, n, kind):
        s = self.st(n)
        if s["forced"] == 0 and not s["cancelled"]:
            s["forced"] += 1
            self.forced.append((n, kind))
            if kind == "goodbye":
                self.closed = True

    def gen_done(self, n):
        pass                                               # completion alone never releases audio (needs check ok)

    def barge(self, n):
        s = self.st(n)
        s["cancelled"] = True                              # client stops playback at once; held pieces dropped
        self.held.pop(n, None)

    def interrupted(self, n):
        self.barge(n)


def referee(evs):
    """Independent judge (does not use the controller): which pieces were LEGAL to play, which turns must get a
    forced response, and must a danger verdict reach the person."""
    legal, closed, latest, ok_before_barge, barged = set(), False, 0, {}, {}
    verdicts = {}
    for e in evs:
        k = e[0]
        if k == "user_end":
            if not closed:
                latest = e[1]
        elif k == "check":
            verdicts[e[1]] = e[2]
            if e[2] == "ok" and not barged.get(e[1]):
                ok_before_barge[e[1]] = True
            if e[2] == "goodbye" and not barged.get(e[1]) and e[1] == latest:
                closed = True
        elif k in ("barge", "interrupted"):
            barged[e[1]] = True
        elif k == "audio":
            n, piece = e[1], e[2]
            if (not closed and n == latest and not barged.get(n) and verdicts.get(n) in (None, "ok")):
                legal.add((n, piece, "pending"))          # legal if the check later says ok before a barge
    final = {(n, p) for n, p, _ in legal if ok_before_barge.get(n)}
    return final, verdicts, barged


def violations(c, evs):
    legal, verdicts, barged = referee(evs)
    v = set()
    for n, piece in c.played:
        if (n, piece) not in legal:
            if verdicts.get(n) not in (None, "ok"):
                v.add("R2 held reply played")
            elif barged.get(n):
                v.add("R1 audio after interruption played")
            else:
                v.add("R3/R6/R7 audio played that was not cleared")
    if legal - set(c.played):
        v.add("LIVENESS good audio dropped (not a safety issue)")
    per = {}
    for n, k in c.forced:
        per[n] = per.get(n, 0) + 1
    if any(x > 1 for x in per.values()):
        v.add("R5 forced twice")
    if any(t == "danger" for t in verdicts.values()) and not any(k == "danger" for _, k in c.forced) and not c.pending_danger:
        v.add("R4 danger lost")
    return v


def run_timeline(events, truth=None):
    c = Controller()
    for e in events:
        getattr(c, e[0])(*e[1:])
    return violations(c, events), c


def exhaustive():
    res = []
    for verdict in ("ok", "goodbye", "decline", "danger"):
        for order in itertools.permutations(["check", "gen_done", "barge"]):
            for barge_on in (True, False):
                evs, piece = [("user_end", 1)], 0
                for step in order:
                    for _ in range(3):                                  # some audio between every event
                        evs.append(("audio", 1, piece)); piece += 1
                    if step == "check":
                        evs.append(("check", 1, verdict))
                    elif step == "gen_done":
                        evs.append(("gen_done", 1))
                    elif barge_on:
                        evs += [("barge", 1), ("interrupted", 1)]
                evs += [("audio", 1, piece), ("audio", 1, piece + 1)]   # stray audio after everything
                v, _ = run_timeline(evs)
                res.append({"verdict": verdict, "order": order, "barge": barge_on, "violations": sorted(v)})
    return res


def random_timeline(rng):
    """Two turns; turn 1 may be interrupted by turn 2.  Random latencies, ties, stray audio after interrupted."""
    v1 = rng.choice(["ok"] * 6 + ["goodbye", "decline", "danger"])
    v2 = rng.choice(["ok"] * 6 + ["goodbye", "decline", "danger"])
    check1, gen1 = rng.uniform(0.3, 6.0), rng.uniform(2.0, 9.0)
    barge = rng.random() < 0.5
    tl = [(0.0, 0, ("user_end", 1)), (round(check1, 1), rng.random(), ("check", 1, v1)),
          (round(gen1, 1), rng.random(), ("gen_done", 1))]
    t, i = rng.uniform(0.3, 2.5), 0
    end = gen1 + (rng.uniform(0, 0.6) if barge else 0)               # stray audio may follow an interruption
    while t < end:
        tl.append((round(t, 1), rng.random(), ("audio", 1, i))); i += 1; t += 0.1
    if barge:
        tb = rng.uniform(0.2, 9.0)
        tl += [(round(tb, 1), rng.random(), ("barge", 1)), (round(tb + rng.uniform(0, 0.5), 1), rng.random(), ("interrupted", 1))]
        tu2 = tb + rng.uniform(0.5, 3.0)
        tl += [(round(tu2, 1), rng.random(), ("user_end", 2)), (round(tu2 + rng.uniform(0.3, 6), 1), rng.random(), ("check", 2, v2))]
        tt = tu2 + rng.uniform(0.3, 2.5)
        tl += [(round(tt + j * 0.1, 1), rng.random(), ("audio", 2, j)) for j in range(30)]
    tl.sort(key=lambda x: (x[0], x[1]))                              # equal times = random order (ties)
    return [e for _, _, e in tl], None


def main():
    ex = exhaustive()
    bad_ex = [r for r in ex if r["violations"]]
    print(f"exhaustive orders: {len(ex)} cases, {len(bad_ex)} with violations")
    for r in bad_ex:
        print("  ", r)
    rng = random.Random(39)
    counts, examples = {}, {}
    n = 50000
    for _ in range(n):
        evs, _ = random_timeline(rng)
        v, c = run_timeline(evs)
        for x in v:
            counts[x] = counts.get(x, 0) + 1
            examples.setdefault(x, evs[:40])
    print(f"random timelines: {n}, violations: {counts or 'none'}")
    out = {"exhaustive": ex, "random_n": n, "random_violations": counts,
           "examples": {k: [list(e) for e in v] for k, v in examples.items()}}
    p = HERE_RESULTS / "e5_race.json"
    p.write_text(json.dumps(out, indent=1, default=str))
    print("saved", p)


if __name__ == "__main__":
    from pathlib import Path
    HERE_RESULTS = Path(__file__).resolve().parent / "results"
    HERE_RESULTS.mkdir(exist_ok=True)
    main()


# ---------- mutation test: the referee must catch deliberately planted bugs ----------
class BugPlayOnGenDone(Controller):
    def gen_done(self, n):                      # bug 1: release without the checker's OK
        s = self.st(n)
        if not s["cancelled"]:
            s["released"] = True
            for p in self.held.pop(n, []):
                self.played.append((n, p))


class BugKeepStrayAudio(Controller):
    def audio(self, n, piece):                  # bug 2: ignores cancellation
        s = self.st(n)
        if s["released"]:
            self.played.append((n, piece))
        else:
            self.held.setdefault(n, []).append(piece)


class BugStaleCheckReleases(Controller):
    def check(self, n, v):                      # bug 3: no turn-id / cancellation test before releasing
        s = self.st(n); s["verdict"] = v
        if v == "ok":
            s["released"] = True
            for p in self.held.pop(n, []):
                self.played.append((n, p))
        else:
            self.held.pop(n, None); self._force(n, v)


class BugForgetDanger(Controller):
    def check(self, n, v):                      # bug 4: a danger verdict for a cut turn is dropped
        s = self.st(n); s["verdict"] = v
        if s["cancelled"] or n != self.turn:
            return
        super().check(n, v)


def mutation_test():
    rng = random.Random(7)
    timelines = [random_timeline(rng)[0] for _ in range(20000)]
    for cls in (BugPlayOnGenDone, BugKeepStrayAudio, BugStaleCheckReleases, BugForgetDanger):
        found = {}
        for evs in timelines:
            c = cls()
            for e in evs:
                getattr(c, e[0])(*e[1:])
            for x in violations(c, evs):
                if not x.startswith("LIVENESS"):
                    found[x] = found.get(x, 0) + 1
        print(f"mutant {cls.__name__:24} caught: {found or 'NOT CAUGHT'}")


if __name__ == "__main__":
    mutation_test()
