"""D48 test: the backup request (hedged_json) with FAKE models, so no API call and no quota is used.

Each fake model waits a set time and then answers (or fails like the real API: 404 / 503 / too slow).
Run (from chatbot/):  .venv/bin/python -m interview.hedge_test
"""
import asyncio, json, time

from interview.session import hedged_json

MAIN, OTHER, BACKUP = "main-lite", "other-lite", "backup-flash"


class FakeModels:
    def __init__(self, plan):
        self.plan = plan          # model -> (seconds, "ok" | "404" | "503")
        self.calls = []           # models asked, in order
        self.running = 0          # calls still in progress (to check that a cancel really stops them)

    async def generate_content(self, model, contents, config):
        self.calls.append(model)
        self.running += 1
        try:
            secs, result = self.plan[model]
            await asyncio.sleep(secs)
            if result != "ok":
                raise RuntimeError(f"{result} fake error")
            return type("R", (), {"text": json.dumps({"from": model})})()
        finally:
            self.running -= 1


class FakeClient:
    def __init__(self, plan):
        self.models = FakeModels(plan)
        self.aio = self


async def run(plan, **kw):
    c = FakeClient(plan)
    t = time.perf_counter()
    data, model = await hedged_json(c, "prompt", [MAIN, BACKUP, OTHER], timeout=5, budget=10,
                                    hedge_model=BACKUP, hedge_after=1.5, **kw)
    return model, round(time.perf_counter() - t, 2), c.models.calls


async def main():
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    # 1. normal day: main answers in 0.9 s -> no backup call at all
    model, s, calls = await run({MAIN: (0.9, "ok"), BACKUP: (0.6, "ok"), OTHER: (0.9, "ok")})
    check("main fast", model == MAIN and s < 1.2 and calls == [MAIN], f"{model} in {s} s, calls {calls}")

    # 2. last night's case: main hangs (would time out at 5 s) -> backup starts at 1.5 s, answers ~0.6 s later
    model, s, calls = await run({MAIN: (9, "ok"), BACKUP: (0.6, "ok"), OTHER: (0.9, "ok")})
    check("main hangs", model == BACKUP and 2.0 <= s < 2.5, f"{model} in {s} s (old code: ~7 s), calls {calls}")

    # 3. main slow but arrives first anyway (1.8 s; backup is slower today, 2 s) -> take main, cancel backup
    model, s, calls = await run({MAIN: (1.8, "ok"), BACKUP: (2.0, "ok"), OTHER: (0.9, "ok")})
    check("main wins race", model == MAIN and s < 2.0, f"{model} in {s} s, calls {calls}")

    # 4. main fails at once (503) -> next model in the list as before; backup only if that is slow
    model, s, calls = await run({MAIN: (0.05, "503"), BACKUP: (0.6, "ok"), OTHER: (0.9, "ok")})
    check("main 503", model == OTHER and s < 1.2, f"{model} in {s} s, calls {calls}")

    # 5. everything fails -> gives up (None) inside the 10 s budget; the conversation goes on without a verdict
    model, s, calls = await run({MAIN: (0.05, "503"), BACKUP: (0.05, "404"), OTHER: (0.05, "503")})
    check("all fail", model is None and s <= 10.5, f"gave up after {s} s, {len(calls)} calls")

    # 6. the page cancels the check (the voice model's own flag arrived) -> both calls really stop
    c = FakeClient({MAIN: (9, "ok"), BACKUP: (9, "ok"), OTHER: (9, "ok")})
    task = asyncio.create_task(hedged_json(c, "p", [MAIN, BACKUP, OTHER], timeout=5, budget=10,
                                           hedge_model=BACKUP, hedge_after=1.5))
    await asyncio.sleep(2.0)                     # both calls are running now
    both = c.models.running
    task.cancel()
    await asyncio.sleep(0.1)
    check("cancel", both == 2 and c.models.running == 0, f"running before {both}, after cancel {c.models.running}")

    print(f"\n{sum(results)}/{len(results)} passed")
    return all(results)


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(main()) else 1)
