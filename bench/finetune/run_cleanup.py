"""Reconciliation and clean-up mixin (`Ownership`) for run_folo.py's Matrix."""

from __future__ import annotations

from concurrent.futures import wait
from pathlib import Path
import time

from folo_api import ApiError
import run_state

TERMINAL = {"completed", "failed", "stopped"}


def ended(run: dict) -> bool:
    cloud = run.get("cloud")
    return run["status"] in TERMINAL and (not cloud or cloud.get("phase") == "released")


def cost_of(run: dict) -> float | None:
    c = (run.get("cloud") or {}).get("cost_usd")
    return None if c is None else float(c)


class Ownership:
    discovery_attempts = 6

    def close(self) -> None:
        with self.lock:
            self.closing = True
        self.stop.set()

    def settle(self, futures, timeout_s: float) -> bool:
        _, running = wait([f for f in futures if not f.cancelled()], timeout=timeout_s)
        if running:
            self.log(f"{len(running)} worker(s) still busy after {timeout_s:.0f} s")
            self.unsettled = True
        return not running

    def discard(self, run: dict, stem: str) -> None:
        self.log(f"{stem}: {run['id']} repeats {run['name']} ({run['status']}): stopping it")
        with self.lock:
            self.discarded[run["id"]] = stem
            if (c := cost_of(run)) is not None:
                self.spent[run["id"]] = c
        if run["status"] not in TERMINAL and self.request_stop(run["id"], stem) is False:
            with self.lock:
                self.restop.add(run["id"])

    def reconcile(self) -> list[str]:
        try:
            runs = self.api.get("/api/runs")["runs"]
        except Exception as e:
            self.log(f"reconcile: could not list the server's runs: {e}")
            return []
        owned = [r for r in runs if run_state.owned(r.get("name"), self.state.owner)]
        with self.lock:
            tracked, inflight, known = dict(self.tracked), set(self.inflight), dict(self.discarded)
            for r in owned:
                if r["id"] in known and (c := cost_of(r)) is not None:
                    self.spent[r["id"]] = c
            restop = [r for r in owned if r["id"] in self.restop and not ended(r)]
        for r in restop:
            if self.request_stop(r["id"], known[r["id"]]) is not False:
                with self.lock:
                    self.restop.discard(r["id"])
        self.charge_ended_repeats(owned, tracked, inflight)
        live: dict[str, list[dict]] = {}
        for r in owned:
            if not ended(r) and r["id"] not in known:
                live.setdefault(r["name"], []).append(r)
        found = []
        for name, rs in live.items():
            if name in inflight:
                continue
            if (keep := tracked.get(name)) is None:
                if len(rs) < 2:
                    continue
                persisted = self.state.run_id(self.state.stem_of(name))
                keep = persisted if any(r["id"] == persisted for r in rs) else rs[-1]["id"]
            for r in rs:
                if r["id"] != keep:
                    self.discard(r, self.state.stem_of(name))
                    found.append(r["id"])
        return found

    def charge_ended_repeats(self, owned: list[dict], tracked: dict, inflight: set) -> None:
        with self.lock:
            for r in owned:
                keep = tracked.get(r["name"])
                if keep is not None and r["id"] != keep and r["name"] not in inflight and ended(r) and (c := cost_of(r)) is not None:
                    self.spent[r["id"]] = c

    def maybe_reconcile(self) -> None:
        if (now := time.monotonic()) - self.last_reconcile >= self.args.reconcile_s:
            self.last_reconcile = now
            self.reconcile()

    def discover(self) -> tuple[list[dict] | None, str | None]:
        try:
            return self.api.call("GET", "/api/runs", retries=self.discovery_attempts)["runs"], None
        except Exception as e:
            return None, str(e)

    def clean_up(self, wait_s: float | None = None, poll_s: float = 3) -> list[str]:
        wait_s = self.args.stop_wait_s if wait_s is None else wait_s
        with self.lock:
            runs, unresolved = {**self.active, **self.discarded}, dict(self.inflight)
        problems = [f"creation of {name} ({stem}) unresolved: its POST /api/runs had not returned when clean-up ran, so the run may exist; look for that name in the server's runs"
                    for name, stem in unresolved.items()]
        try:
            listing, why = self.discover()
            if listing is None:
                problems.append(f"could not list the server's runs ({why}): a run this matrix created without learning its id cannot be found or stopped from here")
                for stem, e in self.state.entries().items():
                    if (Path(self.results) / f"{stem}.json").is_file():
                        continue
                    if e.get("run_id"):
                        runs.setdefault(e["run_id"], stem)
                    elif e["name"] not in unresolved:
                        problems.append(f"creation intent {e['name']} ({stem}) unconfirmed: whether the server created it is not known; look for that name in the server's runs")
            else:
                owned = [r for r in listing if run_state.owned(r.get("name"), self.state.owner)]
                with self.lock:
                    tracked = dict(self.tracked)
                self.charge_ended_repeats(owned, tracked, set(unresolved))
                for r in owned:
                    if not ended(r):
                        runs.setdefault(r["id"], self.state.stem_of(r["name"]))
            unsent = {rid for rid, stem in runs.items() if self.request_stop(rid, stem) is False}
            deadline, pending = time.time() + wait_s, set(runs)
            while pending:
                for rid in sorted(pending):
                    try:
                        run = self.api.get(f"/api/runs/{rid}")
                    except Exception:
                        continue
                    if (c := cost_of(run)) is not None:
                        with self.lock:
                            self.spent[rid] = c
                    if ended(run):
                        pending.discard(rid)
                    elif rid in unsent and self.request_stop(rid, runs[rid]) is not False:
                        unsent.discard(rid)
                if not pending or time.time() >= deadline:
                    break
                time.sleep(poll_s)
            for rid in sorted(pending):
                problems.append(f"run {rid} ({runs[rid]}): {'its stop request got no answer' if rid in unsent else f'not seen ended within {wait_s:.0f} s'}")
        finally:
            problems += self.reap(set(runs))
        return problems

    def request_stop(self, rid: str, stem: str) -> bool | None:
        try:
            self.api.post(f"/api/runs/{rid}/stop")
            self.log(f"{stem}: stop requested ({rid})")
            return True
        except ApiError as e:
            if e.status == 409:
                return None
            self.log(f"{stem}: stop failed ({rid}): {e}")
            return None if e.status == 404 else False
        except Exception as e:
            self.log(f"{stem}: stop failed ({rid}): {e}")
            return False

    def reap(self, run_ids: set[str]) -> list[str]:
        if not run_ids:
            return []
        try:
            instances = self.api.get("/api/cloud/instances")["instances"]
        except ApiError as e:
            return [] if e.status < 500 else [f"could not list the cloud instances: {e}"]
        except Exception as e:
            return [f"could not list the cloud instances: {e}"]
        problems = []
        for inst in instances:
            if inst["status"] in ("terminated", "lost") or inst.get("run_id") not in run_ids:
                continue
            self.log(f"instance {inst['id']} ({inst['name']}) is {inst['status']}: terminating")
            what = f"instance {inst['id']} ({inst['name']}) of run {inst['run_id']}"
            try:
                got = self.api.call("DELETE", f"/api/cloud/instances/{inst['id']}")
            except Exception as e:
                problems.append(f"{what}: terminate failed: {e}")
                continue
            if (got or {}).get("status") != "terminated":
                problems.append(f"{what}: {(got or {}).get('status')}, not confirmed terminated")
        return problems

    def live_instances(self) -> list[dict]:
        try:
            return [i for i in self.api.get("/api/cloud/instances")["instances"] if i["status"] not in ("terminated", "lost")]
        except Exception:
            return []

    def unconfirmed(self, problems: list[str]) -> None:
        try:
            data_dir = self.api.get("/api/system").get("data_dir") or "<its data dir>"
        except Exception:
            data_dir = "<the server's data dir>"
        bar = "!" * 100
        for line in (
            bar, f"NOT CONFIRMED STOPPED ({len(problems)}): these may still be running and costing money",
            *(f"  {p}" for p in problems),
            f"finish by hand: folo cloud instances --data-dir {data_dir}",
            f"  then for each live instance of those runs: folo cloud terminate <instance id> --data-dir {data_dir}",
            f"  a run by its name: curl -s {self.args.server}/api/runs, find the name (ft-...-{self.state.owner}-...), its id",
            f"  and for each run still active: curl -X POST {self.args.server}/api/runs/<run id>/stop", bar,
        ):
            self.log(line)
