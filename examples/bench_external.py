#!/usr/bin/env python3
"""Run any vision model on a FOLO benchmark and submit the entry (docs/BENCH.md, "Who can run").

Fill in `predict` below, then:
    python examples/bench_external.py --bench bn_3f9a --name my-detector
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

MODEL_CLASSES = None  # Class names when `predict` returns model indices (e.g. list(model.names.values())).
MAX_PART_BYTES = 32 << 20
MAX_BOXES = 1000


def predict(image_bytes):
    """Return detections as [(class_name_or_index, score_0_to_1, x1, y1, x2, y2), ...] in EXIF-upright pixel coords."""
    return []


class ApiError(Exception):
    pass


class Api:
    def __init__(self, server, token):
        self.base, self.token, self.requests, self.largest = server.rstrip("/") + "/api", token, 0, 0

    def request(self, path, body=None, method=None):
        data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
        if data is not None:
            self.largest = max(self.largest, len(data))
        req = urllib.request.Request(self.base + path, data=data, method=method or ("GET" if data is None else "POST"))
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        self.requests += 1
        try:
            with urllib.request.urlopen(req) as res:
                return res.read()
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read())["error"]
                msg = f"{err['code']}: {err['message']}" + (f" ({err['hint']})" if err.get("hint") else "")
            except (ValueError, KeyError):
                msg = str(e)
            raise ApiError(f"{req.method} {path}: {e.code} {msg}") from None
        except urllib.error.URLError as e:
            raise ApiError(f"cannot reach {self.base}: {e.reason}") from None

    def json(self, path, body=None):
        return json.loads(self.request(path, body))


def number(v, digits):
    v = round(float(v), digits)
    return int(v) if v == int(v) else v


def significant(v, digits=4):
    return float(f"{float(v):.{digits}g}")


def encode(records):
    return json.dumps({"predictions": records}, separators=(",", ":")).encode()


def cleanup(api, uri):
    try:
        api.request(f"{uri}/stop", {})
    except ApiError as e:
        return f"the entry could not be stopped, it is still on the benchmark: {e}"
    try:
        api.request(uri, method="DELETE")
    except ApiError as e:
        return f"the entry was stopped but could not be deleted, delete it by hand: {e}"
    return "the entry was stopped and deleted"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", default=os.environ.get("FOLO_SERVER", "http://127.0.0.1:7878"))
    p.add_argument("--token", default=os.environ.get("FOLO_TOKEN"), help="the server's token, when it has one")
    p.add_argument("--bench", required=True, help="the benchmark's id (GET /api/bench/benchmarks)")
    p.add_argument("--name", required=True, help="the entry's name on the leaderboard")
    p.add_argument("--conditions", action=argparse.BooleanOptionalAction, default=True,
                   help="also run every condition of the benchmark's plan (default: yes)")
    p.add_argument("--unscored", action="store_true", help="the model gives no confidences (scores are ignored)")
    args = p.parse_args()

    api = Api(args.server, args.token)
    try:
        bench = api.json(f"/bench/benchmarks/{args.bench}")
        images, offset = [], 0
        while True:
            page = api.json(f"/bench/benchmarks/{args.bench}/images?offset={offset}&limit=1000")
            images += [im["id"] for im in page["images"]]
            offset += len(page["images"])
            if offset >= page["total"] or not page["images"]:
                break
    except ApiError as e:
        sys.exit(str(e))
    classes = {c.lower(): i for i, c in enumerate(bench["classes"])}
    passes = [None] + ([(c["condition"], s) for c in bench["plan"]["conditions"] for s in c["severities"]] if args.conditions else [])
    unknown = {}

    def to_class(c):
        if isinstance(c, str):
            name = c
        elif MODEL_CLASSES is not None:
            name = MODEL_CLASSES[int(c)]
        else:
            return int(c) if 0 <= int(c) < len(bench["classes"]) else None
        i = classes.get(name.strip().lower())
        if i is None:
            unknown[name] = unknown.get(name, 0) + 1
        return i

    def record(image, data, v):
        boxes = sorted(
            ((min(max(float(s), 0.0), 1.0), k, x1, y1, x2, y2)
             for c, s, x1, y1, x2, y2 in predict(data) if (k := to_class(c)) is not None),
            key=lambda b: -b[0],
        )
        r = {"image": image, "boxes": [
            {"class": k, "score": significant(s), "x1": number(x1, 2), "y1": number(y1, 2), "x2": number(x2, 2), "y2": number(y2, 2)}
            for s, k, x1, y1, x2, y2 in boxes[:MAX_BOXES]]}
        if v is not None:
            r["condition"], r["severity"] = v
        return r

    try:
        entry = api.json(f"/bench/benchmarks/{args.bench}/entries", {
            "name": args.name, "contestant": {"kind": "external", "scored": not args.unscored, "open": True, "predictions": []},
        })
    except ApiError as e:
        sys.exit(str(e))
    uri, t0, parts_sent = f"/bench/benchmarks/{args.bench}/entries/{entry['id']}", time.time(), 0
    try:
        for n, v in enumerate(passes, 1):
            query = "" if v is None else f"?condition={v[0]}&severity={v[1]}"
            part, size, sent = [], 0, 0
            for image in images:
                r = record(image, api.request(f"/bench/benchmarks/{args.bench}/images/{image}{query}"), v)
                grown = len(json.dumps(r, separators=(",", ":"))) + 1
                if part and size + grown > MAX_PART_BYTES:
                    api.request(f"{uri}/predictions", encode(part))
                    part, size, sent = [], 0, sent + 1
                part.append(r)
                size += grown
            api.request(f"{uri}/predictions", encode(part))
            parts_sent += sent + 1
            what = "unchanged" if v is None else f"{v[0]} {v[1]}"
            print(f"pass {n}/{len(passes)} ({what}): {len(images)} images in {sent + 1} part{'s' if sent else ''}, {time.time() - t0:.0f} s",
                  file=sys.stderr, flush=True)
        entry = api.json(f"{uri}/finish", {})
    except BaseException as e:
        what = cleanup(api, uri)
        if isinstance(e, ApiError):
            sys.exit(f"{e} ({what})")
        print(f"bench_external: {what}", file=sys.stderr)
        raise
    if unknown:
        print(f"dropped detections of classes the benchmark does not have: {unknown}", file=sys.stderr)
    score = entry["score"]
    print(json.dumps({
        "entry": entry["id"], "score": score["total"], "partial": score["partial"],
        "map50_95": entry["map50_95"], "ci95": entry.get("ci95"),
        "axes": {a["axis"]: a["value"] for a in score["axes"]},
        "parts": parts_sent, "requests": api.requests, "largest_body_bytes": api.largest,
    }, indent=2))


if __name__ == "__main__":
    main()
