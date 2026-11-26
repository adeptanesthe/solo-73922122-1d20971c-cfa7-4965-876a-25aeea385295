#!/usr/bin/env python3
"""End-to-end HTTP demo for background-negative evidence / voxel labels.

Usage:
    python scripts/demo_background.py [base_url]

Defaults to http://localhost:8000 and needs only the Python standard library.

It tells the headline story:

    * register first-echo ray scans for three aligned frames,
    * batch-classify four voxels as conflict / occupied / background / unknown,
    * mask frame A's first-echo points, re-register that frame wholesale,
    * observe conflict -> background and occupied -> unknown while the
      background cell stays background,
    * pin the old evidence snapshot,
    * verify a failed resubmission preserves the old registration,
    * register a 2e15-wide empty segment without expanding it.

For a one-call version one can execute ``POST /demo/background`` in /docs.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")

PASS = 0
FAIL = 0


def call(method, path, body=None, allow_error=False):
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = json.loads(exc.read().decode("utf-8"))
        if allow_error:
            return exc.code, payload
        raise SystemExit(f"HTTP {exc.code} on {method} {path}: {payload}")


def check(name, ok, expected=None, actual=None):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}\n       expected={expected!r}\n       actual={actual!r}")


def upload(coords):
    n = len(coords)
    _, doc = call("POST", "/pointclouds", {
        "point_ids": list(range(1, n + 1)),
        "voxel_coords": coords,
        "features": [[1.0] for _ in coords],
    })
    return doc["frame_id"], doc["view_id"]


def register(frame_id, scans):
    return call("POST", "/background/registrations",
                {"frame_id": frame_id, "scans": scans})[1]


def labels(coords, version=None):
    path = "/background/query" + (f"?version={version}" if version is not None else "")
    return call("POST", path, {"voxel_coords": coords})[1]["labels"]


def main():
    print(f"Background-evidence demo against {BASE}")
    call("POST", "/admin/reset-background", {})

    # ---- Build the three aligned frames ----------------------------------
    fa, va = upload([[3, 3, 0], [5, 1, 1]])   # E echo, H echo
    fb, vb = upload([[3, 5, 0], [4, 3, 0]])   # sees past E along y; x corridor
    fc, vc = upload([[3, 6, 0], [5, 3, 0]])
    print(f"  frames A={fa}(view {va}) B={fb}(view {vb}) C={fc}(view {vc})")

    register(fa, [
        {"scan_id": "A-x", "view_id": va, "axis": "x", "direction": "+", "start": 0},
        {"scan_id": "A-x-start-on-echo", "view_id": va, "axis": 0,
         "direction": 1, "start": 5},
    ])
    register(fb, [
        {"view_id": vb, "axis": "y", "direction": "+", "start": 0},
        {"view_id": vb, "axis": "x", "direction": "+", "start": 0},
    ])
    reg_c = register(fc, [
        {"view_id": vc, "axis": 1, "direction": 1, "start": 0},
        {"view_id": vc, "axis": 0, "direction": 1, "start": 0},
    ])
    before_version = reg_c["evidence_version"]

    q = [[3, 3, 0], [5, 1, 1], [1, 3, 0], [9, 9, 9]]
    before = labels(q)
    expected_before = ["conflict", "occupied", "background", "unknown"]
    check("labels before masking first echo", before == expected_before,
          expected_before, before)

    # ---- Mask A's first-echo points and re-register the whole frame ------
    _, masked = call("POST", f"/views/{va}/mask", {"point_ids": [1, 2]})
    vm = masked["view_id"]
    reg_a2 = register(fa, [
        {"scan_id": "A-x", "view_id": vm, "axis": "x", "direction": "+", "start": 0},
        {"scan_id": "A-x-start-on-echo", "view_id": vm, "axis": 0,
         "direction": 1, "start": 5},
    ])
    after_version = reg_a2["evidence_version"]

    after = labels(q)
    expected_after = ["background", "unknown", "background", "unknown"]
    check("labels after masking first echo", after == expected_after,
          expected_after, after)

    pinned = labels(q, version=before_version)
    check("pinned pre-mask snapshot unchanged", pinned == expected_before,
          expected_before, pinned)
    latest_pinned_field = call(
        "POST", "/background/query",
        {"voxel_coords": q, "evidence_version": before_version},
    )[1]["evidence_version"]
    check("body evidence_version pins the same snapshot",
          latest_pinned_field == before_version,
          before_version, latest_pinned_field)

    changes = [(c, b, a) for c, b, a in zip(q, before, after) if b != a]
    check("exactly two labels change",
          changes == [([3, 3, 0], "conflict", "background"),
                      ([5, 1, 1], "occupied", "unknown")],
          "E conflict->background, H occupied->unknown", changes)

    # ---- Failed resubmission preserves the old registration --------------
    status, bad = call("POST", "/background/registrations", {
        "frame_id": fa,
        "scans": [{"view_id": vm, "axis": 9, "start": 0}],
    }, allow_error=True)
    check("invalid resubmission rejected 4xx", 400 <= status < 500,
          "4xx", (status, bad.get("code")))
    _, doc = call("GET", f"/background/registrations/{fa}")
    check("old registration retained (2 scans)", doc["scan_count"] == 2, 2,
          doc["scan_count"])
    check("labels still served from retained registration",
          labels(q) == expected_after, expected_after, labels(q))

    # ---- Giant empty segment stays an interval ----------------------------
    fg, vg = upload([[10 ** 15, 0, 0]])
    register(fg, [{"view_id": vg, "axis": "x", "direction": "+",
                   "start": -(10 ** 15)}])
    giant = labels([[0, 0, 0], [10 ** 15, 0, 0]])
    check("2e15-wide interval: unknown (1 empty frame) then occupied",
          giant == ["unknown", "occupied"],
          ["unknown", "occupied"], giant)

    # ---- Aliases -----------------------------------------------------------
    _, alias_doc = call("POST", "/evidence/query", {"voxel_coords": [[1, 3, 0]]})
    check("/evidence/query alias works", alias_doc["labels"] == ["background"],
          ["background"], alias_doc["labels"])

    print(f"\n{PASS} passed, {FAIL} failed")
    if FAIL:
        sys.exit(1)
    print("Background demo completed successfully. Open /docs -> "
          "POST /demo/background for the interactive version.")


if __name__ == "__main__":
    main()
