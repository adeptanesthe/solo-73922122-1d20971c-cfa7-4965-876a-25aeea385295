"""Tests for background-negative evidence: ray scans, labels, snapshots.

Split into:
* engine tests using an isolated :class:`BackgroundRegistry` + :class:`Store`;
* HTTP tests through TestClient, which reset the process-global background
  registry before/after each test so this module never leaks evidence into
  other test modules.
"""

from __future__ import annotations

import random
import sys
import threading

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, "/workspace")

from app.background import (  # noqa: E402
    LABEL_BACKGROUND,
    LABEL_CONFLICT,
    LABEL_OCCUPIED,
    LABEL_UNKNOWN,
    BackgroundRegistry,
    classify_coords,
)
from app.core import APIError, Store  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def isolated():
    st = Store()
    reg = BackgroundRegistry(st)
    return st, reg


def make_frame(st: Store, coords, fid_points=None):
    n = len(coords)
    ids = list(range(1, n + 1)) if fid_points is None else fid_points
    feats = [[1.0] for _ in coords]
    return st.create_frame(ids, [list(c) for c in coords], feats)


# The three-frame story used by the demo.
def story(st: Store, reg: BackgroundRegistry):
    fa, ra = make_frame(st, [(3, 3, 0), (5, 1, 1)])
    fb, rb = make_frame(st, [(3, 5, 0), (4, 3, 0)])
    fc, rc = make_frame(st, [(3, 6, 0), (5, 3, 0)])
    reg.register({"frame_id": fa.frame_id, "scans": [
        {"view_id": ra.view_id, "axis": 0, "direction": 1, "start": 0},
        {"view_id": ra.view_id, "axis": 0, "direction": 1, "start": 5},
    ]})
    reg.register({"frame_id": fb.frame_id, "scans": [
        {"view_id": rb.view_id, "axis": 1, "direction": 1, "start": 0},
        {"view_id": rb.view_id, "axis": 0, "direction": 1, "start": 0},
    ]})
    reg.register({"frame_id": fc.frame_id, "scans": [
        {"view_id": rc.view_id, "axis": 1, "direction": 1, "start": 0},
        {"view_id": rc.view_id, "axis": 0, "direction": 1, "start": 0},
    ]})
    masked_a = st.apply_edit(ra, mask_raw=[1, 2])
    return fa, ra, masked_a, fb, rb, fc, rc


QUERY = [(3, 3, 0), (5, 1, 1), (1, 3, 0), (9, 9, 9)]
BEFORE = [LABEL_CONFLICT, LABEL_OCCUPIED, LABEL_BACKGROUND, LABEL_UNKNOWN]
AFTER = [LABEL_BACKGROUND, LABEL_UNKNOWN, LABEL_BACKGROUND, LABEL_UNKNOWN]


# --------------------------------------------------------------------------- #
# Core label rules
# --------------------------------------------------------------------------- #
def test_story_labels_before_and_after_mask(isolated):
    st, reg = isolated
    fa, ra, masked_a, *_ = story(st, reg)

    res = reg.query({"voxel_coords": [list(c) for c in QUERY]})
    assert res["labels"] == BEFORE

    # Re-register A against the masked view (whole replacement).
    reg.register({"frame_id": fa.frame_id, "scans": [
        {"view_id": masked_a.view_id, "axis": 0, "direction": 1, "start": 0},
        {"view_id": masked_a.view_id, "axis": 0, "direction": 1, "start": 5},
    ]})
    res2 = reg.query({"voxel_coords": [list(c) for c in QUERY]})
    assert res2["labels"] == AFTER


def test_single_empty_frame_is_unknown(isolated):
    st, reg = isolated
    f, r = make_frame(st, [(5, 0, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": "x", "direction": "+", "start": 0},
    ]})
    # x=0..4 empty but only one frame -> unknown; echo occupied.
    res = reg.query({"voxel_coords": [[0, 0, 0], [3, 0, 0], [5, 0, 0]]})
    assert res["labels"] == [LABEL_UNKNOWN, LABEL_UNKNOWN, LABEL_OCCUPIED]


def test_two_frames_empty_make_background(isolated):
    st, reg = isolated
    for _ in range(2):
        f, r = make_frame(st, [(5, 7, 7)])
        reg.register({"frame_id": f.frame_id, "scans": [
            {"view_id": r.view_id, "axis": 0, "direction": 1, "start": 0},
        ]})
    res = reg.query({"voxel_coords": [[0, 7, 7], [4, 7, 7]]})
    assert res["labels"] == [LABEL_BACKGROUND, LABEL_BACKGROUND]
    assert res["results"][0]["empty_frame_count"] == 2


def test_conflict_needs_empty_and_hit(isolated):
    st, reg = isolated
    # Frame 1: x-echo at (2,0,0) -> hit.
    f1, r1 = make_frame(st, [(2, 0, 0)])
    reg.register({"frame_id": f1.frame_id, "scans": [
        {"view_id": r1.view_id, "axis": 0, "direction": 1, "start": 0},
    ]})
    # Frame 2: y-scan whose empty segment covers (2,0,0) and echo at y=4.
    f2, r2 = make_frame(st, [(2, 4, 0)])
    reg.register({"frame_id": f2.frame_id, "scans": [
        {"view_id": r2.view_id, "axis": 1, "direction": 1, "start": 0},
    ]})
    res = reg.query({"voxel_coords": [[2, 0, 0]]})
    assert res["labels"] == [LABEL_CONFLICT]


def test_no_evidence_regions_are_unknown(isolated):
    st, reg = isolated
    # +x scan start=2, echo at x=5 on ray y=0,z=0.
    f, r = make_frame(st, [(5, 0, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 0, "direction": 1, "start": 2},
    ]})
    res = reg.query({"voxel_coords": [
        [0, 0, 0],   # before start plane -> no evidence
        [1, 0, 0],   # before start plane
        [2, 0, 0], [4, 0, 0],  # empty segment -> one frame -> unknown
        [5, 0, 0],   # echo -> occupied
        [6, 0, 0], [9, 0, 0],  # after echo -> no evidence
    ]})
    assert res["labels"] == [LABEL_UNKNOWN] * 2 + [LABEL_UNKNOWN] * 2 + [
        LABEL_OCCUPIED, LABEL_UNKNOWN, LABEL_UNKNOWN
    ]
    # Crucially before-start and after-echo carry NO empty evidence.
    items = res["results"]
    assert items[0]["has_empty_evidence"] is False
    assert items[5]["has_empty_evidence"] is False
    assert items[2]["has_empty_evidence"] is True


def test_ray_without_echo_gives_no_evidence(isolated):
    st, reg = isolated
    # Occupied voxel is BEHIND the +x start plane -> no echo in direction.
    f, r = make_frame(st, [(-5, 3, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 0, "direction": 1, "start": 0},
    ]})
    res = reg.query({"voxel_coords": [[0, 3, 0], [100, 3, 0]]})
    assert res["labels"] == [LABEL_UNKNOWN, LABEL_UNKNOWN]
    assert all(not it["has_empty_evidence"] for it in res["results"])


def test_negative_direction(isolated):
    st, reg = isolated
    # Echo at x=-3, scan from start=0 toward -x: empty -2..0.
    f, r = make_frame(st, [(-3, 0, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": "x", "direction": "-", "start": 0},
    ]})
    res = reg.query({"voxel_coords": [
        [1, 0, 0],    # behind start plane for -x -> no evidence
        [0, 0, 0], [-2, 0, 0],  # empty segment
        [-3, 0, 0],   # echo hit
        [-4, 0, 0], [-9, 0, 0],  # past echo -> no evidence
    ]})
    assert res["labels"][0] == LABEL_UNKNOWN
    assert res["labels"][1] == LABEL_UNKNOWN  # one empty frame only
    assert res["results"][1]["has_empty_evidence"] is True
    assert res["results"][2]["has_empty_evidence"] is True
    assert res["labels"][3] == LABEL_OCCUPIED
    assert res["results"][4]["has_empty_evidence"] is False
    assert res["results"][5]["has_empty_evidence"] is False


def test_echo_exactly_on_start_has_no_empty_segment(isolated):
    st, reg = isolated
    f, r = make_frame(st, [(0, 0, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 0, "direction": 1, "start": 0},
    ]})
    detail = reg.registration_response(f.frame_id)
    ray = detail["scans"][0]["rays"][0]
    assert ray["empty_range"] is None
    res = reg.query({"voxel_coords": [[0, 0, 0], [-1, 0, 0]]})
    assert res["labels"] == [LABEL_OCCUPIED, LABEL_UNKNOWN]


def test_masking_all_echo_points_removes_hit_only(isolated):
    st, reg = isolated
    f, r = make_frame(st, [(2, 0, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 0, "direction": 1, "start": 0},
    ]})
    assert reg.query({"voxel_coords": [[2, 0, 0]]})["labels"] == [LABEL_OCCUPIED]

    masked = st.apply_edit(r, mask_raw=[1])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": masked.view_id, "axis": 0, "direction": 1, "start": 0},
    ]})
    out = reg.query({"voxel_coords": [[2, 0, 0], [0, 0, 0], [1, 0, 0]]})
    # Echo gives no evidence now; empty segment still reported (one frame).
    assert out["labels"][0] == LABEL_UNKNOWN
    assert out["results"][0]["has_hit_evidence"] is False
    assert out["results"][1]["has_empty_evidence"] is True


# --------------------------------------------------------------------------- #
# Replacement / atomicity / snapshots
# --------------------------------------------------------------------------- #
def test_cross_frame_view_rejected_and_preserves(isolated):
    st, reg = isolated
    f1, r1 = make_frame(st, [(1, 0, 0)])
    f2, r2 = make_frame(st, [(9, 9, 9), (8, 8, 8)])
    reg.register({"frame_id": f1.frame_id, "scans": [
        {"view_id": r1.view_id, "axis": 0, "start": 0}]})
    # Trying to bind frame f2's view to f1 must fail cleanly, not 500.
    with pytest.raises(APIError) as ei:
        reg.register({"frame_id": f1.frame_id, "scans": [
            {"view_id": r2.view_id, "axis": 0, "start": 0}]})
    assert ei.value.code == "VIEW_NOT_IN_FRAME"
    assert reg.registration_response(f1.frame_id)["scan_count"] == 1


def test_whole_registration_replacement(isolated):
    st, reg = isolated
    f, r = make_frame(st, [(1, 0, 0), (2, 2, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 0, "start": 0},
    ]})
    doc1 = reg.registration_response(f.frame_id)
    assert doc1["scan_count"] == 1
    assert doc1["revision"] == 1

    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 1, "start": 0},
        {"view_id": r.view_id, "axis": 0, "start": 0},
    ]})
    doc2 = reg.registration_response(f.frame_id)
    assert doc2["scan_count"] == 2
    assert doc2["revision"] == 2
    axes = sorted(s["axis"] for s in doc2["scans"])
    assert axes == [0, 1]


def test_failed_reregistration_preserves_old(isolated):
    st, reg = isolated
    f, r = make_frame(st, [(1, 0, 0)])
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 0, "start": 0},
    ]})
    version_before = reg.latest.version

    # Bad axis.
    with pytest.raises(APIError) as ei:
        reg.register({"frame_id": f.frame_id, "scans": [
            {"view_id": r.view_id, "axis": 7, "start": 0},
        ]})
    assert ei.value.code == "INVALID_AXIS"
    assert reg.registration_response(f.frame_id)["scan_count"] == 1
    assert reg.latest.version == version_before

    # Unknown view.
    with pytest.raises(APIError):
        reg.register({"frame_id": f.frame_id, "scans": [
            {"view_id": 987654321, "axis": 0, "start": 0},
        ]})
    assert reg.registration_response(f.frame_id)["scan_count"] == 1
    assert reg.latest.version == version_before

    # Unknown frame.
    with pytest.raises(APIError) as ei2:
        reg.register({"frame_id": "f-does-not-exist", "scans": []})
    assert ei2.value.status_code == 404


def test_snapshot_pin_and_batch_version_stamp(isolated):
    st, reg = isolated
    fa, ra = make_frame(st, [(2, 0, 0)])
    reg.register({"frame_id": fa.frame_id, "scans": [
        {"view_id": ra.view_id, "axis": 0, "start": 0},
    ]})
    v1 = reg.latest.version
    labels_v1 = reg.query({"voxel_coords": [[2, 0, 0]]})["labels"]
    assert labels_v1 == [LABEL_OCCUPIED]

    masked = st.apply_edit(ra, mask_raw=[1])
    reg.register({"frame_id": fa.frame_id, "scans": [
        {"view_id": masked.view_id, "axis": 0, "start": 0},
    ]})
    # Latest changed...
    assert reg.query({"voxel_coords": [[2, 0, 0]]})["labels"] == [LABEL_UNKNOWN]
    # ...but the pinned snapshot is immutable.
    pinned = reg.query({"voxel_coords": [[2, 0, 0]], "evidence_version": v1})
    assert pinned["labels"] == [LABEL_OCCUPIED]
    assert pinned["evidence_version"] == v1
    batch = reg.query({"voxel_coords": [[2, 0, 0], [0, 0, 0]]})
    assert len({it["evidence_version"] for it in batch["results"]}) == 1


def test_unknown_pinned_version_conflict(isolated):
    _, reg = isolated
    with pytest.raises(APIError) as ei:
        reg.query({"voxel_coords": [[0, 0, 0]], "evidence_version": 999})
    assert ei.value.status_code == 409


# --------------------------------------------------------------------------- #
# No per-cell expansion
# --------------------------------------------------------------------------- #
def test_huge_empty_segment_is_interval_only_and_fast(isolated):
    import time

    st, reg = isolated
    f, r = make_frame(st, [(10**15, 0, 0)])
    t0 = time.perf_counter()
    reg.register({"frame_id": f.frame_id, "scans": [
        {"view_id": r.view_id, "axis": 0, "direction": 1, "start": -(10**15)},
    ]})
    out = reg.registration_response(f.frame_id)
    ray = out["scans"][0]["rays"][0]
    assert ray["empty_range"] == [-(10**15), 10**15 - 1]
    res = reg.query({"voxel_coords": [
        [0, 0, 0], [10**14, 0, 0], [10**15 - 1, 0, 0], [10**15, 0, 0],
    ]})
    elapsed = time.perf_counter() - t0
    assert res["labels"] == [LABEL_UNKNOWN] * 3 + [LABEL_OCCUPIED]
    assert elapsed < 2.0
    # The stored ray structure has exactly one interval endpoint pair, not a
    # materialized collection of 2e15 cells.
    from app.background import RayEvidence

    scan0 = reg.latest.frames[f.frame_id].scans[0]
    ray_ev = next(iter(scan0.rays.values()))
    assert isinstance(ray_ev, RayEvidence)
    assert isinstance(ray_ev.lo, int) and isinstance(ray_ev.hi, int)


# --------------------------------------------------------------------------- #
# Concurrency: queries stay consistent while registrations rebuild
# --------------------------------------------------------------------------- #
def test_concurrent_register_and_query(isolated):
    st, reg = isolated
    f, r = make_frame(st, [(2, i, 0) for i in range(20)])

    stop = threading.Event()
    errors: list[Exception] = []

    def query_loop():
        try:
            while not stop.is_set():
                out = reg.query({"voxel_coords": [[1, i, 0] for i in range(20)]})
                assert len(out["labels"]) == 20
                versions = {it["evidence_version"] for it in out["results"]}
                assert len(versions) == 1
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def register_loop():
        try:
            alt = st.apply_edit(r, mask_raw=[1])
            k = 0
            while not stop.is_set():
                view = r.view_id if k % 2 == 0 else alt.view_id
                reg.register({"frame_id": f.frame_id, "scans": [
                    {"view_id": view, "axis": 0, "start": 0},
                ]})
                k += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    qt = threading.Thread(target=query_loop)
    rt = threading.Thread(target=register_loop)
    qt.start(); rt.start()
    threading.Event().wait(0.5)
    stop.set()
    qt.join(2); rt.join(2)
    assert errors == []


# --------------------------------------------------------------------------- #
# Randomized differential test vs a brute-force oracle
# --------------------------------------------------------------------------- #
def test_randomized_matches_bruteforce(isolated):
    st, reg = isolated
    rng = random.Random(20261126)

    # Two frames, random sparse occupied sets in a small cube.
    frame_data = []
    for fid_i in range(2):
        occ = set()
        for _ in range(18):
            occ.add((rng.randint(-3, 6), rng.randint(-3, 6), 0))
        coords = sorted(occ)
        f, root = make_frame(st, coords)
        reg.register({"frame_id": f.frame_id, "scans": [
            {"view_id": root.view_id, "axis": 0, "direction": 1,
             "start": rng.randint(-4, 2)},
            {"view_id": root.view_id, "axis": 1, "direction": -1,
             "start": rng.randint(3, 7)},
        ]})
        frame_data.append((f.frame_id, occ))

    queries = [(x, y, 0) for x in range(-4, 7) for y in range(-4, 7)]
    got = reg.query({"voxel_coords": [list(q) for q in queries]})["labels"]

    def oracle(q):
        empty_frames = 0
        hit = False
        for fid, occ in frame_data:
            e = h = False
            # axis 0 + direction + start unknown here; instead derive from
            # registered snapshot structures directly via interval semantics
            # brute force over every scan of the frame.
            fe = reg.latest.frames[fid]
            for se in fe.scans:
                ax = se.spec.axis
                d = se.spec.direction
                s0 = se.spec.start
                t_axes = se.transverse_axes
                tkey = tuple(q[a] for a in t_axes)
                # Brute force: walk up to bounded distance 40 and locate echo.
                echo = None
                for step in range(0, 40):
                    c = list(q)
                    # Walk only varies axis while transverse fixed to q, which
                    # is exactly the ray through q.
                    c[ax] = s0 + d * step
                    if tuple(c) in occ:
                        echo = c[ax]
                        break
                if echo is None:
                    continue
                val = q[ax]
                if d == 1 and s0 <= val < echo:
                    e = True
                if d == -1 and echo < val <= s0:
                    e = True
                if val == echo:
                    # Root view: every occupied voxel is a visible hit.
                    h = True
            if e:
                empty_frames += 1
            if h:
                hit = True
        if empty_frames and hit:
            return LABEL_CONFLICT
        if hit:
            return LABEL_OCCUPIED
        if empty_frames >= 2:
            return LABEL_BACKGROUND
        return LABEL_UNKNOWN

    expected = [oracle(q) for q in queries]
    mismatches = [(q, g, e) for q, g, e in zip(queries, got, expected) if g != e]
    assert mismatches == []


def test_large_batch_is_fast_and_compact(isolated):
    import time

    st, reg = isolated
    # Two frames, each one long +x empty corridor on ray (y=0,z=0).
    for echo in (100_000, 200_000):
        f, r = make_frame(st, [(echo, 0, 0)])
        reg.register({"frame_id": f.frame_id, "scans": [
            {"view_id": r.view_id, "axis": 0, "start": 0},
        ]})

    q = 5000
    coords = [[i, 0, 0] for i in range(q)]  # all < both echoes
    t0 = time.perf_counter()
    out = reg.query({"voxel_coords": coords})
    elapsed = time.perf_counter() - t0
    assert out["labels"] == [LABEL_BACKGROUND] * q
    assert elapsed < 3.0
    # Above the auto detail limit: per-item trails omitted but counts kept.
    assert out["evidence_details_included"] is False
    assert out["results"][0]["empty_frame_count"] == 2
    assert out["results"][0]["empty_evidence"] == []

    forced = reg.query({"voxel_coords": coords[:3], "include_evidence": True})
    assert forced["evidence_details_included"] is True
    assert len(forced["results"][0]["empty_evidence"]) == 2


# --------------------------------------------------------------------------- #
# HTTP layer
# --------------------------------------------------------------------------- #
from app.main import app  # noqa: E402
import app.background as bg_mod  # noqa: E402


@pytest.fixture()
def client():
    # Clean global evidence state for this module's HTTP tests.
    bg_mod.registry.reset()
    with TestClient(app) as c:
        yield c
    bg_mod.registry.reset()


def upload(client, coords):
    n = len(coords)
    body = {
        "point_ids": list(range(1, n + 1)),
        "voxel_coords": [list(c) for c in coords],
        "features": [[1.0] for _ in coords],
    }
    r = client.post("/pointclouds", json=body)
    assert r.status_code == 200, r.text
    j = r.json()
    return j["frame_id"], j["view_id"]


def http_story(client):
    fa, va = upload(client, [(3, 3, 0), (5, 1, 1)])
    fb, vb = upload(client, [(3, 5, 0), (4, 3, 0)])
    fc, vc = upload(client, [(3, 6, 0), (5, 3, 0)])
    for fid, vid in ((fa, va), (fb, vb), (fc, vc)):
        r = client.post("/background/registrations", json={
            "frame_id": fid,
            "scans": [{"view_id": vid, "axis": 0, "direction": 1, "start": 0}],
        })
        assert r.status_code == 200, r.text
    return fa, va, fb, vb, fc, vc


def test_http_demo_endpoint(client):
    r = client.post("/demo/background")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["all_checks_passed"] is True, [
        c for c in j["checks"] if not c["passed"]
    ]
    assert j["passed_count"] == j["check_count"]
    assert len(j["label_changes_after_masking_first_echo"]) == 2
    # GET variant too.
    assert client.get("/demo/background").status_code == 200


def test_http_register_query_and_aliases(client):
    fa, va, fb, vb, fc, vc = http_story(client)
    # All three axis-x scans share the (y=3,z=0) ray with echoes at x=3/4/5,
    # so [0,3,0] is reported empty by exactly three frames -> background.
    body = {"voxel_coords": [[0, 3, 0]]}
    for path in (
        "/background/query",
        "/background/labels",
        "/background/classify",
        "/evidence/query",
        "/labels",
        "/voxels/labels",
        "/api/background/query",
        "/api/v1/background/query",
    ):
        r = client.post(path, json=body)
        assert r.status_code == 200, (path, r.text)
        assert r.json()["labels"] == [LABEL_BACKGROUND], path


def test_http_frame_scoped_and_put_aliases(client):
    fid, vid = upload(client, [(4, 0, 0)])
    for method, path in (
        ("post", f"/pointclouds/{fid}/scans"),
        ("put", f"/background/registrations/{fid}"),
        ("post", f"/frames/{fid}/background"),
    ):
        # Reset between alias checks so each one really performs the register.
        bg_mod.registry.reset()
        r = getattr(client, method)(path, json={
            "view_id": vid, "axis": "x", "direction": "+", "start": 0,
        })
        assert r.status_code == 200, (path, r.text)
        q = client.post("/background/query", json={"voxel_coords": [[4, 0, 0]]})
        assert q.json()["labels"] == [LABEL_OCCUPIED], path


def test_http_failed_reregister_keeps_old(client):
    fid, vid = upload(client, [(2, 0, 0)])
    ok = client.post("/background/registrations", json={
        "frame_id": fid,
        "scans": [{"view_id": vid, "axis": 0, "start": 0}],
    })
    assert ok.status_code == 200
    r = client.post("/background/registrations", json={
        "frame_id": fid,
        "scans": [{"view_id": vid, "axis": "bogus", "start": 0}],
    })
    assert r.status_code == 422
    got = client.get(f"/background/registrations/{fid}")
    assert got.status_code == 200
    assert got.json()["scan_count"] == 1
    q = client.post("/background/query", json={"voxel_coords": [[2, 0, 0]]})
    assert q.json()["labels"] == [LABEL_OCCUPIED]


def test_http_query_payload_shapes(client):
    http_story(client)
    # Bare coordinate list.
    r = client.post("/background/query", json=[[0, 3, 0]])
    assert r.status_code == 200 and r.json()["labels"] == [LABEL_BACKGROUND]
    # x/y/z objects.
    r = client.post("/background/query", json={
        "queries": [{"x": 0, "y": 3, "z": 0}],
    })
    assert r.status_code == 200 and r.json()["labels"] == [LABEL_BACKGROUND]
    # String coords.
    r = client.post("/background/query", json={"coords": ["0,3,0"]})
    assert r.status_code == 200 and r.json()["labels"] == [LABEL_BACKGROUND]
    # Missing coords -> 422.
    assert client.post("/background/query", json={}).status_code == 422


def test_http_openapi_includes_background(client):
    spec = client.get("/openapi.json").json()
    assert "/background/query" in spec["paths"]
    assert "/background/registrations" in spec["paths"]
    assert "/demo/background" in spec["paths"]
    assert client.get("/docs").status_code == 200


def test_http_flat_coordinate_shapes_and_lenient_frame_id(client):
    fid, vid = upload(client, [(2, 0, 0)])
    numeric_id = fid.lstrip("f")
    # Register via numeric frame id in the body ('1' style alias).
    r = client.post("/background/registrations", json={
        "frame_id": int(numeric_id),
        "scans": [{"view_id": vid, "axis": 0, "start": 0}],
    })
    assert r.status_code == 200, r.text
    # GET registration via numeric path id resolves to fN.
    g = client.get(f"/background/registrations/{numeric_id}")
    assert g.status_code == 200 and g.json()["scan_count"] == 1
    # Single flat coordinate.
    r = client.post("/background/query", json={"voxel_coords": [2, 0, 0]})
    assert r.status_code == 200 and r.json()["labels"] == [LABEL_OCCUPIED]
    # Flattened batch of two 3D coords.
    r = client.post("/background/query",
                    json={"voxel_coords": [2, 0, 0, 0, 0, 0]})
    assert r.status_code == 200 and len(r.json()["labels"]) == 2


def test_http_mask_first_echo_flow(client):
    fid, vid = upload(client, [(2, 0, 0)])
    client.post("/background/registrations", json={
        "frame_id": fid,
        "scans": [{"view_id": vid, "axis": 0, "start": 0}],
    })
    assert client.post("/background/query",
                       json={"voxel_coords": [[2, 0, 0]]}).json()["labels"] == [
        LABEL_OCCUPIED
    ]
    masked = client.post(f"/views/{vid}/mask", json={"point_ids": [1]}).json()
    client.post("/background/registrations", json={
        "frame_id": fid,
        "scans": [{"view_id": masked["view_id"], "axis": 0, "start": 0}],
    })
    assert client.post("/background/query",
                       json={"voxel_coords": [[2, 0, 0]]}).json()["labels"] == [
        LABEL_UNKNOWN
    ]
