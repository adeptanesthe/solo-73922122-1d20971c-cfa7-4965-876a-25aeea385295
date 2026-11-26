"""Deterministic background-evidence demonstration.

One call builds three aligned frames, registers scan evidence for them,
classifies a fixed query batch, then masks the first-echo points of frame A,
resubmits that frame's whole registration against the masked view, and reports
exactly which labels changed.

The scene uses a dedicated, far-from-origin coordinate block so running the
demo can never add evidence on the common ``[0,0,0]``..``[9,9,9]`` cells a
test suite typically probes::

    E = (1003,2003,7)  A x-scan first echo (hit); B and C see past it
    H = (1005,2001,8)  A x-scan echo exactly on its start plane
    G = (1001,2003,7)  empty segment of A, B and C -> background
    U = (1009,2009,7)  no evidence anywhere -> unknown

After masking every first-echo point of A and resubmitting A's whole
registration against the masked view:

    E: conflict   -> background   (B and C still report empty, no hit now)
    H: occupied   -> unknown      (zero-length empty segment, hit removed)
    G: background -> background   (empty intervals do not depend on the view)
    U: unknown    -> unknown
"""

from __future__ import annotations

from typing import Any

from .background import (
    LABEL_BACKGROUND,
    LABEL_CONFLICT,
    LABEL_OCCUPIED,
    LABEL_UNKNOWN,
    BackgroundRegistry,
)
from .core import APIError, Store


# Dedicated translation block (see module docstring).
OX, OY, OZ = 1000, 2000, 7


def _p(x: int, y: int, z: int = 0) -> list[int]:
    return [x + OX, y + OY, z + OZ]


QUERY_COORDS = [
    _p(3, 3, 0),   # E_conflict_echo
    _p(5, 1, 1),   # H_start_plane_echo (z+1 -> isolated plane)
    _p(1, 3, 0),   # G_free_corridor
    _p(9, 9, 0),   # U_unobserved
]
QUERY_NAMES = ["E_conflict_echo", "H_start_plane_echo", "G_free_corridor", "U_unobserved"]

EXPECTED_BEFORE = [LABEL_CONFLICT, LABEL_OCCUPIED, LABEL_BACKGROUND, LABEL_UNKNOWN]
EXPECTED_AFTER = [LABEL_BACKGROUND, LABEL_UNKNOWN, LABEL_BACKGROUND, LABEL_UNKNOWN]


def _scene(store: Store):
    frame_a, root_a = store.create_frame(
        [101, 102],
        [_p(3, 3, 0), _p(5, 1, 1)],
        [[1.0], [1.0]],
    )
    frame_b, root_b = store.create_frame(
        [201, 202],
        [_p(3, 5, 0), _p(4, 3, 0)],
        [[1.0], [1.0]],
    )
    frame_c, root_c = store.create_frame(
        [301, 302],
        [_p(3, 6, 0), _p(5, 3, 0)],
        [[1.0], [1.0]],
    )
    return (frame_a, root_a), (frame_b, root_b), (frame_c, root_c)


def run_background_demo(
    store: Store | None = None,
    registry: BackgroundRegistry | None = None,
) -> dict[str, Any]:
    from .background import registry as default_registry
    from .core import store as default_store

    st = store or default_store
    reg = registry or default_registry
    if registry is None and store is not None:
        # Caller supplied an isolated store but default registry points at the
        # global one; build a private registry for the self-contained run.
        reg = BackgroundRegistry(st)

    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, expected: Any, actual: Any) -> bool:
        checks.append(
            {
                "name": name,
                "passed": bool(condition),
                "expected": expected,
                "actual": actual,
            }
        )
        return bool(condition)

    (fa, ra), (fb, rb), (fc, rc) = _scene(st)

    body_a = {
        "frame_id": fa.frame_id,
        "scans": [
            {"scan_id": "A-x-corridor", "view_id": ra.view_id,
             "axis": "x", "direction": "+", "start": 0},
            {"scan_id": "A-x-start-on-echo", "view_id": ra.view_id,
             "axis": 0, "direction": 1, "start": 5},
        ],
    }
    body_b = {
        "frame_id": fb.frame_id,
        "scans": [
            {"scan_id": "B-y-sees-past-E", "view_id": rb.view_id,
             "axis": "y", "direction": "positive", "start": 0},
            {"scan_id": "B-x-corridor", "view_id": rb.view_id,
             "axis": 0, "sign": "+", "start_coord": 0},
        ],
    }
    body_c = {
        "frame_id": fc.frame_id,
        "scans": [
            {"scan_id": "C-y-sees-past-E", "view_id": rc.view_id,
             "axis": 1, "direction": 1, "start": 0},
            {"scan_id": "C-x-corridor", "view_id": rc.view_id,
             "axis": "x", "direction": "+", "start": 0},
        ],
    }

    reg_a = reg.register(body_a)
    reg_b = reg.register(body_b)
    reg_c = reg.register(body_c)
    before_version = reg.latest.version

    before = reg.query({"voxel_coords": QUERY_COORDS})
    labels_before = before["labels"]
    check("labels before masking first echoes",
          labels_before == EXPECTED_BEFORE, EXPECTED_BEFORE, labels_before)
    check("E is conflict (A hit + B/C empty)",
          labels_before[0] == LABEL_CONFLICT, LABEL_CONFLICT, labels_before[0])
    check("H is occupied (single hit, no empty segment)",
          labels_before[1] == LABEL_OCCUPIED, LABEL_OCCUPIED, labels_before[1])
    check("G is background (three frames empty)",
          labels_before[2] == LABEL_BACKGROUND, LABEL_BACKGROUND, labels_before[2])

    # ---- Mask the first-echo points of frame A ---------------------------- #
    # Point 101 lives at E=(3,3,0), point 102 at H=(5,1,1): both are first
    # echoes of A's two scans.
    masked_view = st.apply_edit(ra, mask_raw=[101, 102],
                                note="demo: mask both first-echo points")

    masked_body_a = {
        "frame_id": fa.frame_id,
        "note": "whole replacement referencing the masked view",
        "scans": [
            {"scan_id": "A-x-corridor", "view_id": masked_view.view_id,
             "axis": "x", "direction": "+", "start": 0},
            {"scan_id": "A-x-start-on-echo", "view_id": masked_view.view_id,
             "axis": 0, "direction": 1, "start": 5},
        ],
    }
    reg_a2 = reg.register(masked_body_a)
    after_version = reg.latest.version

    after = reg.query({"voxel_coords": QUERY_COORDS})
    labels_after = after["labels"]
    check("labels after masking first echoes",
          labels_after == EXPECTED_AFTER, EXPECTED_AFTER, labels_after)
    check("E changes conflict -> background",
          labels_before[0] == LABEL_CONFLICT and labels_after[0] == LABEL_BACKGROUND,
          [LABEL_CONFLICT, LABEL_BACKGROUND],
          [labels_before[0], labels_after[0]])
    check("H changes occupied -> unknown",
          labels_before[1] == LABEL_OCCUPIED and labels_after[1] == LABEL_UNKNOWN,
          [LABEL_OCCUPIED, LABEL_UNKNOWN],
          [labels_before[1], labels_after[1]])
    check("G stays background (empty interval survives masking)",
          labels_after[2] == LABEL_BACKGROUND, LABEL_BACKGROUND, labels_after[2])

    # ---- Snapshot pin: the pre-mask bundle still classifies the old way --- #
    pinned = reg.query({"voxel_coords": QUERY_COORDS}, version=before_version)
    check("pinned pre-mask evidence snapshot is unchanged",
          pinned["labels"] == EXPECTED_BEFORE, EXPECTED_BEFORE, pinned["labels"])
    check("whole-batch response stamps one evidence version",
          len({item["evidence_version"] for item in after["results"]}) == 1,
          after_version,
          sorted({item["evidence_version"] for item in after["results"]}))

    # ---- Failed resubmission preserves the current registration ----------- #
    scan_count_before_fail = reg.registration_response(fa.frame_id)["scan_count"]
    failure_body = {
        "frame_id": fa.frame_id,
        "scans": [{"view_id": masked_view.view_id, "axis": 9, "start": 0}],
    }
    failure_info: dict[str, Any] = {}
    try:
        reg.register(failure_body)
        failed = False
    except APIError as exc:
        failed = True
        failure_info = {"status_code": exc.status_code, "code": exc.code,
                        "message": exc.message}
    check("invalid resubmission is rejected", failed, True, failure_info or "no error")
    preserved = reg.registration_response(fa.frame_id)
    check("failed resubmission keeps the old registration",
          preserved["scan_count"] == scan_count_before_fail == 2,
          2, preserved["scan_count"])
    preserved_query = reg.query({"voxel_coords": QUERY_COORDS})
    check("evidence still served from preserved registration",
          preserved_query["labels"] == EXPECTED_AFTER,
          EXPECTED_AFTER, preserved_query["labels"])

    # ---- Empty segments stay intervals (no per-cell expansion) ------------ #
    # Exotic transverse coords keep this astronomically wide interval away
    # from any ordinary probe ray.
    gy, gz = 94117, 94118
    huge_frame, huge_root = st.create_frame(
        [9001], [[10**15, gy, gz]], [[1.0]]
    )
    t0 = __import__("time").perf_counter()
    reg.register({
        "frame_id": huge_frame.frame_id,
        "scans": [{"view_id": huge_root.view_id, "axis": "x",
                   "direction": "+", "start": -(10**15)}],
    })
    huge = reg.query({"voxel_coords": [[0, gy, gz], [10**15, gy, gz]]})
    elapsed = __import__("time").perf_counter() - t0
    check("2e15-wide empty segment handled without expansion",
          huge["labels"] == [LABEL_UNKNOWN, LABEL_OCCUPIED],
          [LABEL_UNKNOWN, LABEL_OCCUPIED], huge["labels"])
    check("giant interval registration+query under 1 second",
          elapsed < 1.0, "<1.0s", round(elapsed, 4))

    changes = []
    for i, coord in enumerate(QUERY_COORDS):
        if labels_before[i] != labels_after[i]:
            changes.append({
                "voxel_coord": coord,
                "named": QUERY_NAMES[i],
                "before": labels_before[i],
                "after": labels_after[i],
            })

    all_passed = all(c["passed"] for c in checks)
    return {
        "feature": "background-negative-evidence",
        "all_checks_passed": all_passed,
        "check_count": len(checks),
        "passed_count": sum(c["passed"] for c in checks),
        "checks": checks,
        "query_coords": QUERY_COORDS,
        "query_names": QUERY_NAMES,
        "labels_before_mask": labels_before,
        "labels_after_mask": labels_after,
        "label_changes_after_masking_first_echo": changes,
        "before": before,
        "after": after,
        "frame_ids": {
            "A": fa.frame_id, "B": fb.frame_id, "C": fc.frame_id,
            "giant": huge_frame.frame_id,
        },
        "view_ids": {
            "A_initial": ra.view_id,
            "A_masked_first_echoes": masked_view.view_id,
            "B_initial": rb.view_id,
            "C_initial": rc.view_id,
        },
        "versions": {
            "before_mask": before_version,
            "after_mask": after_version,
        },
        "ready_to_try_in_docs": {
            "step_1_register_A": {
                "method": "POST", "path": "/background/registrations", "body": body_a,
            },
            "step_2_query": {
                "method": "POST", "path": "/background/query",
                "body": {"voxel_coords": QUERY_COORDS},
            },
            "step_3_mask_first_echo_points": {
                "method": "POST",
                "path": f"/views/{ra.view_id}/mask",
                "body": {"point_ids": [101, 102]},
                "note": "returns a NEW view id; substitute it into step 4",
            },
            "step_4_reregister_A_with_new_view": {
                "method": "POST", "path": "/background/registrations",
                "body": masked_body_a,
            },
            "step_5_query_again": {
                "method": "POST", "path": "/background/query",
                "body": {"voxel_coords": QUERY_COORDS},
            },
        },
        "hint": (
            "Open /docs -> POST /demo/background -> Execute for the whole "
            "story; then run the ready_to_try_in_docs requests one by one."
        ),
    }
