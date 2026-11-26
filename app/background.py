"""Background-negative evidence engine (scan / first-echo ray model).

This module implements the second half of the training-data workflow: deciding
which aligned-grid voxels were **really seen as empty free space** versus
producing an obstacle return.

Model
-----
For every *frame* the caller registers a whole set of scan descriptors.  One
descriptor says:

* which occlusion :class:`~app.core.View` is intersected at the echo
  (``view_id``),
* which grid axis the ray runs along (``axis``),
* the signed direction (``direction`` = ``+1`` / ``-1``),
* the integer coordinate of the start plane on that axis (``start``).

Rays are partitioned by the coordinates on the other two axes.  For every ray
the engine finds, in the **original immutable frame** (all uploaded points),
the first non-empty voxel walking from ``start`` in ``direction``: the
*first echo*.

* The half-open directed segment ``[start, first_echo)`` is **empty
  evidence**, stored strictly as an integer interval ``(lo, hi)`` -- it is
  never expanded cell by cell.
* The echo voxel is **hit evidence** only when the registered view still has
  at least one visible point in that voxel; otherwise the echo contributes
  nothing.
* Cells before the start plane, past the first echo, and rays without an echo
  contribute no evidence at all.

Registrations are replaced **wholesale** per frame.  Parsing, resolution and
evidence construction all happen before any shared state is touched, so a
failed resubmission leaves the previous registration live.  Every successful
registration publishes a fresh immutable :class:`EvidenceSnapshot`; query
batches pin one snapshot for their whole duration, while a rebuild can proceed
concurrently and never mutates the snapshot queries are using.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .core import APIError, Frame, View, store as default_store


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
LABEL_CONFLICT = "conflict"
LABEL_OCCUPIED = "occupied"
LABEL_BACKGROUND = "background"
LABEL_UNKNOWN = "unknown"

LABELS = (LABEL_BACKGROUND, LABEL_OCCUPIED, LABEL_CONFLICT, LABEL_UNKNOWN)

LABEL_ZH = {
    LABEL_BACKGROUND: "背景",
    LABEL_OCCUPIED: "占用",
    LABEL_CONFLICT: "冲突",
    LABEL_UNKNOWN: "未知",
}

# Stable numeric ids offered as an extra convenience; the string labels are
# canonical.  Order deliberately puts the safe training target first.
LABEL_CODE = {
    LABEL_BACKGROUND: 0,
    LABEL_OCCUPIED: 1,
    LABEL_CONFLICT: 2,
    LABEL_UNKNOWN: -1,
}

BACKGROUND_FRAME_THRESHOLD = 2

# Batches up to this many coords include verbose per-evidence trails by
# default; larger batches stay compact unless the caller opts in.
DETAIL_AUTO_LIMIT = 500


# --------------------------------------------------------------------------- #
# Payload parsing helpers
# --------------------------------------------------------------------------- #
_AXIS_WORDS = {"x": 0, "y": 1, "z": 2}
_DIR_WORDS = {
    "+": 1,
    "1": 1,
    "pos": 1,
    "positive": 1,
    "plus": 1,
    "forward": 1,
    "forwards": 1,
    "asc": 1,
    "ascending": 1,
    "increasing": 1,
    "right": 1,
    "downstream": 1,
    "-": -1,
    "-1": -1,
    "neg": -1,
    "negative": -1,
    "minus": -1,
    "backward": -1,
    "backwards": -1,
    "desc": -1,
    "descending": -1,
    "decreasing": -1,
    "left": -1,
    "upstream": -1,
}

_ENTRY_LIST_KEYS = (
    "scans",
    "scan_views",
    "occlusion_views",
    "occlusionviews",
    "views",
    "registrations",
    "entries",
    "items",
    "rays",
    "scan_registrations",
    "occlusions",
    "descriptors",
)
_VIEW_ID_KEYS = (
    "view_id",
    "occlusion_view_id",
    "viewId",
    "occlusionViewId",
    "view_no",
    "view_number",
    "view",
    "vid",
)
_AXIS_KEYS = ("axis", "scan_axis", "axis_index", "axis_idx", "scanAxis", "a")
_DIR_KEYS = (
    "direction",
    "sign",
    "dir",
    "orientation",
    "scan_direction",
    "scanDirection",
    "sense",
    "side",
)
_START_KEYS = (
    "start",
    "start_coord",
    "start_coordinate",
    "start_axis_coord",
    "start_voxel",
    "start_index",
    "start_pos",
    "start_position",
    "start_plane",
    "plane",
    "scan_start",
    "scan_start_coord",
    "axis_start",
    "start_voxel_coord",
    "origin",
    "begin",
    "from_coord",
    "start_value",
)
_FRAME_KEYS = ("frame_id", "frameId", "frame", "id", "frame_uuid")
_COORD_LIST_KEYS = (
    "voxel_coords",
    "coords",
    "coordinates",
    "queries",
    "voxels",
    "query_coords",
    "positions",
    "points",
    "targets",
    "voxelCoordinates",
)


def _first(d: Any, keys: tuple[str, ...]) -> tuple[bool, Any]:
    if not isinstance(d, dict):
        return False, None
    for k in keys:
        if k in d and d[k] is not None:
            return True, d[k]
    return False, None


def parse_integer_scalar(raw: Any, what: str) -> int:
    if isinstance(raw, bool):
        raise APIError(422, "INVALID_INTEGER", f"{what} must be an integer, got boolean")
    if isinstance(raw, int):
        return int(raw)
    if isinstance(raw, float):
        if not np.isfinite(raw) or not float(raw).is_integer():
            raise APIError(422, "INVALID_INTEGER", f"{what} must be an integer, got {raw!r}")
        return int(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if re.match(r"^[+-]?\d+$", s):
            return int(s)
    raise APIError(422, "INVALID_INTEGER", f"{what} must be an integer, got {raw!r}")


def parse_axis(raw_axis: Any, dim: int) -> tuple[int, Optional[int]]:
    """Return ``(axis, embedded_sign_or_None)``."""
    if isinstance(raw_axis, bool):
        raise APIError(422, "INVALID_AXIS", "axis must be an axis index or x/y/z")
    # Direction vector form: [1, 0, 0] / (0,-1,0).
    if isinstance(raw_axis, (list, tuple)):
        if len(raw_axis) < 1 or len(raw_axis) > dim:
            raise APIError(
                422,
                "INVALID_AXIS",
                f"axis vector {raw_axis!r} has unsupported length (grid dim={dim})",
            )
        vals = [parse_integer_scalar(x, "axis component") for x in raw_axis]
        nonzero = [(i, v) for i, v in enumerate(vals) if v != 0]
        if len(nonzero) != 1:
            raise APIError(
                422,
                "INVALID_AXIS",
                f"axis vector {raw_axis!r} must have exactly one nonzero component",
            )
        ax, val = nonzero[0]
        if ax >= dim:
            raise APIError(422, "INVALID_AXIS", f"axis {ax} out of range for dim {dim}")
        if val not in (1, -1):
            raise APIError(422, "INVALID_AXIS", f"axis vector component must be +/-1, got {val}")
        return ax, int(val)

    if isinstance(raw_axis, int):
        ax = int(raw_axis)
        if not 0 <= ax < dim:
            raise APIError(422, "INVALID_AXIS", f"axis {ax} out of range 0..{dim - 1}")
        return ax, None

    if isinstance(raw_axis, str):
        text = raw_axis.strip().lower()
        if not text:
            raise APIError(422, "INVALID_AXIS", "axis must not be empty")
        sign: Optional[int] = None
        if text[0] in "+-":
            sign = 1 if text[0] == "+" else -1
            text = text[1:]
        m = re.match(r"^(?:axis[_\s-]?)?([xyz]|\d+)$", text)
        if not m:
            raise APIError(422, "INVALID_AXIS", f"unsupported axis {raw_axis!r}")
        token = m.group(1)
        ax = _AXIS_WORDS[token] if token in _AXIS_WORDS else int(token)
        if not 0 <= ax < dim:
            raise APIError(422, "INVALID_AXIS", f"axis {ax} out of range 0..{dim - 1}")
        return ax, sign

    raise APIError(422, "INVALID_AXIS", f"axis must be an int or 'x'/'y'/'z', got {type(raw_axis).__name__}")


def parse_direction(raw_dir: Any) -> int:
    if isinstance(raw_dir, bool):
        raise APIError(422, "INVALID_DIRECTION", "direction must be +/-1, not boolean")
    if isinstance(raw_dir, (int, float)) and not isinstance(raw_dir, bool):
        val = int(raw_dir)
        if float(raw_dir) != val or val not in (1, -1):
            raise APIError(422, "INVALID_DIRECTION", "direction must be +1 or -1")
        return val
    if isinstance(raw_dir, str):
        d = _DIR_WORDS.get(raw_dir.strip().lower())
        if d is not None:
            return d
    raise APIError(
        422,
        "INVALID_DIRECTION",
        f"direction {raw_dir!r} is not one of +1/-1/+/-/positive/negative",
    )


def _entry_direction(entry: dict[str, Any], embedded_sign: Optional[int]) -> int:
    has_dir, raw_dir = _first(entry, _DIR_KEYS)
    # Convenience booleans: {"positive": false}, {"forward": true}, ...
    for bool_key in (
        "positive",
        "positive_direction",
        "forward",
        "ascending",
        "increasing",
        "negative",
        "backward",
    ):
        if not has_dir and isinstance(entry.get(bool_key), bool):
            val = entry[bool_key]
            if bool_key in ("negative", "backward"):
                return -1 if val else 1
            return 1 if val else -1
    if has_dir:
        d = parse_direction(raw_dir)
        if embedded_sign is not None and embedded_sign != d:
            raise APIError(
                422,
                "DIRECTION_CONFLICT",
                f"signed axis implies {embedded_sign:+d} but direction gives {d:+d}",
            )
        return d
    if embedded_sign is not None:
        return embedded_sign
    # Default scan direction is positive (start plane, walk upwards).
    return 1


def _entry_start(entry: dict[str, Any], axis: int, dim: int) -> int:
    has_start, raw_start = _first(entry, _START_KEYS)
    if not has_start:
        raise APIError(
            422,
            "START_COORD_REQUIRED",
            "each scan needs an integer 'start' coordinate on its axis",
        )
    if isinstance(raw_start, (list, tuple)):
        if len(raw_start) != dim:
            raise APIError(
                422,
                "INVALID_START",
                f"start coordinate vector has length {len(raw_start)}, expected {dim}",
            )
        return parse_integer_scalar(raw_start[axis], f"start[{axis}]")
    return parse_integer_scalar(raw_start, "start coordinate")


# --------------------------------------------------------------------------- #
# Immutable evidence data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ScanSpec:
    """One registered ray-scan descriptor."""

    view_ref: Any
    axis: int
    direction: int
    start: int
    label: Optional[str] = None
    scan_id: Optional[Any] = None
    # Resolved at build time:
    view_id: int = 0


@dataclass(frozen=True)
class RayEvidence:
    """A ray whose original frame contains at least one candidate echo.

    ``lo <= hi`` is the inclusive empty interval (start plane up to the voxel
    just before the first echo).  ``echo`` is the first-echo coordinate on the
    scan axis.  Empty intervals are stored only as endpoints -- never
    expanded.
    """

    lo: int
    hi: int
    echo: int
    echo_vidx: int

    @property
    def has_empty_segment(self) -> bool:
        return self.lo <= self.hi

    def contains(self, axis_coord: int) -> bool:
        return self.lo <= axis_coord <= self.hi


@dataclass
class ScanEvidence:
    spec: ScanSpec
    transverse_axes: tuple[int, ...]
    rays: dict[tuple[int, ...], RayEvidence]
    # Full echo coords that are hits in the registered view -> hit details.
    hits: dict[tuple[int, ...], dict[str, Any]]
    echo_count: int
    hit_count: int


@dataclass
class FrameEvidence:
    frame_id: str
    coord_dim: int
    scans: list[ScanEvidence]
    # coord -> list of hit details (one per scan that hits there)
    hit_coords: dict[tuple[int, ...], list[dict[str, Any]]]
    built_at: float = field(default_factory=time.time)


@dataclass
class EvidenceSnapshot:
    """Immutable bundle used by a whole query batch."""

    version: int
    frames: dict[str, FrameEvidence]
    created_at: float = field(default_factory=time.time)

    @property
    def evidence_id(self) -> str:
        return f"evidence-v{self.version}"


@dataclass
class Registration:
    frame_id: str
    revision: int
    spec_count: int
    snapshot_version: int
    specs: list[ScanSpec]
    created_at: float = field(default_factory=time.time)


# --------------------------------------------------------------------------- #
# Per-axis ray index over the ORIGINAL frame voxels
# --------------------------------------------------------------------------- #
def ray_index(
    frame: Frame,
    axis: int,
    cache: dict[tuple[int, int], dict[tuple[int, ...], np.ndarray]],
    lock: threading.Lock,
) -> dict[tuple[int, ...], np.ndarray]:
    """Map transverse coordinate -> sorted occupied coordinates on ``axis``.

    The cache is registry-instance scoped (keyed by ``id(frame)`` plus axis),
    so independent stores/registries can never collide even when their
    human-readable frame ids restart at ``f1``.
    """
    cache_key = (id(frame), axis)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    with lock:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        dim = frame.coord_dim
        other = tuple(a for a in range(dim) if a != axis)
        groups: dict[tuple[int, ...], list[int]] = {}
        keys = frame.voxel_keys
        for i in range(keys.shape[0]):
            row = keys[i]
            tkey = tuple(int(row[a]) for a in other)
            groups.setdefault(tkey, []).append(int(row[axis]))
        index = {k: np.asarray(sorted(vals), dtype=np.int64) for k, vals in groups.items()}
        cache[cache_key] = index
        return index


def find_first_echo(arr: np.ndarray, start: int, direction: int) -> Optional[int]:
    """Nearest occupied axis coordinate from ``start`` in ``direction``."""
    if direction == 1:
        i = int(np.searchsorted(arr, start, side="left"))
        if i < arr.shape[0]:
            return int(arr[i])
        return None
    i = int(np.searchsorted(arr, start, side="right")) - 1
    if i >= 0:
        return int(arr[i])
    return None


# --------------------------------------------------------------------------- #
# Building evidence
# --------------------------------------------------------------------------- #
def build_frame_evidence(
    frame: Frame,
    resolved: list[tuple[dict[str, Any], View]],
    ray_cache: dict[tuple[int, int], dict[tuple[int, ...], np.ndarray]],
    ray_cache_lock: threading.Lock,
) -> FrameEvidence:
    """Construct immutable-ish evidence for one frame.

    ``resolved`` is a list of ``(normalized_entry, view)`` where every view has
    already been verified to belong to ``frame``.  This function performs no
    mutation of shared registry state apart from populating the derived ray
    index cache.
    """
    dim = frame.coord_dim
    scans_ev: list[ScanEvidence] = []
    hit_coords: dict[tuple[int, ...], list[dict[str, Any]]] = {}

    for norm, view in resolved:
        axis: int = norm["axis"]
        direction: int = norm["direction"]
        start: int = norm["start"]
        transverse_axes = tuple(a for a in range(dim) if a != axis)
        index = ray_index(frame, axis, ray_cache, ray_cache_lock)

        rays: dict[tuple[int, ...], RayEvidence] = {}
        hits: dict[tuple[int, ...], dict[str, Any]] = {}

        for tkey, arr in index.items():
            echo = find_first_echo(arr, start, direction)
            if echo is None:
                # No return in scan direction -> the ray gives no evidence.
                continue

            coord_list = [0] * dim
            coord_list[axis] = echo
            for j, ax in enumerate(transverse_axes):
                coord_list[ax] = tkey[j]
            coord = tuple(coord_list)
            vidx = frame.coord_to_vidx[coord]

            if direction == 1:
                # Empty cells: start, start+1, ..., echo-1.
                lo, hi = start, echo - 1
            else:
                # Empty cells: echo+1, ..., start-1, start.
                lo, hi = echo + 1, start
            rays[tkey] = RayEvidence(lo=lo, hi=hi, echo=echo, echo_vidx=vidx)

            winners = view.get_voxel_state(vidx)[1]
            visible_pidx = [int(p) for p in winners if int(p) >= 0]
            if visible_pidx:
                winner_ids = [frame.point_ids[p] for p in dict.fromkeys(visible_pidx)]
                detail = {
                    "frame_id": frame.frame_id,
                    "view_id": view.view_id,
                    "axis": axis,
                    "direction": direction,
                    "start": start,
                    "first_echo_coord": list(coord),
                    "voxel_index": vidx,
                    "visible_point_count": len(frame.members(vidx)),
                    "winner_point_ids": winner_ids,
                    "scan_id": norm.get("scan_id"),
                }
                hits[coord] = detail
                hit_coords.setdefault(coord, []).append(detail)

        spec = ScanSpec(
            view_ref=norm.get("view_ref"),
            view_id=view.view_id,
            axis=axis,
            direction=direction,
            start=start,
            label=norm.get("label"),
            scan_id=norm.get("scan_id"),
        )
        scans_ev.append(
            ScanEvidence(
                spec=spec,
                transverse_axes=transverse_axes,
                rays=rays,
                hits=hits,
                echo_count=len(rays),
                hit_count=len(hits),
            )
        )

    return FrameEvidence(
        frame_id=frame.frame_id,
        coord_dim=dim,
        scans=scans_ev,
        hit_coords=hit_coords,
    )


# --------------------------------------------------------------------------- #
# Batch classification against one pinned snapshot
# --------------------------------------------------------------------------- #
def classify_coords(
    snapshot: EvidenceSnapshot,
    coords: list[tuple[int, ...]],
    frame_filter: Optional[set[str]] = None,
    include_details: bool = True,
) -> dict[str, Any]:
    """Classify every query coord against exactly ``snapshot``.

    ``frame_filter`` optionally restricts aggregation to a subset of frame ids
    that are part of the pinned snapshot.  ``include_details=False`` skips
    building verbose per-evidence dictionaries (large batches).
    """
    q = len(coords)
    # Per-query frame-id lists; each frame is appended at most once because
    # the per-frame empty flag gates the append.
    empty_frames: list[list[str]] = [[] for _ in range(q)]
    hit_frames: list[list[str]] = [[] for _ in range(q)]
    empty_details: Optional[list[list[dict[str, Any]]]] = (
        [[] for _ in range(q)] if include_details else None
    )
    hit_details: Optional[list[list[dict[str, Any]]]] = (
        [[] for _ in range(q)] if include_details else None
    )

    for fid, fe in snapshot.frames.items():
        if frame_filter is not None and fid not in frame_filter:
            continue
        # ---- empty evidence: interval stabbing per scan ------------------- #
        frame_empty = [False] * q
        for se in fe.scans:
            axis = se.spec.axis
            t_axes = se.transverse_axes
            for i, coord in enumerate(coords):
                if len(coord) != fe.coord_dim:
                    continue
                tkey = tuple(coord[a] for a in t_axes)
                ray = se.rays.get(tkey)
                if ray is None or not ray.has_empty_segment:
                    continue
                axis_value = coord[axis]
                if ray.contains(axis_value):
                    frame_empty[i] = True
                    if include_details and empty_details is not None:
                        empty_details[i].append(
                            {
                                "frame_id": fid,
                                "view_id": se.spec.view_id,
                                "axis": axis,
                                "direction": se.spec.direction,
                                "empty_range": [ray.lo, ray.hi],
                                "first_echo_coord": _echo_coord(
                                    coord, axis, t_axes, ray.echo
                                ),
                                "scan_id": se.spec.scan_id,
                            }
                        )
        for i in range(q):
            if frame_empty[i]:
                empty_frames[i].append(fid)

        # ---- hit evidence: exact echo coord lookup ------------------------ #
        for i, coord in enumerate(coords):
            if len(coord) != fe.coord_dim:
                continue
            hits = fe.hit_coords.get(coord)
            if hits:
                hit_frames[i].append(fid)
                if include_details and hit_details is not None:
                    hit_details[i].extend(hits)

    labels: list[str] = []
    items: list[dict[str, Any]] = []
    counts = {LABEL_BACKGROUND: 0, LABEL_OCCUPIED: 0, LABEL_CONFLICT: 0, LABEL_UNKNOWN: 0}
    buckets: dict[str, list[list[int]]] = {k: [] for k in counts}
    masks: dict[str, list[bool]] = {k: [] for k in counts}

    for i, coord in enumerate(coords):
        e_list = empty_frames[i]
        h_list = hit_frames[i]
        n_empty = len(e_list)
        n_hit = len(h_list)
        has_empty = n_empty > 0
        has_hit = n_hit > 0

        if has_empty and has_hit:
            label = LABEL_CONFLICT
        elif has_hit:
            label = LABEL_OCCUPIED
        elif n_empty >= BACKGROUND_FRAME_THRESHOLD:
            label = LABEL_BACKGROUND
        else:
            label = LABEL_UNKNOWN

        labels.append(label)
        counts[label] += 1
        coord_list = list(coord)
        buckets[label].append(coord_list)
        for k in masks:
            masks[k].append(k == label)
        items.append(
            {
                "voxel_coord": coord_list,
                "coord": coord_list,
                "coordinates": coord_list,
                "label": label,
                "classification": label,
                "label_name": label,
                "state": label,
                "class_name": label,
                "label_zh": LABEL_ZH[label],
                "label_code": LABEL_CODE[label],
                "is_background": label == LABEL_BACKGROUND,
                "is_occupied": label == LABEL_OCCUPIED,
                "is_conflict": label == LABEL_CONFLICT,
                "is_unknown": label == LABEL_UNKNOWN,
                "has_empty_evidence": has_empty,
                "has_hit_evidence": has_hit,
                "empty": has_empty,
                "hit": has_hit,
                "empty_frame_count": n_empty,
                "hit_frame_count": n_hit,
                "background_frame_count": n_empty,
                "empty_frames": e_list,
                "hit_frames": h_list,
                "empty_evidence": empty_details[i] if include_details else [],
                "hit_evidence": hit_details[i] if include_details else [],
                "evidence_details_included": include_details,
                "evidence_version": snapshot.version,
            }
        )

    by_coord: dict[str, str] = {",".join(str(x) for x in c): labels[i] for i, c in enumerate(coords)}
    by_index = {str(i): labels[i] for i in range(q)}

    return {
        "labels": labels,
        "voxel_labels": labels,
        "label_names": labels,
        "states": labels,
        "classifications": labels,
        "labels_zh": [LABEL_ZH[x] for x in labels],
        "label_ids": [LABEL_CODE[x] for x in labels],
        "label_codes": [LABEL_CODE[x] for x in labels],
        "results": items,
        "items": items,
        "entries": items,
        "classification_results": items,
        "classifications_detail": items,
        "labels_by_coord": by_coord,
        "labels_by_voxel": by_coord,
        "labels_by_index": by_index,
        "background_coords": buckets[LABEL_BACKGROUND],
        "occupied_coords": buckets[LABEL_OCCUPIED],
        "conflict_coords": buckets[LABEL_CONFLICT],
        "unknown_coords": buckets[LABEL_UNKNOWN],
        "coords_by_label": buckets,
        "background_mask": masks[LABEL_BACKGROUND],
        "occupied_mask": masks[LABEL_OCCUPIED],
        "conflict_mask": masks[LABEL_CONFLICT],
        "unknown_mask": masks[LABEL_UNKNOWN],
        "summary": dict(counts),
        "label_counts": dict(counts),
        "total": q,
        "count": q,
        "evidence_version": snapshot.version,
        "snapshot_version": snapshot.version,
        "version": snapshot.version,
        "evidence_id": snapshot.evidence_id,
        "background_frame_threshold": BACKGROUND_FRAME_THRESHOLD,
    }


def _echo_coord(
    query_coord: tuple[int, ...],
    axis: int,
    transverse_axes: tuple[int, ...],
    echo_axis_value: int,
) -> list[int]:
    coord = list(query_coord)
    coord[axis] = echo_axis_value
    return coord


# --------------------------------------------------------------------------- #
# Registry / service
# --------------------------------------------------------------------------- #
class BackgroundRegistry:
    """Holds per-frame registrations and publishes immutable snapshots."""

    def __init__(self, st: Any = None) -> None:
        self.store = st or default_store
        self._lock = threading.RLock()
        self._ray_cache_lock = threading.Lock()
        self._ray_cache: dict[
            tuple[int, int], dict[tuple[int, ...], np.ndarray]
        ] = {}
        self.registrations: dict[str, Registration] = {}
        self.registration_docs: dict[str, dict[str, Any]] = {}
        self.snapshots: dict[int, EvidenceSnapshot] = {}
        self.latest: EvidenceSnapshot = EvidenceSnapshot(version=0, frames={})
        self.snapshots[0] = self.latest
        self._version = 0
        self.register_count = 0
        self.failed_registration_count = 0

    # -- snapshot access ---------------------------------------------------- #
    def snapshot(self, version: Optional[int] = None) -> EvidenceSnapshot:
        if version is None:
            return self.latest
        snap = self.snapshots.get(int(version))
        if snap is None:
            raise APIError(
                409,
                "EVIDENCE_VERSION_UNAVAILABLE",
                f"evidence snapshot version {version} is not available",
                {"latest_version": self.latest.version},
            )
        return snap

    # -- parsing a registration body --------------------------------------- #
    def resolve_frame_id(self, payload: Any, frame_id: Optional[str]) -> str:
        fid = frame_id
        if fid is None and isinstance(payload, dict):
            _, raw = _first(payload, _FRAME_KEYS)
            fid = raw
        if fid is None:
            raise APIError(
                422,
                "FRAME_REQUIRED",
                "frame_id is required (path parameter or request body)",
            )
        return str(fid)

    def extract_entries(self, payload: Any) -> list[dict[str, Any]]:
        """Find the list of scan descriptors in many plausible shapes."""
        if isinstance(payload, list):
            return [e if isinstance(e, dict) else self._coerce_tuple_entry(e) for e in payload]

        if not isinstance(payload, dict):
            raise APIError(422, "INVALID_BODY", "registration body must be a JSON object or list")

        # Explicit descriptor list under one of the known keys.
        for key in _ENTRY_LIST_KEYS:
            raw_list = payload.get(key)
            if isinstance(raw_list, list):
                common = {k: payload[k] for k in payload if k not in (key,)}
                return [self._merge_entry(e, common, i) for i, e in enumerate(raw_list)]

        # {"view_ids": [1,2], "axis": "x", ...} common-fields expansion.
        _, raw_view_ids = _first(payload, ("view_ids", "viewIds", "ids"))
        if isinstance(raw_view_ids, list) and raw_view_ids and not all(
            isinstance(v, dict) for v in raw_view_ids
        ):
            return [self._merge_entry({"view_id": v}, payload, i) for i, v in enumerate(raw_view_ids)]

        # Maybe nested under {"registration": {...}} / {"background": {...}}.
        for nested_key in ("registration", "background", "evidence", "config"):
            nested = payload.get(nested_key)
            if isinstance(nested, dict):
                try:
                    return self.extract_entries(nested)
                except APIError:
                    pass

        # A single descriptor object at top level.
        if any(k in payload for k in _VIEW_ID_KEYS + _AXIS_KEYS):
            return [self._merge_entry({}, payload, 0)]

        raise APIError(
            422,
            "NO_SCANS",
            "registration must contain a 'scans' list of "
            "{view_id, axis, direction, start} descriptors",
        )

    @staticmethod
    def _coerce_tuple_entry(e: Any) -> dict[str, Any]:
        # [view_id, axis, direction, start] positional form.
        if isinstance(e, (list, tuple)):
            if len(e) == 4:
                return {"view_id": e[0], "axis": e[1], "direction": e[2], "start": e[3]}
            if len(e) == 3:
                return {"axis": e[0], "direction": e[1], "start": e[2]}
        raise APIError(422, "INVALID_SCAN", f"scan descriptor {e!r} is invalid")

    @staticmethod
    def _merge_entry(entry: Any, common: dict[str, Any], index: int) -> dict[str, Any]:
        if not isinstance(entry, dict):
            if isinstance(entry, (list, tuple)):
                entry = BackgroundRegistry._coerce_tuple_entry(entry)
            else:
                # Bare view id with common axis/start fields.
                entry = {"view_id": entry}
        # Allow {"view_id": 1, "scan": {"axis": "x", ...}} nesting.
        nested = entry.get("scan")
        if isinstance(nested, dict):
            entry = {**entry, **nested}
        merged: dict[str, Any] = {}
        # Common fields first...
        for k in _VIEW_ID_KEYS + _AXIS_KEYS + _DIR_KEYS + _START_KEYS + ("positive",):
            if k in common:
                merged[k] = common[k]
        # ...entry-specific fields win.
        merged.update(entry)
        merged.setdefault("_index", index)
        return merged

    # -- registration ------------------------------------------------------- #
    def _lenient_frame(self, fid: Any) -> Frame:
        """Resolve a frame from 'f1'/'1'/1/'frame-1' style references."""
        s = str(fid)
        frame = self.store.frames.get(s)
        if frame is not None:
            return frame
        m = re.fullmatch(r"(?:frame[-_]?|f)?0*(\d+)", s.strip().lower())
        if m:
            cand = f"f{int(m.group(1))}"
            frame = self.store.frames.get(cand)
            if frame is not None:
                return frame
        # Fall back to the standard 404.
        return self.store.get_frame(s)

    def register(
        self,
        payload: Any,
        frame_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Validate/build fully, then atomically replace one frame's reg."""
        raw_fid = self.resolve_frame_id(payload, frame_id)
        frame = self._lenient_frame(raw_fid)  # 404 on unknown frame
        fid = frame.frame_id
        entries = self.extract_entries(payload)

        # ---- Phase 1: resolve + validate everything (no state mutation) --- #
        resolved: list[tuple[dict[str, Any], View]] = []
        normalized: list[dict[str, Any]] = []
        seen_scan_keys: set[tuple[Any, ...]] = set()

        for i, entry in enumerate(entries):
            _, raw_view = _first(entry, _VIEW_ID_KEYS)
            if isinstance(raw_view, dict):
                _, nested_id = _first(raw_view, _VIEW_ID_KEYS + ("id",))
                raw_view = nested_id
            if raw_view is None:
                # Tolerated default: the frame's initial all-visible view.
                view = self.store.resolve_view("initial", frame_id=frame.frame_id)
                view_ref: Any = view.view_id
            else:
                view_ref = raw_view
                view = self.store.resolve_view(raw_view, frame_id=frame.frame_id)

            # resolve_view only enforces frame ownership for string refs, so
            # check identity explicitly (an int id of another frame must not
            # be indexed with this frame's voxel numbering).
            if view.frame is not frame:
                raise APIError(
                    400,
                    "VIEW_NOT_IN_FRAME",
                    f"view {view.view_id} belongs to frame "
                    f"{view.frame.frame_id}, not {frame.frame_id}",
                    {"view_id": view.view_id,
                     "frame_id": frame.frame_id,
                     "view_frame_id": view.frame.frame_id},
                )

            _, raw_axis = _first(entry, _AXIS_KEYS)
            if raw_axis is None:
                raise APIError(
                    422,
                    "AXIS_REQUIRED",
                    f"scan #{i} is missing 'axis' (x/y/z or 0/1/2)",
                )
            axis, embedded_sign = parse_axis(raw_axis, frame.coord_dim)
            direction = _entry_direction(entry, embedded_sign)
            start = _entry_start(entry, axis, frame.coord_dim)

            _, raw_sid = _first(entry, ("scan_id", "id", "name", "label"))
            label = entry.get("label") if isinstance(entry.get("label"), str) else None

            norm = {
                "view_ref": view_ref,
                "axis": axis,
                "direction": direction,
                "start": start,
                "scan_id": raw_sid,
                "label": label,
            }
            dedup_key = (view.view_id, axis, direction, start)
            if dedup_key in seen_scan_keys:
                # Exact duplicate scan in one document: idempotent dedupe
                # rather than a rejection (the document still replaces all).
                continue
            seen_scan_keys.add(dedup_key)
            normalized.append(norm)
            resolved.append((norm, view))

        # ---- Phase 2: build evidence off to the side ---------------------- #
        try:
            fe = build_frame_evidence(
                frame,
                resolved,
                self._ray_cache,
                self._ray_cache_lock,
            )
        except APIError:
            raise
        except Exception as exc:  # construction failure must not swap state
            self.failed_registration_count += 1
            raise APIError(500, "EVIDENCE_BUILD_FAILED", str(exc)) from exc

        # ---- Phase 3: atomic wholesale replacement + snapshot publish ----- #
        with self._lock:
            previous = self.registrations.get(fid)
            self._version += 1
            version = self._version
            reg = Registration(
                frame_id=fid,
                revision=(previous.revision + 1) if previous else 1,
                spec_count=len(normalized),
                snapshot_version=version,
                specs=[se.spec for se in fe.scans],
            )
            new_frames = dict(self.latest.frames)
            new_frames[fid] = fe
            snap = EvidenceSnapshot(version=version, frames=new_frames)
            self.snapshots[version] = snap
            self.latest = snap
            self.registrations[fid] = reg
            doc = {
                "frame_id": fid,
                "revision": reg.revision,
                "registered_at": reg.created_at,
                "scan_count": len(normalized),
                "scans": [_scan_detail_json(se) for se in fe.scans],
                "evidence_version": version,
            }
            self.registration_docs[fid] = doc
            self.register_count += 1

        return self.registration_response(fid)

    def registration_response(self, fid: str) -> dict[str, Any]:
        # Accept '1' in place of 'f1' on the GET path too.
        if fid not in self.registrations:
            try:
                canonical = self._lenient_frame(fid).frame_id
            except APIError:
                canonical = str(fid)
            if canonical in self.registrations:
                fid = canonical
        reg = self.registrations.get(fid)
        if reg is None:
            raise APIError(404, "REGISTRATION_NOT_FOUND", f"frame {fid!r} has no scan registration")
        doc = self.registration_docs[fid]
        previous_revision = reg.revision - 1
        return {
            **doc,
            "registration": doc,
            "registration_id": f"reg-{fid}-r{reg.revision}",
            "replaced": reg.revision > 1,
            "revision": reg.revision,
            "evidence_version": reg.snapshot_version,
            "snapshot_version": reg.snapshot_version,
            "evidence_id": f"evidence-v{reg.snapshot_version}",
            "previous_revision": previous_revision if previous_revision >= 1 else None,
            "whole_registration_replaced": True,
        }

    def list_registrations(self) -> dict[str, Any]:
        return {
            "registrations": [self.registration_docs[f] for f in sorted(self.registration_docs)],
            "count": len(self.registration_docs),
            "latest_evidence_version": self.latest.version,
            "evidence_version": self.latest.version,
        }

    def reset(self) -> None:
        """Clear all registrations (test isolation helper)."""
        with self._lock:
            self.registrations.clear()
            self.registration_docs.clear()
            self.snapshots.clear()
            self._version = 0
            self.latest = EvidenceSnapshot(version=0, frames={})
            self.snapshots[0] = self.latest
            self.register_count = 0
            self.failed_registration_count = 0
            with self._ray_cache_lock:
                self._ray_cache.clear()

    # -- query -------------------------------------------------------------- #
    def parse_query_coords(self, payload: Any) -> list[tuple[int, ...]]:
        raw_coords: Any = None
        if isinstance(payload, list):
            raw_coords = payload
        elif isinstance(payload, dict):
            _, raw_coords = _first(payload, _COORD_LIST_KEYS)
            if raw_coords is None:
                # Maybe a mapping {"0,0,0": ...}? or single coord fields.
                single = payload.get("voxel_coord", payload.get("coord"))
                if single is not None:
                    raw_coords = [single]
                elif all(k in payload for k in ("x", "y", "z")):
                    raw_coords = [[payload["x"], payload["y"], payload["z"]]]
                else:
                    coord_like = [
                        k for k in payload
                        if isinstance(k, str) and re.match(r"^[+-]?\d+\s*,\s*[+-]?\d+", k)
                    ]
                    if coord_like:
                        raw_coords = [k for k in coord_like]
                    else:
                        raise APIError(
                            422,
                            "COORDS_REQUIRED",
                            "query body needs 'voxel_coords' (a list of integer [x,y,z])",
                        )
        else:
            raise APIError(422, "INVALID_BODY", "query body must be an object or coordinate list")

        if not isinstance(raw_coords, list):
            raise APIError(422, "COORDS_REQUIRED", "'voxel_coords' must be a list")

        # Tolerate a single flat coordinate ([x, y, z]) and a flattened batch
        # ([x0,y0,z0, x1,y1,z1, ...]) in addition to list-of-coordinates.
        if raw_coords and all(
            isinstance(x, (int, float)) and not isinstance(x, bool)
            for x in raw_coords
        ):
            n_flat = len(raw_coords)
            if n_flat in (1, 2, 3, 4):
                raw_coords = [raw_coords]
            elif n_flat % 3 == 0:
                raw_coords = [raw_coords[i:i + 3] for i in range(0, n_flat, 3)]
            else:
                raise APIError(
                    422,
                    "INVALID_COORD",
                    f"flat coordinate list of length {n_flat} is neither one "
                    "coordinate nor a sequence of 3D triples",
                )

        coords: list[tuple[int, ...]] = []
        dim: Optional[int] = None
        for i, raw in enumerate(raw_coords):
            coord = _coerce_coord(raw, i)
            if dim is None:
                dim = len(coord)
                if dim == 0:
                    raise APIError(422, "INVALID_COORD", f"coords[{i}] is empty")
            elif len(coord) != dim:
                raise APIError(
                    422,
                    "COORD_DIM_MISMATCH",
                    f"coords[{i}] has dimension {len(coord)}, expected {dim}",
                )
            coords.append(coord)
        return coords

    def query(
        self,
        payload: Any,
        version: Optional[int] = None,
    ) -> dict[str, Any]:
        coords = self.parse_query_coords(payload)
        # An explicit argument wins; otherwise honor a version carried in the
        # body.  Either way ONE snapshot is pinned for the entire batch.
        if version is None and isinstance(payload, dict):
            version = _extract_version(payload)
        snap = self.snapshot(version)

        frame_filter: Optional[set[str]] = None
        wants_details: Optional[bool] = None
        if isinstance(payload, dict):
            _, raw_frames = _first(
                payload,
                ("frame_ids", "frameIds", "frames", "only_frames"),
            )
            if isinstance(raw_frames, list) and raw_frames:
                frame_filter = {str(x) for x in raw_frames}
            _, raw_detail = _first(
                payload,
                ("include_evidence", "evidence_detail", "include_details",
                 "verbose", "detailed"),
            )
            if isinstance(raw_detail, bool):
                wants_details = raw_detail
            elif isinstance(raw_detail, str):
                wants_details = raw_detail.strip().lower() in {"1", "true", "yes", "on"}

        # Small batches get the verbose per-evidence trails by default; large
        # batches stay compact (counts/booleans/labels only).
        if wants_details is None:
            wants_details = len(coords) <= DETAIL_AUTO_LIMIT

        result = classify_coords(
            snap, coords,
            frame_filter=frame_filter,
            include_details=wants_details,
        )
        result["registry"] = "background_evidence"
        result["registered_frame_count"] = len(snap.frames)
        result["evidence_details_included"] = wants_details
        if frame_filter is not None:
            result["frame_filter"] = sorted(frame_filter)
        return result


def _extract_version(payload: dict[str, Any]) -> Optional[int]:
    for k in ("evidence_version", "snapshot_version", "version", "evidence_id"):
        v = payload.get(k)
        if v is None:
            continue
        if isinstance(v, str) and v.startswith("evidence-v"):
            try:
                return int(v.rsplit("v", 1)[1])
            except (ValueError, IndexError):
                raise APIError(422, "INVALID_VERSION", f"bad evidence id {v!r}")
        try:
            return int(v)
        except (TypeError, ValueError):
            raise APIError(422, "INVALID_VERSION", f"bad evidence version {v!r}")
    return None


def _coerce_coord(raw: Any, index: int) -> tuple[int, ...]:
    if isinstance(raw, dict):
        if all(k in raw for k in ("x", "y", "z")):
            return (
                parse_integer_scalar(raw["x"], "x"),
                parse_integer_scalar(raw["y"], "y"),
                parse_integer_scalar(raw["z"], "z"),
            )
        for key in ("voxel_coord", "coord", "coordinate", "xyz", "position"):
            if key in raw:
                return _coerce_coord(raw[key], index)
        raise APIError(422, "INVALID_COORD", f"coords[{index}] object needs x/y/z or 'coord'")
    if isinstance(raw, str):
        from .parsing import parse_coord_key

        # Try 3D first, then generic lengths 1..4.
        for dim in (3, 2, 4, 1):
            parsed = parse_coord_key(raw, dim)
            if parsed is not None:
                return parsed
        raise APIError(422, "INVALID_COORD", f"coords[{index}]={raw!r} is not an integer coordinate")
    if isinstance(raw, (list, tuple)):
        return tuple(parse_integer_scalar(x, f"coords[{index}] component") for x in raw)
    raise APIError(422, "INVALID_COORD", f"coords[{index}]={raw!r} is not a coordinate")


def _spec_json(norm: dict[str, Any], view_id: int) -> dict[str, Any]:
    return {
        "view_id": view_id,
        "axis": norm["axis"],
        "direction": norm["direction"],
        "start": norm["start"],
        "scan_id": norm.get("scan_id"),
        "label": norm.get("label"),
    }


def _scan_detail_json(se: ScanEvidence) -> dict[str, Any]:
    s = se.spec
    rays = []
    for tkey in sorted(se.rays.keys()):
        r = se.rays[tkey]
        rays.append(
            {
                "transverse_coord": list(tkey),
                "transverse_axes": list(se.transverse_axes),
                "empty_range": [r.lo, r.hi] if r.has_empty_segment else None,
                "empty_segment": [r.lo, r.hi] if r.has_empty_segment else None,
                "first_echo_axis_coord": r.echo,
                "first_echo_coord": _full_coord(se.transverse_axes, tkey, s.axis, r.echo),
                "first_echo_voxel_index": r.echo_vidx,
                "hit": _echo_is_hit(se, r),
            }
        )
    return {
        "view_id": s.view_id,
        "axis": s.axis,
        "direction": s.direction,
        "start": s.start,
        "scan_id": s.scan_id,
        "label": s.label,
        "ray_count_with_echo": se.echo_count,
        "hit_count": se.hit_count,
        "empty_segment_storage": "inclusive [lo, hi] intervals; never expanded",
        "rays": rays,
    }


def _echo_is_hit(se: ScanEvidence, ray: RayEvidence) -> bool:
    return any(v.get("voxel_index") == ray.echo_vidx for v in se.hits.values())


def _full_coord(
    transverse_axes: tuple[int, ...],
    tkey: tuple[int, ...],
    axis: int,
    axis_value: int,
) -> list[int]:
    dim = len(transverse_axes) + 1
    coord = [0] * dim
    coord[axis] = axis_value
    for j, ax in enumerate(transverse_axes):
        coord[ax] = tkey[j]
    return coord


# Process-wide registry used by the HTTP application.
registry = BackgroundRegistry(default_store)
