"""HTTP routes for background-negative evidence and label queries.

The canonical surface is:

* ``POST/PUT /background/registrations``      register/replace one frame
* ``GET      /background/registrations``       list registrations
* ``GET      /background/registrations/{fid}`` one registration detail
* ``POST     /background/query``              classify a voxel batch
* ``POST/GET /demo/background``                self-checking demonstration

A wide set of resource-name aliases is registered (and every route is also
mounted under ``/api`` and ``/api/v1`` by ``app.main``) because callers name
this workflow variously ("evidence", "labels", "scans", "free space", ...).
"""

from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import APIRouter, Body, Query

from .background import _extract_version, registry
from .bg_demo import run_background_demo
from .core import APIError, store

bg_router = APIRouter()


# --------------------------------------------------------------------------- #
# OpenAPI examples (executable from /docs)
# --------------------------------------------------------------------------- #
REGISTER_EXAMPLES = {
    "three_axis_scans": {
        "summary": "Register two scans for one frame",
        "description": (
            "Each scan gives the occlusion view id intersected at the first "
            "echo, the scan axis, +/- direction and the integer start "
            "coordinate on that axis. Re-posting the same frame replaces the "
            "whole registration atomically."
        ),
        "value": {
            "frame_id": "f1",
            "scans": [
                {"view_id": 1, "axis": "x", "direction": "+", "start": 0},
                {"view_id": 1, "axis": 1, "direction": -1, "start": 12},
            ],
        },
    },
    "common_view_ids_expansion": {
        "summary": "Several view ids sharing axis/start fields",
        "value": {
            "frame_id": "f1",
            "axis": 0,
            "direction": 1,
            "start": -5,
            "view_ids": [1, 2],
        },
    },
}

QUERY_EXAMPLES = {
    "coords": {
        "summary": "Batch classify voxel coordinates",
        "value": {
            "voxel_coords": [[3, 3, 0], [5, 1, 1], [1, 3, 0], [9, 9, 9]],
        },
    },
    "pin_version": {
        "summary": "Pin one registered evidence snapshot for the batch",
        "value": {
            "evidence_version": 3,
            "voxel_coords": [[0, 0, 0], [1, 0, 0]],
        },
    },
}


# --------------------------------------------------------------------------- #
# Registration handlers
# --------------------------------------------------------------------------- #
def _do_register(payload: Any, frame_id: Optional[str]) -> dict[str, Any]:
    if payload is None:
        payload = {}
    return registry.register(payload, frame_id=frame_id)


@bg_router.post("/background/registrations", tags=["background evidence"])
def create_registration(
    payload: Any = Body(..., openapi_examples=REGISTER_EXAMPLES),
) -> dict[str, Any]:
    return _do_register(payload, None)


@bg_router.put("/background/registrations", tags=["background evidence"])
def put_registration(
    payload: Any = Body(..., openapi_examples=REGISTER_EXAMPLES),
) -> dict[str, Any]:
    return _do_register(payload, None)


@bg_router.post("/background/registrations/{frame_id}", tags=["background evidence"])
def create_registration_for_frame(
    frame_id: str,
    payload: Any = Body(default={}, openapi_examples=REGISTER_EXAMPLES),
) -> dict[str, Any]:
    return _do_register(payload, frame_id)


@bg_router.put("/background/registrations/{frame_id}", tags=["background evidence"])
def put_registration_for_frame(
    frame_id: str,
    payload: Any = Body(default={}, openapi_examples=REGISTER_EXAMPLES),
) -> dict[str, Any]:
    return _do_register(payload, frame_id)


@bg_router.get("/background/registrations", tags=["background evidence"])
def list_registrations() -> dict[str, Any]:
    return registry.list_registrations()


@bg_router.get("/background/registrations/{frame_id}", tags=["background evidence"])
def get_registration(frame_id: str) -> dict[str, Any]:
    return registry.registration_response(frame_id)


# --------------------------------------------------------------------------- #
# Query handler
# --------------------------------------------------------------------------- #
def _version_from_body(payload: Any) -> Optional[int]:
    if isinstance(payload, dict):
        return _extract_version(payload)
    return None


def _do_query(
    payload: Any,
    version: Optional[int] = None,
    frame_id: Optional[str] = None,
) -> dict[str, Any]:
    if payload is None:
        payload = {}
    if version is None:
        version = _version_from_body(payload)
    result = registry.query(payload, version=version)
    if frame_id is not None:
        result["path_frame_id"] = frame_id
    return result


@bg_router.post("/background/query", tags=["background evidence"])
def query_background(
    version: Optional[int] = Query(default=None, description="pin evidence snapshot version"),
    payload: Any = Body(default={}, openapi_examples=QUERY_EXAMPLES),
) -> dict[str, Any]:
    return _do_query(payload, version)


@bg_router.post("/background/labels", tags=["background evidence"])
def background_labels(
    version: Optional[int] = Query(default=None),
    payload: Any = Body(default={}, openapi_examples=QUERY_EXAMPLES),
) -> dict[str, Any]:
    return _do_query(payload, version)


@bg_router.get("/background/labels", tags=["background evidence"], include_in_schema=False)
def background_labels_get(coords: Optional[str] = None, version: Optional[int] = None) -> dict[str, Any]:
    if not coords:
        raise APIError(422, "COORDS_REQUIRED", "pass ?coords=[[x,y,z],...] as JSON")
    try:
        parsed = json.loads(coords)
    except json.JSONDecodeError as exc:
        raise APIError(422, "INVALID_COORDS", f"coords is not JSON: {exc}") from exc
    return _do_query({"voxel_coords": parsed}, version)


# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
@bg_router.post("/demo/background", tags=["demo"])
def demo_background() -> dict[str, Any]:
    return run_background_demo()


@bg_router.get("/demo/background", tags=["demo"])
def demo_background_get() -> dict[str, Any]:
    return run_background_demo()


# --------------------------------------------------------------------------- #
# Meta: background subsystem status
# --------------------------------------------------------------------------- #
@bg_router.get("/background", tags=["background evidence"])
def background_status() -> dict[str, Any]:
    return {
        "feature": "background-negative-evidence",
        "registration_count": len(registry.registrations),
        "registered_frames": sorted(registry.registrations.keys()),
        "latest_evidence_version": registry.latest.version,
        "register_calls": registry.register_count,
        "failed_registration_builds": registry.failed_registration_count,
        "labels": ["background", "occupied", "conflict", "unknown"],
        "rule": (
            "both empty+hit -> conflict; hit only -> occupied; "
            "empty in >=2 frames and no hit -> background; else unknown"
        ),
        "endpoints": {
            "register": "POST /background/registrations",
            "query": "POST /background/query",
            "demo": "POST /demo/background",
        },
    }


# --------------------------------------------------------------------------- #
# Compatibility aliases
# --------------------------------------------------------------------------- #
_REGISTER_PATHS = [
    "/background/register",
    "/background/register/{frame_id}",
    "/background/scans",
    "/background/scans/{frame_id}",
    "/background/scan-registrations",
    "/background/scan_registrations",
    "/background/occlusion-views",
    "/background/occlusion_views",
    "/background/frames/{frame_id}",
    "/background/frames/{frame_id}/registration",
    "/background/frames/{frame_id}/registrations",
    "/background/frames/{frame_id}/scans",
    "/background/registrations/frame/{frame_id}",
    "/evidence/registrations",
    "/evidence/registrations/{frame_id}",
    "/evidence/register",
    "/evidence/scans",
    "/evidence/scans/{frame_id}",
    "/evidence/frames/{frame_id}",
    "/registrations",
    "/registrations/{frame_id}",
    "/scan-registrations",
    "/scan_registrations",
    "/occlusion-scans",
    "/occlusion_scans",
    "/ray-scans",
    "/rays/register",
    "/scans",
    "/scans/register",
    "/freespace/registrations",
    "/free-space/registrations",
    "/occupancy/registrations",
    # Frame-scoped resource conventions.
    "/pointclouds/{frame_id}/background",
    "/pointclouds/{frame_id}/background/registration",
    "/pointclouds/{frame_id}/registrations",
    "/pointclouds/{frame_id}/scans",
    "/pointclouds/{frame_id}/occlusion-views",
    "/pointclouds/{frame_id}/occlusion_views",
    "/pointclouds/{frame_id}/scan-views",
    "/frames/{frame_id}/background",
    "/frames/{frame_id}/registrations",
    "/frames/{frame_id}/scans",
    "/frames/{frame_id}/occlusion-views",
    "/frames/{frame_id}/occlusion_views",
    "/frames/{frame_id}/scan-views",
]

_QUERY_PATHS = [
    "/background/classify",
    "/background/classification",
    "/background/label",
    "/background/batch-query",
    "/background/batch_query",
    "/background/voxels",
    "/background/negative-voxels",
    "/background/negative",
    "/background/mining",
    "/background/query-voxels",
    "/background/evidence/query",
    "/evidence",
    "/evidence/query",
    "/evidence/labels",
    "/evidence/classify",
    "/evidence/batch-query",
    "/labels",
    "/voxel-labels",
    "/voxel_labels",
    "/voxels/labels",
    "/voxels/classify",
    "/classify",
    "/classification",
    "/query",
    "/batch-query",
    "/batch_query",
    "/negative-samples/query",
    "/negative_samples/query",
    "/negative-samples",
    "/negative_samples",
    "/negatives/query",
    "/negatives",
    "/negative-voxels/query",
    "/background/batch",
    "/background/batch-classify",
    "/voxels/batch",
    "/voxels/batch-label",
    "/voxels/batch_classify",
    "/voxel/batch-label",
    "/mining/query",
    "/background-mining/query",
    "/freespace/query",
    "/free-space/query",
    "/free_space/query",
    "/freespace/labels",
    "/occupancy/query",
    "/occupancy/labels",
    "/rays/query",
    "/scans/query",
    # Frame-scoped query conventions (classification stays cross-frame).
    "/pointclouds/{frame_id}/background/query",
    "/pointclouds/{frame_id}/background/labels",
    "/pointclouds/{frame_id}/labels",
    "/frames/{frame_id}/background/query",
    "/frames/{frame_id}/labels",
]

_GET_REGISTRATION_PATHS = [
    "/background/register/{frame_id}",
    "/background/scans/{frame_id}",
    "/evidence/registrations/{frame_id}",
    "/registrations/{frame_id}",
    "/pointclouds/{frame_id}/background",
    "/pointclouds/{frame_id}/registrations",
    "/pointclouds/{frame_id}/scans",
    "/frames/{frame_id}/background",
    "/frames/{frame_id}/registrations",
    "/frames/{frame_id}/scans",
]


def _make_register_alias(path: str) -> None:
    frame_param = "{frame_id}" in path

    if frame_param:
        def handler(frame_id: str, payload: Any = Body(default={})) -> dict[str, Any]:
            return _do_register(payload, frame_id)
    else:
        def handler(payload: Any = Body(default={})) -> dict[str, Any]:
            return _do_register(payload, None)

    for method in ("post", "put"):
        bg_router.add_api_route(
            path,
            handler,
            methods=[method.upper()],
            tags=["background evidence (aliases)"],
            include_in_schema=False,
            name=f"alias_register_{method}_{path}",
        )


def _make_query_alias(path: str) -> None:
    frame_param = "{frame_id}" in path

    if frame_param:
        def handler(
            frame_id: str,
            version: Optional[int] = Query(default=None),
            payload: Any = Body(default={}),
        ) -> dict[str, Any]:
            return _do_query(payload, version, frame_id)
    else:
        def handler(
            version: Optional[int] = Query(default=None),
            payload: Any = Body(default={}),
        ) -> dict[str, Any]:
            return _do_query(payload, version)

    bg_router.add_api_route(
        path,
        handler,
        methods=["POST"],
        tags=["background evidence (aliases)"],
        include_in_schema=False,
        name=f"alias_query_{path}",
    )


def _make_get_reg_alias(path: str) -> None:
    def handler(frame_id: str) -> dict[str, Any]:
        return registry.registration_response(frame_id)

    bg_router.add_api_route(
        path,
        handler,
        methods=["GET"],
        tags=["background evidence (aliases)"],
        include_in_schema=False,
        name=f"alias_getreg_{path}",
    )


for _p in _REGISTER_PATHS:
    _make_register_alias(_p)
for _p in _QUERY_PATHS:
    _make_query_alias(_p)
for _p in _GET_REGISTRATION_PATHS:
    _make_get_reg_alias(_p)


# A bare POST /background is a query (resource = label classification) while
# GET /background is the status handler declared above.
def _bare_background_post(
    version: Optional[int] = Query(default=None),
    payload: Any = Body(default={}),
) -> dict[str, Any]:
    return _do_query(payload, version)


bg_router.add_api_route(
    "/background",
    _bare_background_post,
    methods=["POST"],
    tags=["background evidence"],
    include_in_schema=False,
)


# Health extension: include background counts in the main health payload via a
# tiny extra route (the existing /health stays untouched for old tests).
@bg_router.get("/background/health", tags=["meta"], include_in_schema=False)
def background_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "feature": "background-negative-evidence",
        "registrations": len(registry.registrations),
        "latest_evidence_version": registry.latest.version,
        "frames_in_latest_snapshot": len(registry.latest.frames),
        "store_frames": len(store.frames),
    }


@bg_router.post("/admin/reset-background", tags=["meta"], include_in_schema=False)
def reset_background() -> dict[str, Any]:
    """Clear background registrations without touching point-cloud frames."""
    registry.reset()
    return {"status": "reset", "latest_evidence_version": 0}
