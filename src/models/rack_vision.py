"""Vision check for the server-aisle task. OWNER: vision teammate.

The mechanics side (simjam_test.py) calls `check_bay` once the arm's wrist
camera is in front of the module the ticket names, and pulls the module only
if `match` is True. Keep this a plain function of an image so it can be
developed and tested on saved images (tests/images/) without a machine.

Contract (agree before changing it):
  - `expected_id` is the ticket's module, "<rack>-S<shelf>", e.g. "R6-S2".
  - `match` is True only if the label seen is `expected_id` AND its status
    light shows a fault. Anything else (wrong label, light ok, nothing
    found) is False, with the reason in `detail`.
  - Never raise for a bad image: return match=False and say why.

How it works:
  1. Find every ArUco marker (DICT_4X4_50) in the image. Marker id -> module id:
     id = (rack - 1) * 3 + (shelf - 1), so id 16 is "R6-S2".
  2. Pick the marker that matches the ticket. If none does, report the marker
     nearest the image centre as what was seen.
     (Labels can appear mirrored in the sim, so a flipped copy of the image is searched too.)
  3. Read that marker's status light: a small cube just to the right of the module's
     front label, a little below its centre. The marker's four corners define its own little coordinate
     grid (one unit = one marker width), so we can cut out "the area just to the right
     of this marker" even when the camera is at an angle, and ignore every other light.
  4. In that area, count amber pixels and green pixels by HSV hue. Amber = "fault",
     green = "ok".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

try:  # if the build ever leaves OpenCV out, check_bay refuses instead of the module failing to start
    import cv2
    import numpy as np
except ImportError as _missing:  # pragma: no cover
    cv2 = np = None
    _IMPORT_ERROR = f"{_missing}"
else:
    _IMPORT_ERROR = ""

if TYPE_CHECKING:
    from PIL import Image


@dataclass
class BayCheck:
    match: bool  # the module seen is the one the ticket names, and its light shows a fault
    seen_id: Optional[str]  # decoded label, e.g. "R6-S2"; None if no label was found
    light: Optional[str]  # "fault" | "ok" | None if no light was found
    detail: str  # short reason, shown in the run summary when the check fails


# --- Label geometry, in marker widths --------------------------------------------------------
# Measured from the marker's left edge (u = 0) and top edge (v = 0) as it appears in the image,
# 1 unit = one marker width. Tuned on the real MuJoCo snapshots in tests/images/: the label's
# white edge ends at u = 1.25, and the light sits right against it, from about u = 1.27 to 1.61,
# a little low: about v = 0.66 to 0.98. The search box covers that with some slack.
LIGHT_BOX_U = (1.22, 1.95)   # left/right edges of the search box
LIGHT_BOX_V = (0.35, 1.15)   # top/bottom edges of the search box
LIGHT_BOX_PX = 40            # the box is straightened out into a square of this many pixels

# --- Light colours, as OpenCV HSV (hue 0-179) -------------------------------------------------
# Amber RGB(1.0, 0.55, 0.0) is hue ~16; green RGB(0.1, 0.8, 0.1) is hue ~60.
# RETUNE these on the real MuJoCo snapshots in tests/images/ (see tests/test_rack_vision.py).
AMBER_HUE = (8, 28)
GREEN_HUE = (40, 85)
MIN_SATURATION = 100         # vivid colours only: ignores grey racks and the white label
MIN_VALUE = 60               # ignores deep shadow
MIN_LIGHT_FRACTION = 0.08    # at least 8% of the search box must be amber or green to count

_DETECTOR = None  # built on first use


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters(),
        )
    return _DETECTOR

_ID_PATTERN = re.compile(r"^R(\d+)-S([123])$")


def _visual_order(corners: np.ndarray) -> np.ndarray:
    """Reorder 4 corners as they appear in the image: top-left, top-right, bottom-right, bottom-left.
    (ArUco reports corners in the marker's own orientation, which may be turned or mirrored.)"""
    s = corners.sum(axis=1)             # x + y: smallest at top-left, largest at bottom-right
    d = corners[:, 1] - corners[:, 0]   # y - x: smallest at top-right, largest at bottom-left
    return np.float32([corners[s.argmin()], corners[d.argmin()], corners[s.argmax()], corners[d.argmax()]])


def find_markers(gray: np.ndarray) -> dict:
    """Find every label: {module_id: corners in the image}. The sim shows some labels mirrored
    (the texture is the same on every face of the box, so faces seen from the other side read
    backwards), and ArUco cannot read a mirrored marker, so we also look in a flipped copy."""
    found = {}
    width = gray.shape[1]
    for mirrored in (False, True):
        img = cv2.flip(gray, 1) if mirrored else gray
        corners_list, ids, _ = _detector().detectMarkers(img)
        if ids is None:
            continue
        for marker, corners in zip(ids.flatten(), corners_list):
            pts = corners.reshape(4, 2).astype(np.float32)
            if mirrored:
                pts[:, 0] = width - 1 - pts[:, 0]   # flip x back into the original image
            mid, pts = marker_to_module(int(marker)), _visual_order(pts)
            # Labels show on every face: keep the biggest one, the front face, not a side face.
            if mid not in found or cv2.contourArea(pts) > cv2.contourArea(found[mid]):
                found[mid] = pts
    return found


def marker_to_module(marker: int) -> str:
    """ArUco marker id -> module id, e.g. 16 -> "R6-S2"."""
    return f"R{marker // 3 + 1}-S{marker % 3 + 1}"


def _to_rgb_array(image) -> Optional[np.ndarray]:
    """PIL image (or numpy array) -> an RGB uint8 array, or None if it can't be read."""
    if image is None:
        return None
    if isinstance(image, np.ndarray):
        arr = image
    else:
        arr = np.asarray(image.convert("RGB"))
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return None
    return np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)


def read_light(rgb: np.ndarray, corners: np.ndarray) -> Optional[str]:
    """Look in the box just right of one marker and classify the light there.
    `corners` are the marker's 4 corners in the image: top-left, top-right, bottom-right, bottom-left."""
    u0, u1 = LIGHT_BOX_U
    v0, v1 = LIGHT_BOX_V
    unit_square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    marker_to_image = cv2.getPerspectiveTransform(unit_square, np.float32(corners))
    box_in_marker_units = np.float32([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]).reshape(-1, 1, 2)
    box_in_image = cv2.perspectiveTransform(box_in_marker_units, marker_to_image).reshape(4, 2)
    n = LIGHT_BOX_PX
    straighten = cv2.getPerspectiveTransform(box_in_image, np.float32([[0, 0], [n, 0], [n, n], [0, n]]))
    patch = cv2.warpPerspective(rgb, straighten, (n, n), flags=cv2.INTER_NEAREST, borderValue=(0, 0, 0))

    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vivid = (sat >= MIN_SATURATION) & (val >= MIN_VALUE)
    amber = (vivid & (hue >= AMBER_HUE[0]) & (hue <= AMBER_HUE[1])).mean()
    green = (vivid & (hue >= GREEN_HUE[0]) & (hue <= GREEN_HUE[1])).mean()
    if max(amber, green) < MIN_LIGHT_FRACTION:
        return None
    return "fault" if amber > green else "ok"


def check_bay(image: Image.Image, expected_id: str) -> BayCheck:
    """Look at one wrist-camera image and say whether it shows `expected_id` with a fault light."""
    if _IMPORT_ERROR:
        return BayCheck(False, None, None, f"vision unavailable: {_IMPORT_ERROR}")
    try:
        if not isinstance(expected_id, str) or not _ID_PATTERN.match(expected_id):
            return BayCheck(False, None, None, f"bad ticket id {expected_id!r} (want e.g. 'R6-S2')")
        rgb = _to_rgb_array(image)
        if rgb is None:
            return BayCheck(False, None, None, "no image (camera returned nothing or Pillow missing)")

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        markers = list(find_markers(gray).items())
        if not markers:
            return BayCheck(False, None, None, "no label found in the image")

        wanted = [m for m in markers if m[0] == expected_id]
        if not wanted:
            # Report the label nearest the image centre: that's the one the arm is facing.
            h, w = gray.shape
            centre = np.array([w / 2, h / 2])
            seen_id, corners = min(markers, key=lambda m: np.linalg.norm(m[1].mean(axis=0) - centre))
            light = read_light(rgb, corners)
            others = ", ".join(sorted(m[0] for m in markers))
            return BayCheck(False, seen_id, light, f"ticket says {expected_id}, camera sees {others}")

        seen_id, corners = wanted[0]
        light = read_light(rgb, corners)
        if light == "fault":
            return BayCheck(True, seen_id, light, f"{seen_id} found, status light amber (fault)")
        if light == "ok":
            return BayCheck(False, seen_id, light, f"{seen_id} found, but its light is green (ok): not faulty")
        return BayCheck(False, seen_id, None, f"{seen_id} found, but no status light beside it")
    except Exception as error:  # never raise: the mechanics side must always get an answer
        return BayCheck(False, None, None, f"vision error: {type(error).__name__}: {error}")
