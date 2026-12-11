"""Tests for rack_vision.check_bay.

Synthetic images: grey background, a label PNG pasted as the module's 60 mm front face (sometimes
mirrored, as the sim shows some faces), and an amber or green square right beside it, a little low,
as in the real snapshots. Some get a mild perspective warp.

Real snapshots: every tests/images/<shown-id>_<light>.jpg (or .png) is checked as in
tests/images/README.md: with the ticket = the shown id it matches only if the light is "fault";
with a different ticket it never matches.

Run from the repo root:  python3 -m pytest tests/ -q
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models.rack_vision import check_bay  # noqa: E402

LABELS = ROOT / "assets" / "labels"
SNAPSHOTS = ROOT / "tests" / "images"
AMBER = (255, 140, 0)    # RGB(1.0, 0.55, 0.0)
GREEN = (26, 204, 26)    # RGB(0.1, 0.8, 0.1)
TICKET = "R6-S2"


def scene(modules, px_per_mm=2.5, warp=0.0, size=(640, 480), mirror=False):
    """Draw modules on a grey background. modules: list of (module_id, light_rgb or None, x_mm, y_mm),
    where (x_mm, y_mm) is the face's top-left corner, measured from the image centre."""
    w, h = size
    img = np.full((h, w, 3), 110, np.uint8)
    face = int(60 * px_per_mm)
    for mid, light, x_mm, y_mm in modules:
        label = cv2.cvtColor(cv2.imread(str(LABELS / f"{mid}.png")), cv2.COLOR_BGR2RGB)
        label = cv2.resize(label, (face, face), interpolation=cv2.INTER_AREA)
        if mirror:
            label = cv2.flip(label, 1)
        x = int(w / 2 + x_mm * px_per_mm)
        y = int(h / 2 + y_mm * px_per_mm)
        img[y:y + face, x:x + face] = label
        if light is not None:
            # as in the real snapshots: right against the label, 14 mm square, 36 mm below the face top
            lx = x + face + int(1 * px_per_mm)
            ls = int(14 * px_per_mm)
            ly = y + int(36 * px_per_mm)
            img[ly:ly + ls, lx:lx + ls] = light
    if warp:
        d = warp * w
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[d, d / 2], [w - d / 3, 0], [w, h], [d / 2, h - d / 3]])
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=(110, 110, 110))
    return Image.fromarray(img)


def centred(mid, light, **kw):
    """One module, roughly centred (face plus light is ~95 mm wide)."""
    return scene([(mid, light, -48, -30)], **kw)


@pytest.mark.parametrize("warp", [0.0, 0.06])
@pytest.mark.parametrize("px_per_mm", [2.0, 3.5])   # marker 80 px and 140 px wide
def test_right_module_with_fault_matches(warp, px_per_mm):
    r = check_bay(centred(TICKET, AMBER, warp=warp, px_per_mm=px_per_mm), TICKET)
    assert (r.match, r.seen_id, r.light) == (True, TICKET, "fault"), r


def test_mirrored_label_is_read():
    r = check_bay(scene([(TICKET, AMBER, -48, -30)], mirror=True), TICKET)
    assert (r.match, r.seen_id, r.light) == (True, TICKET, "fault"), r


def test_right_module_with_ok_light_does_not_match():
    r = check_bay(centred(TICKET, GREEN), TICKET)
    assert (r.match, r.seen_id, r.light) == (False, TICKET, "ok"), r


def test_wrong_module_does_not_match():
    r = check_bay(centred("R5-S2", AMBER), TICKET)
    assert (r.match, r.seen_id) == (False, "R5-S2"), r
    assert "R6-S2" in r.detail


def test_no_label():
    blank = Image.fromarray(np.full((480, 640, 3), 110, np.uint8))
    r = check_bay(blank, TICKET)
    assert (r.match, r.seen_id, r.light) == (False, None, None), r


def test_no_light_beside_label():
    r = check_bay(centred(TICKET, None), TICKET)
    assert (r.match, r.seen_id, r.light) == (False, TICKET, None), r


def test_uses_the_light_beside_the_ticket_module_not_its_neighbours():
    # The ticket's module has a green light; its neighbours either side and below have amber ones.
    img = scene([
        ("R6-S1", AMBER, -150, -30),
        (TICKET, GREEN, -48, -30),
        ("R6-S3", AMBER, 55, -30),
        ("R7-S2", AMBER, -48, 50),
    ], px_per_mm=2.0)
    r = check_bay(img, TICKET)
    assert (r.match, r.seen_id, r.light) == (False, TICKET, "ok"), r


def test_ticket_module_off_centre_among_several_still_matches():
    img = scene([("R6-S1", GREEN, -150, -30), (TICKET, AMBER, 55, -30)], px_per_mm=2.0)
    r = check_bay(img, TICKET)
    assert (r.match, r.seen_id, r.light) == (True, TICKET, "fault"), r


@pytest.mark.parametrize("bad", [None, "not an image", Image.new("RGB", (0, 0))])
def test_bad_image_never_raises(bad):
    r = check_bay(bad, TICKET)
    assert r.match is False and r.detail


def test_bad_ticket_never_raises():
    r = check_bay(centred(TICKET, AMBER), "rack six")
    assert r.match is False and "ticket" in r.detail


def test_fast_enough():
    img = centred(TICKET, AMBER)
    t0 = time.perf_counter()
    for _ in range(10):
        check_bay(img, TICKET)
    assert (time.perf_counter() - t0) / 10 < 0.1


SNAPSHOT_FILES = sorted(p for p in SNAPSHOTS.glob("*_*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) \
    if SNAPSHOTS.exists() else []


@pytest.mark.skipif(not SNAPSHOT_FILES, reason="no real snapshots in tests/images/ yet")
@pytest.mark.parametrize("path", SNAPSHOT_FILES, ids=[p.stem for p in SNAPSHOT_FILES])
def test_real_snapshot(path):
    shown_id, light = path.stem.split("_", 1)
    r = check_bay(Image.open(path), shown_id)                 # ticket = the module shown
    assert (r.match, r.seen_id, r.light) == (light == "fault", shown_id, light), r


@pytest.mark.skipif(not (SNAPSHOTS / "R6-S2_ok.jpg").exists(), reason="snapshot missing")
def test_real_snapshot_wrong_ticket():
    r = check_bay(Image.open(SNAPSHOTS / "R6-S2_ok.jpg"), "R6-S1")
    assert r.match is False and r.seen_id == "R6-S2", r
