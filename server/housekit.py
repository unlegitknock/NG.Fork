"""The house kit: realistic building models placed on the footprints they fit (BNE_HOUSE_KIT, default on).

A road tile's buildings (buildings.road_tile) are the map's footprints planned by buildings.plan. Before they are
drawn, each one is offered to the kit (housekit_catalog.MODELS, made by tools/build_house_kit.py): a model fits a
building when

  - the building is an ordinary one: an accepted class, standing on the ground in one piece (no parts stacked on it,
    no courtyard, no parking deck, no regional French model, no tunnel or road through it), with a roof of the model's
    kind (pitched / flat) and its tile in one of the model's regions;
  - its footprint is near a rectangle (RECT_FILL of its oriented box) and one of the box's sides faces a road within
    FRONT_ROAD_M (the street front: the model's -Y turns to it);
  - at one uniform scale within SCALE (never stretched one way), the model's front matches that side to WIDTH_TOL, its
    depth the box's other side to DEPTH_TOL and its height the building's planned top (eaves plus roof) to HEIGHT_TOL;
  - its sides agree with the neighbours: a 'party' wall must touch another footprint, a 'facade' (windows) must not,
    a 'gable' may do either;
  - the ground under it is level to SLOPE_M (a model has no plinth for a slope).

Of the models that fit, the one chosen is hashed from the building's own seed (buildings.plan's: its position), among
those within PICK_BAND of the best fit, so a building keeps its model from any anchor and on every visit, and
neighbours of the same size get different ones. SHARE (BNE_HOUSE_KIT_SHARE, 0-1) of the buildings that fit take a
model, hashed too. A building that takes one becomes a Forest row (trees.lua: the model's group, rank 0, drawn as long
as its road tile is) and is left out of the drawn tile mesh; its collision mesh and collider box stay the procedural
building's (collision unchanged), as do the far tiles (their lite meshes, shown beyond the road tiles). Everything
else is drawn as before.

A local kit (optional, never in the repository): the folder BNE_HOUSE_KIT_LOCAL names, else <repository>/local/house_kit
(git-ignored). Its housekit_local.json ({"format": 1, "models": {name: catalog entry}}) adds models of the player's own
to the catalog, and its mod/ folder holds their shapes and Forest groups (lua/ge/extensions/beamngEarth/
houseKitLocalAssets.lua: trees.lua loads it when it is there), which install.py links into the game's mods (never
copied). The road tiles' key holds the file's hash: a changed local kit rebuilds them. A local kit is for models the
player may use but not share; docs/HOUSE_KIT.md says how one is made.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

import dmath
import dnp
import housekit_catalog

ON = os.environ.get("BNE_HOUSE_KIT", "on").strip().lower() not in ("off", "0", "false", "no")
SHARE = min(1.0, max(0.0, float(os.environ.get("BNE_HOUSE_KIT_SHARE", "1.0") or 1.0)))
FORMAT = 1                      # what a placed model's row holds (in the road tiles' key with the catalog: CACHE_PARTS)

RECT_FILL = 0.88                # footprint area / oriented box area at least
FRONT_ROAD_M = 30.0             # m: a side's middle this near a road's edge faces it
SCALE = (0.88, 1.12)            # the uniform scale a model may be drawn at
WIDTH_TOL = 0.07                # the front's width to within this share of the building's
DEPTH_TOL = 0.15                # the depth likewise (a deep house's back is not seen from the street)
DEPTH_MIN_M = 1.2               # ... but always this much slack
HEIGHT_TOL = 0.22               # the top's height likewise (buildings.plan's top is a prediction where not mapped)
SLOPE_M = 0.6                   # m: highest minus lowest ground under it at most
SIDE_PROBE_M = 0.6              # m out from a side where a neighbour's footprint counts as touching it
PICK_BAND = 0.15                # models within this much of the best fit's error are chosen among by hash (each one
                                # that passes fits(); a narrower band repeated one model along a uniform row)
PITCHED = {"gabled", "hipped", "half-hipped", "pyramidal", "mansard", "gambrel", "saltbox"}
SKIP_CLASSES = None             # (the catalog's classes are the allow list: anything else is never offered)

LOCAL_FORMAT = 1                # housekit_local.json's "format" understood
LOCAL_KEYS = ("group", "kind", "roof", "width", "depth", "height", "sides", "classes", "regions")


def local_dir():
    """The local kit's folder (it need not exist)."""
    env = os.environ.get("BNE_HOUSE_KIT_LOCAL", "").strip()
    return Path(env) if env else Path(__file__).resolve().parents[1] / "local" / "house_kit"


def load_local(folder=None):
    """(models, hash of housekit_local.json) of the local kit, or ({}, None) when there is none or it cannot be read
    (said once on stderr). Entries missing a catalog field, of a group the repository's catalog has, or of a size that
    is not positive are left out. Its placements (local_placed) are read with it."""
    models, h, _placed = _read_local(folder)
    return models, h


def _read_local(folder=None):
    """(models, hash, placements) of the local kit: load_local, and its "placed" list - [{"model": name, "lat", "lon",
    "yaw": degrees (trees.lua's: the model's -Y turned onto the street, 0 = facing south), optional "title"}] of
    models drawn at exactly that spot every time (placed_rows), each of one of its models."""
    path = Path(folder or local_dir()) / "housekit_local.json"
    try:
        data = path.read_bytes()
    except OSError:
        return {}, None, []
    try:
        doc = json.loads(data.decode("utf-8"))
        if doc.get("format") != LOCAL_FORMAT:
            raise ValueError(f"format {doc.get('format')!r}, not {LOCAL_FORMAT}")
        models = {}
        taken = {m["group"] for m in housekit_catalog.MODELS.values()}
        for name, m in sorted(doc.get("models", {}).items()):
            if all(k in m for k in LOCAL_KEYS) and m["group"] not in taken and name not in housekit_catalog.MODELS \
                    and min(float(m["width"]), float(m["depth"]), float(m["height"])) > 0:
                models[name] = m
        placed = []
        for p in doc.get("placed", []) or []:
            if p.get("model") in models and all(isinstance(p.get(k), (int, float)) for k in ("lat", "lon", "yaw")):
                placed.append({"model": p["model"], "lat": float(p["lat"]), "lon": float(p["lon"]),
                               "yaw": float(p["yaw"]) % 360.0, "title": str(p.get("title", ""))})
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        import sys
        print(f"house kit: the local kit {path} is not read ({e})", file=sys.stderr)
        return {}, None, []
    return models, hashlib.sha256(data).hexdigest()[:16], placed


LOCAL, LOCAL_HASH, LOCAL_PLACED = _read_local() if ON else ({}, None, [])
MODELS = {**housekit_catalog.MODELS, **LOCAL}
CACHE_PARTS = ("housekit", FORMAT, housekit_catalog.FORMAT, ON, SHARE, LOCAL_HASH)


def _hash01(*vals):
    import buildings
    return buildings._hash01(*vals)


def region_ok(model, lat, lon):
    """Whether the model belongs where (lat, lon) is: its region style and its box."""
    if lat is None or lon is None:
        return False
    import buildings
    if buildings.region_style(lat, lon).name not in model["regions"]:
        return False
    box = model.get("box")
    return box is None or (box[0] <= lon <= box[2] and box[1] <= lat <= box[3])


def _inside(ring, p):
    """Whether point p is inside ring (n, 2) (crossings; comparisons only)."""
    x, y = float(p[0]), float(p[1])
    xs, ys = ring[:, 0], ring[:, 1]
    xn, yn = np.roll(xs, -1), np.roll(ys, -1)
    cross = (ys > y) != (yn > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = xs + (y - ys) * (xn - xs) / (yn - ys)
    return bool(np.count_nonzero(cross & (x < xi)) % 2)


def _touches(rings, i, a, b, out):
    """Whether another ring than rings[i] covers the probes SIDE_PROBE_M out from side a-b (out: its outward unit
    normal): at a quarter, half and three quarters along it."""
    probes = [a + (b - a) * f + out * SIDE_PROBE_M for f in (0.25, 0.5, 0.75)]
    lo = np.min(probes, 0) - 0.01
    hi = np.max(probes, 0) + 0.01
    for j, r in enumerate(rings):
        if j == i or r is None:
            continue
        if (r[:, 0].max() < lo[0] or r[:, 0].min() > hi[0] or r[:, 1].max() < lo[1] or r[:, 1].min() > hi[1]):
            continue
        if sum(_inside(r, p) for p in probes) >= 2:
            return True
    return False


def _segs(lines, x0, y0):
    """The road lines' segments relative to (x0, y0): (A (n, 2), B (n, 2), half widths (n,))."""
    A, B, H = [], [], []
    for ln in lines or ():
        p = np.asarray(ln[0], np.float64)[:, :2] - [x0, y0]
        if len(p) >= 2:
            A.append(p[:-1]), B.append(p[1:]), H.append(np.full(len(p) - 1, float(ln[1])))
    if not A:
        return None
    return np.concatenate(A), np.concatenate(B), np.concatenate(H)


def _road_gap(segs, p):
    """Distance from p to the nearest road's edge (its centreline less its half width)."""
    A, B, H = segs
    D = B - A
    L2 = np.maximum(D[:, 0] * D[:, 0] + D[:, 1] * D[:, 1], 1e-12)
    t = np.clip(((p[0] - A[:, 0]) * D[:, 0] + (p[1] - A[:, 1]) * D[:, 1]) / L2, 0.0, 1.0)
    qx, qy = A[:, 0] + t * D[:, 0] - p[0], A[:, 1] + t * D[:, 1] - p[1]
    d = dnp.hypot(qx, qy) - H
    return float(d.min())


def eligible(spec, gmin, gmax):
    """Whether a planned building may take a model at all (before its size is asked)."""
    if spec.fr_house or spec.holes or spec.deck or spec.ship or spec.steeple or spec.portal or spec.across:
        return False
    if (spec.min_h or 0.0) > 0.5 or spec.skel:
        return False
    if gmax - gmin > SLOPE_M:
        return False
    if spec.roof != "flat" and spec.roof not in PITCHED:
        return False
    return True


def top_of(spec, hw):
    """The planned building's top above its base: eaves plus its roof's rise."""
    import buildings
    if spec.roof == "flat":
        return float(spec.height)
    rise = spec.roof_h if spec.roof_h else buildings.roof_rise(spec.roof, hw, buildings.roof_pitch(spec))
    return float(spec.height) + float(rise)


def fits(model, width, depth, top, attached):
    """The error of the model on a building of front width, depth and top (m) with sides attached {L, R, B: bool},
    and its scale: (error, scale), or None when it does not fit."""
    s = width / model["width"]
    if not (SCALE[0] <= s <= SCALE[1]):
        return None
    if abs(model["depth"] * s - depth) > max(DEPTH_TOL * depth, DEPTH_MIN_M):
        return None
    if abs(model["height"] * s - top) > HEIGHT_TOL * top:
        return None
    for side, kind in model["sides"].items():
        if kind == "party" and not attached[side]:
            return None
        if kind == "facade" and attached[side]:
            return None
    err = abs(s - 1.0) + abs(model["depth"] * s - depth) / depth + abs(model["height"] * s - top) / top
    return err, s


def place(items, lines, x0, y0, lat, lon, models=None):
    """(kit rows, the items left to draw). items: [(Spec, gmin, gmax)] with rings relative to (x0, y0); lines: the road
    tile's centrelines [(points (k, 2+) anchor frame, half width, ...)]; lat, lon: the tile's middle. Rows are trees.lua
    rows [group, x, y, z, yaw, scale, height, rank] in the anchor frame. Pure (no state)."""
    models = MODELS if models is None else models
    if not ON or not items:
        return [], items
    here = {k: m for k, m in models.items() if region_ok(m, lat, lon)}
    segs = _segs(lines, x0, y0)
    if not here or segs is None:
        return [], items
    rings = [np.asarray(spec.ring, np.float64)[:, :2] for spec, _g0, _g1 in items]
    cents = [r.mean(0) for r in rings]
    lo = np.array([r.min(0) for r in rings])
    hi = np.array([r.max(0) for r in rings])
    import buildings
    rows, keep = [], []
    for i, (spec, gmin, gmax) in enumerate(items):
        if spec.kit:                    # (under a placed model: placed_rows)
            continue
        row = None
        cls = spec.cls or ""
        if eligible(spec, gmin, gmax) and any(cls in m["classes"] for m in here.values()) \
                and not _stacked(i, rings, cents, lo, hi):
            row = _fit_one(spec, i, rings, gmin, gmax, here, segs, x0, y0, cls, buildings)
        if row is None:
            keep.append((spec, gmin, gmax))
        else:
            spec.kit = row[0]           # (buildings.drawn_items leaves it out of the drawn mesh)
            rows.append(row)
    return rows, keep


def _stacked(i, rings, cents, lo, hi):
    """Whether another footprint's middle is inside ring i or its middle inside another's (a building drawn as parts,
    a part over another)."""
    near = np.flatnonzero((lo[:, 0] <= hi[i, 0]) & (hi[:, 0] >= lo[i, 0]) & (lo[:, 1] <= hi[i, 1]) & (hi[:, 1] >= lo[i, 1]))
    return any(j != i and (_inside(rings[i], cents[j]) or _inside(rings[j], cents[i])) for j in near)


def _fit_one(spec, i, rings, gmin, gmax, here, segs, x0, y0, cls, buildings):
    ring = rings[i]
    c, u, hl, hw = buildings.oriented_box(ring)
    hl, hw = float(hl), float(hw)
    if hl <= 0 or hw <= 0 or abs(buildings._area2(ring)) / 2 < RECT_FILL * 4 * hl * hw:
        return None
    v = np.array([-u[1], u[0]])
    # the box's four sides: (middle, outward normal, half length along it, half depth behind it)
    sides = [(c + v * hw, v, hl, hw), (c - v * hw, -v, hl, hw), (c + u * hl, u, hw, hl), (c - u * hl, -u, hw, hl)]
    gaps = [_road_gap(segs, m + n * 0.5) for m, n, _h, _d in sides]
    k = int(np.argmin(gaps))
    if gaps[k] > FRONT_ROAD_M:
        return None
    mid, n, half, depth_half = sides[k]
    # a viewer in the street looking at the front (along -n) has on the right (-n rotated clockwise) the model's +X: R
    right = np.array([-n[1], n[0]])
    width, depth = 2 * half, 2 * depth_half
    attached = {
        "R": _touches(rings, i, mid + right * half - n * depth, mid + right * half, right),
        "L": _touches(rings, i, mid - right * half, mid - right * half - n * depth, -right),
        "B": _touches(rings, i, mid - n * depth - right * half, mid - n * depth + right * half, -n),
    }
    top = top_of(spec, hw)
    if top <= 0:
        return None
    cands = []
    for name in sorted(here):
        m = here[name]
        if cls not in m["classes"]:
            continue
        if (m["roof"] == "flat") != (spec.roof == "flat"):
            continue
        f = fits(m, width, depth, top, attached)
        if f is not None:
            cands.append((f[0], name, f[1]))
    if not cands:
        return None
    if SHARE < 1.0 and _hash01(spec.seed, "housekit-share") >= SHARE:
        return None
    best = min(e for e, _n, _s in cands)
    pool = [(nm, s) for e, nm, s in cands if e <= best + PICK_BAND]
    name, s = pool[int(_hash01(spec.seed, "housekit") * len(pool)) % len(pool)]
    m = here[name]
    centre = mid - n * (m["depth"] * s / 2)          # its front on the building's front, its middle on the front's middle
    yaw = math.degrees(dmath.atan2(float(n[0]), float(-n[1]))) % 360.0     # local -Y onto n (trees.lua's rotation)
    z = (gmin + gmax) / 2.0
    return [m["group"], round(float(centre[0] + x0), 2), round(float(centre[1] + y0), 2), round(float(z), 2),
            round(yaw, 1), round(s, 4), round(m["height"] * s, 3), 0.0]


PLACED_CLEAR_M = 1.0            # m round a placed model's box in which no other prop or building is drawn


def _placed_box(m, x, y, yaw, pad=0.0):
    """The corners (4, 2) of a placed model's footprint box (width x depth about its origin), turned by yaw."""
    a = math.radians(yaw)
    ca, sa = dmath.cos(a), dmath.sin(a)
    hw, hd = m["width"] / 2 + pad, m["depth"] / 2 + pad
    local = np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]])
    # (trees.lua's yaw: the model's -Y onto (sin yaw, -cos yaw), a turn about z by yaw)
    rot = np.array([[ca, -sa], [sa, ca]])
    return local @ rot.T + [x, y]


def placed_rows(frame, ground, items, props, x0, y0, tile, placed=None, models=None):
    """The Forest rows of the local kit's placed models (LOCAL_PLACED) whose spot is in the road tile [x0, x0+tile) x
    [y0, y0+tile) (anchor frame), each standing on the lowest ground under its box's corners and middle (ground: xy
    (n, 2) -> z, railways.point_ground's). The tile's buildings under one (their middle within PLACED_CLEAR_M of its
    box) are marked as drawn by it (spec.kit: drawn_items leaves them out, housekit.place skips them) and props whose
    spot is there are removed from props (street trees, signs, ... never inside it). Deterministic: every visit the same."""
    placed = LOCAL_PLACED if placed is None else placed
    models = MODELS if models is None else models
    rows = []
    for p in placed:
        m = models.get(p["model"])
        if m is None:
            continue
        x, y, _z = frame.geodetic_to_enu(p["lat"], p["lon"], 0.0)
        x, y = float(x), float(y)
        if not (x0 <= x < x0 + tile and y0 <= y < y0 + tile):
            continue
        box = _placed_box(m, x, y, p["yaw"])
        z = float(np.min(ground(np.vstack([box, [[x, y]]]))))
        clear = _placed_box(m, x, y, p["yaw"], PLACED_CLEAR_M)
        for spec, _g0, _g1 in items or ():
            c = np.asarray(spec.ring, np.float64)[:, :2].mean(0) + [x0, y0]
            if _inside(clear, c):
                spec.kit = m["group"]
        props[:] = [r for r in props if not _inside(clear, (float(r[1]), float(r[2])))]
        rows.append([m["group"], round(x, 2), round(y, 2), round(z, 2), round(p["yaw"], 1), 1.0,
                     round(float(m["height"]), 3), 0.0])
    return rows
