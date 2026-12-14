"""The house kit: realistic building models (tools/house_kit_sources.json) baked into the mod's shapes, for
server/housekit.py to place on footprints they fit (trees.lua Forest rows).

    python tools/build_house_kit.py --src <folder of the source .glb files>

Each model is decoded with the server's own glTF reader (threedmr.gltf_mesh: Z up, metres), moved so the middle of its
ground outline (its vertices within BASE_M of its lowest point, seen from above) is the origin and its lowest point is
z 0, its street front kept towards -Y, and written as a Collada shape with three detail levels (the model, and two
coarser ones by vertex clustering that keep each triangle's own texture coordinates) and no collision (the building's
procedural collision mesh stays: buildings.road_tile). Its colour textures become BC7 sRGB DDS (TEX_MAX px at most),
one v1.5 material per texture slot. Outputs (generated: edit this builder, not them):

  mod/.../art/shapes/beamngEarth/house_kit/   bne_hk_<name>.dae, bne_hk_<name>_<k>.dds, main.materials.json
  mod/.../beamngEarth/houseKitAssets.lua      the Forest groups (trees.lua)
  server/housekit_catalog.py                  each model's measured size and how it may be used (server/housekit.py)

The source files are not kept in the repository; their licences and credits are (CREDITS.md, docs/HOUSE_KIT.md).
Untrusted input: the files are decoded only (no paths or scripts in them are followed).
"""
import argparse
import io
import json
import math
import sys
import uuid
from pathlib import Path

try:
    import npyfirst  # noqa: F401
except ImportError:
    pass
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tools"))
import bc7  # noqa: E402
import threedmr  # noqa: E402
from build_rail_crossing_props import Mesh, write_dae  # noqa: E402

SOURCES = ROOT / "tools" / "house_kit_sources.json"
OUT = ROOT / "mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/house_kit"
VFS = "/levels/beamng_earth/art/shapes/beamngEarth/house_kit"
LUA = ROOT / "mod/beamng_earth/lua/ge/extensions/beamngEarth/houseKitAssets.lua"
CATALOG = ROOT / "server" / "housekit_catalog.py"
CREDITS = ROOT / "docs" / "HOUSE_KIT_CREDITS.md"
BASE_M = 1.0            # m: vertices this near the lowest point make the ground outline
TEX_MAX = 1024          # px: a texture's longer side at most
LODS = ((100, None), (30, 0.75), (6, 2.5))   # (size px, clustering cell m: None the model itself)
SHOW_M = 1000           # m: the Forest groups' cap; at least roads.DROP_M, so a model shows while its road tile does
FORMAT = 1              # the kit's layout (housekit.CACHE_PARTS reads it through the catalog)


def cluster(P, UV, T, TM, cell):
    """A coarser copy: vertices snapped to the mean of their cell, triangles that collapse dropped. Each surviving
    triangle keeps its own corners' texture coordinates (vertices unshared): (positions, uvs, tris, tri materials)."""
    key = np.floor(P / cell).astype(np.int64)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    sums = np.zeros((inv.max() + 1, 3))
    np.add.at(sums, inv, P)
    cnt = np.bincount(inv).astype(np.float64)[:, None]
    rep = sums / cnt
    c = inv[T]
    keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
    T2, TM2 = T[keep], TM[keep]
    P2 = rep[inv[T2.ravel()]]
    UV2 = UV[T2.ravel()]
    tris = np.arange(len(P2)).reshape(-1, 3)
    return P2, UV2, tris, TM2


def to_mesh(P, UV, T, TM, mats):
    """A write_dae Mesh: one entry per vertex, flat normals per triangle where vertices are unshared."""
    m = Mesh()
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    fn = np.cross(b - a, c - a)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, T[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    m.p, m.n, m.uv = [tuple(p) for p in P], [tuple(n) for n in vn], [tuple(u) for u in UV]
    for i, name in enumerate(mats):
        sel = T[TM == i]
        if len(sel):
            m.tri[name] = [tuple(int(x) for x in t) for t in sel]
    return m


def texture(data, has_alpha):
    """RGB(A) uint8 of a texture's bytes, its longer side at most TEX_MAX (sides kept powers of two)."""
    im = Image.open(io.BytesIO(data))
    im = im.convert("RGBA" if has_alpha else "RGB")
    w, h = im.size
    f = min(1.0, TEX_MAX / max(w, h))
    p2 = lambda v: 1 << max(2, int(round(math.log2(max(4, v)))))
    size = (p2(w * f), p2(h * f))
    if size != (w, h):
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im, np.uint8)


def footprint(P):
    """(x0, y0, x1, y1) of the ground outline: the vertices within BASE_M of the lowest one."""
    low = P[P[:, 2] <= P[:, 2].min() + BASE_M]
    return float(low[:, 0].min()), float(low[:, 1].min()), float(low[:, 0].max()), float(low[:, 1].max())


def load(name, entry, src):
    """A model as the kit draws it: (positions, uvs, tris, tri materials, textures) in metres, its street front towards
    -Y, the middle of its ground outline at the origin, its lowest point at z 0."""
    glb = (Path(src) / entry["file"]).read_bytes()
    P, UV, T, _N, tex, TM = threedmr.gltf_mesh(glb, name)
    P = np.asarray(P, np.float64) * float(entry.get("unit", 1.0))      # (a model drawn in cm: unit 0.01)
    x, y = P[:, 0].copy(), P[:, 1].copy()
    front = entry.get("front", "-y")    # the side its street front faces in the file, turned to -Y here
    if front == "+x":
        P[:, 0], P[:, 1] = y, -x
    elif front == "-x":
        P[:, 0], P[:, 1] = -y, x
    elif front == "+y":
        P[:, 0], P[:, 1] = -x, -y
    elif front != "-y":
        raise ValueError(f"{name}: front {front!r}")
    x0, y0, x1, y1 = footprint(P)
    P = P - [(x0 + x1) / 2, (y0 + y1) / 2, P[:, 2].min()]
    return P, np.asarray(UV, np.float64), np.asarray(T, np.int64), np.asarray(TM, np.int64), tex


def bake(name, entry, src):
    P, UV, T, TM, tex = load(name, entry, src)
    mats, materials, written = [], {}, {}
    for k, (data, _ext, factor, has_alpha, cutoff, double_sided) in enumerate(tex):
        mname = f"bne_hk_{name}_{k}"
        mats.append(mname)
        stage = {"roughnessFactor": 0.9, "metallicFactor": 0.0}
        if data:
            fname = written.get((data, has_alpha))      # (one file for slots sharing an image)
            if fname is None:
                fname = written[(data, has_alpha)] = f"bne_hk_{name}_{len(written)}.dds"
                (OUT / fname).write_bytes(bc7.dds(texture(data, has_alpha)))
            stage["baseColorMap"] = f"{VFS}/{fname}"
        if factor:
            stage["baseColorFactor"] = [*factor, 1.0]
        mat = {"name": mname, "mapTo": mname, "class": "Material", "version": 1.5, "Stages": [stage],
               "persistentId": str(uuid.uuid5(uuid.NAMESPACE_URL, "beamng-earth:house-kit:" + mname)),
               "doubleSided": bool(has_alpha and double_sided)}
        if has_alpha and data:
            mat["alphaTest"] = True
            mat["alphaRef"] = int(round(255 * (cutoff if cutoff is not None else 0.5)))
        materials[mname] = mat
    lods, tris = [], []
    for size, cell in LODS:
        if cell is None:
            lp, luv, lt, ltm = P, UV, T, TM
        else:
            lp, luv, lt, ltm = cluster(P, UV, T, TM, cell)
        lods.append((size, to_mesh(lp, luv, lt, ltm, mats)))
        tris.append(int(len(lt)))
    write_dae(OUT / f"bne_hk_{name}.dae", f"bne_hk_{name}", lods, Mesh())
    fx0, fy0, fx1, fy1 = footprint(P)
    rec = {
        "group": "hk_" + name, "kind": entry["kind"], "roof": entry["roof"],
        "width": round(fx1 - fx0, 3), "depth": round(fy1 - fy0, 3), "height": round(float(P[:, 2].max()), 3),
        "sides": entry["sides"], "classes": sorted(entry["classes"]), "regions": sorted(entry["regions"]),
        "box": entry.get("box"), "tris": tris,
    }
    return rec, materials


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, type=Path, help="folder of the source .glb files")
    args = ap.parse_args(argv)
    src = json.loads(SOURCES.read_text(encoding="utf-8"))["models"]
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("bne_hk_*"):
        old.unlink()
    catalog, materials = {}, {}
    for name in sorted(src):
        rec, mats = bake(name, src[name], args.src)
        catalog[name] = rec
        materials.update(mats)
        print(f"{name:28s} {rec['width']:6.2f} x {rec['depth']:6.2f} x {rec['height']:6.2f} m  tris {rec['tris']}")
    (OUT / "main.materials.json").write_text(json.dumps(materials, indent=2, sort_keys=True) + "\n")
    lua = ["-- Generated by tools/build_house_kit.py; edit the builder.",
           "-- group = { shape, height (m), show distance (m), no collision }", "return {"]
    for name, rec in sorted(catalog.items()):
        lua.append(f"  {rec['group']} = {{ '{VFS}/bne_hk_{name}', {rec['height']}, {SHOW_M}, true }},")
    lua.append("}\n")
    LUA.write_text("\n".join(lua))
    py = ['"""Generated by tools/build_house_kit.py from tools/house_kit_sources.json; edit those, not this file."""',
          f"FORMAT = {FORMAT}", "MODELS = " + json.dumps(catalog, indent=4, sort_keys=True)
          .replace("null", "None").replace("true", "True").replace("false", "False"), ""]
    CATALOG.write_text("\n".join(py))
    lic = {"CC-BY-4.0": "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
           "CC0-1.0": "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)"}
    md = ["# House kit: model credits", "", "Generated by `tools/build_house_kit.py` from `tools/house_kit_sources.json`.",
          "Each model was converted (recentred, its textures re-encoded as DDS, coarser detail levels added); none",
          "is endorsed by its author. Licence checked on each model's own page.", "",
          "| Model | Author | Licence | Source | Used as |", "|---|---|---|---|---|"]
    for name in sorted(src):
        e = src[name]
        md.append(f"| {e['title']} | {e['author']} | {lic.get(e['license'], e['license'])} | [{e['url']}]({e['url']}) "
                  f"| {e['kind']}, `hk_{name}` |")
    CREDITS.write_text("\n".join(md) + "\n")
    return catalog


if __name__ == "__main__":
    main()
