"""housekit: realistic models only on footprints they fit (never stretched, sides agreeing with the neighbours, the
front to the road), the same choice from any order and on every run, the procedural building kept where none fits
(and its collision always)."""
import math
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import buildings as bld  # noqa: E402
import housekit  # noqa: E402

NEUSS = (51.20, 6.69)           # a tile middle in the kit's region (europe_north, the Lower Rhine box)
OHIO = (40.0, -83.0)            # one outside it


def rect(x, y, w, d):
    return np.array([(x, y), (x + w, y), (x + w, y + d), (x, y + d)], np.float64)


def spec(ring, height=9.0, roof="gabled", cls="", seed=None, **kw):
    s = bld.Spec(ring=ring, height=height, roof=roof, cls=cls, floors=3, floor_h=3.0,
                 seed=seed if seed is not None else (round(float(ring[:, 0].mean()), 2), round(float(ring[:, 1].mean()), 2)),
                 **kw)
    return s


# a street along y = 0 (local frame = anchor frame: x0 = y0 = 0), 3 m half width; the houses' fronts 4 m behind its edge
STREET = [(np.array([[-50.0, 0.0], [150.0, 0.0]]), 3.0)]
FRONT_Y = 7.0


def row(n, width=8.0, depth=10.2, height=9.0, gap=0.0, x=0.0):
    """n houses side by side along the street, fronts on y = FRONT_Y, going back +y."""
    return [(spec(rect(x + k * (width + gap), FRONT_Y, width, depth), height=height), 30.0, 30.2) for k in range(n)]


def place(items, latlon=NEUSS, models=None):
    return housekit.place(items, STREET, 0.0, 0.0, latlon[0], latlon[1], models=models)


class Fit(unittest.TestCase):
    def setUp(self):
        for s, _a, _b in getattr(self, "_items", ()):
            s.kit = None

    def test_terrace_middle_takes_a_party_wall_model(self):
        items = row(5)
        rows, keep = place(items)
        groups = {r[0] for r in rows}
        self.assertTrue(rows, "a row of 8 m Belgian-sized houses should take models")
        mids = [it[0].kit for it in items[1:4]]
        self.assertTrue(all(mids), mids)
        # party-walled models only where both sides touch a neighbour
        for (s, _a, _b) in (items[0], items[-1]):
            self.assertNotEqual(s.kit, "hk_mons_house_1")
        self.assertLessEqual(groups, {m["group"] for m in housekit.MODELS.values()})
        self.assertEqual(len(rows) + len(keep), len(items))

    def test_never_stretched(self):
        rows, _ = place(row(6))
        for r in rows:
            s, h = r[5], r[6]
            self.assertGreaterEqual(s, housekit.SCALE[0])
            self.assertLessEqual(s, housekit.SCALE[1])
            model = next(m for m in housekit.MODELS.values() if m["group"] == r[0])
            self.assertAlmostEqual(h / model["height"], s, places=3)     # (trees.lua: scale = height / catalogue's)

    def test_size_mismatch_falls_back(self):
        rows, keep = place(row(4, width=14.5, depth=30.0))      # nothing in the kit is this wide and deep
        self.assertEqual(rows, [])
        self.assertEqual(len(keep), 4)
        self.assertFalse(any(s.kit for s, _a, _b in keep))

    def test_odd_shape_falls_back(self):
        L = np.array([(0, FRONT_Y), (10, FRONT_Y), (10, FRONT_Y + 4), (4, FRONT_Y + 4), (4, FRONT_Y + 10),
                      (0, FRONT_Y + 10)], np.float64)
        rows, keep = place([(spec(L), 30.0, 30.0)])
        self.assertEqual(rows, [])
        self.assertEqual(len(keep), 1)

    def test_detached_house_gets_no_party_wall(self):
        rows, _keep = place([(spec(rect(20, FRONT_Y, 8.0, 10.2)), 30.0, 30.0)])
        for r in rows:
            self.assertNotIn(r[0], ("hk_mons_house_1", "hk_nivelles_corner_house_2", "hk_mons_shop_2"))

    def test_flat_roof_only_flat_models(self):
        items = [(spec(rect(0, FRONT_Y, 24.0, 16.0), height=21.0, roof="flat", cls="apartments"), 30.0, 30.0)]
        rows, _ = place(items)
        self.assertEqual([r[0] for r in rows], ["hk_modern_midrise_flats"])
        items = [(spec(rect(0, FRONT_Y, 24.0, 16.0), height=17.0, roof="gabled", cls="apartments"), 30.0, 30.0)]
        rows, _ = place(items)
        self.assertNotIn("hk_modern_midrise_flats", [r[0] for r in rows])

    def test_front_faces_the_road(self):
        rows, _ = place(row(5))
        self.assertTrue(rows)
        for r in rows:
            th = math.radians(r[4])
            front = (math.sin(th), -math.cos(th))      # the model's -Y after trees.lua's yaw
            self.assertAlmostEqual(front[0], 0.0, places=6)
            self.assertAlmostEqual(front[1], -1.0, places=6)    # towards the street at y = 0
            model = next(m for m in housekit.MODELS.values() if m["group"] == r[0])
            # its front face on the building's front line
            self.assertAlmostEqual(r[2] - model["depth"] * r[5] / 2, FRONT_Y, places=1)

    def test_rotated_street(self):
        ang = math.radians(37.0)
        R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        items = [(spec(rect(k * 8.0, FRONT_Y, 8.0, 10.2) @ R.T), 30.0, 30.0) for k in range(5)]
        street = [(STREET[0][0] @ R.T, 3.0)]
        rows, _ = housekit.place(items, street, 0.0, 0.0, *NEUSS)
        self.assertTrue(rows)
        n = R @ np.array([0.0, -1.0])
        for r in rows:
            th = math.radians(r[4])
            self.assertAlmostEqual(math.sin(th), n[0], places=5)
            self.assertAlmostEqual(-math.cos(th), n[1], places=5)

    def test_deterministic_and_order_free(self):
        a = row(7)
        b = row(7)
        ra, _ = place(a)
        rb, _ = place(list(reversed(b)))
        self.assertEqual(sorted(map(tuple, ra)), sorted(map(tuple, rb)))
        rc, _ = place(row(7))
        self.assertEqual(ra, rc)

    def test_neighbours_vary(self):
        rows, _ = place(row(30, height=9.0))
        self.assertGreater(len({r[0] for r in rows}), 1, "a long row should not be one model repeated")

    def test_slope_falls_back(self):
        items = [(s, 30.0, 31.5) for s, _a, _b in row(3)]
        rows, _ = place(items)
        self.assertEqual(rows, [])

    def test_outside_region_and_switch(self):
        rows, _ = place(row(5), latlon=OHIO)
        self.assertEqual(rows, [])
        with mock.patch.object(housekit, "ON", False):
            rows, keep = place(row(5))
        self.assertEqual(rows, [])
        self.assertEqual(len(keep), 5)

    def test_no_road_no_model(self):
        rows, _ = housekit.place(row(5), [], 0.0, 0.0, *NEUSS)
        self.assertEqual(rows, [])

    def test_excluded_buildings(self):
        for kw in ({"fr_house": True}, {"min_h": 3.0}, {"deck": True}, {"steeple": True}):
            items = row(5)
            for s, _a, _b in items:
                for k, v in kw.items():
                    setattr(s, k, v)
            rows, _ = place(items)
            self.assertEqual(rows, [], kw)

    def test_class_allow_list(self):
        items = row(5)
        for s, _a, _b in items:
            s.cls = "church"
        rows, _ = place(items)
        self.assertEqual(rows, [])

    def test_share(self):
        with mock.patch.object(housekit, "SHARE", 0.0):
            rows, _ = place(row(8))
        self.assertEqual(rows, [])


class Tile(unittest.TestCase):
    def test_marked_buildings_leave_the_drawn_mesh_not_the_collision(self):
        items = row(5)
        rows = []
        with mock.patch("roads.TILE", 256.0):
            frame = mock.Mock()
            frame.enu_to_geodetic.return_value = (NEUSS[0], NEUSS[1], 0.0)
            rows = bld.house_kit_rows(frame, items, STREET, 0.0, 0.0)
        self.assertTrue(rows)
        drawn = bld.drawn_items(items)
        self.assertEqual(len(drawn), len(items) - len(rows))
        col_all = bld.collision_mesh(items)
        col_drawn = bld.collision_mesh(drawn) if drawn else None
        n_all = len(col_all[1]) if col_all is not None else 0
        n_drawn = len(col_drawn[1]) if col_drawn is not None else 0
        self.assertGreater(n_all, n_drawn)      # road_tile passes every item to collision_mesh: all still collide

    def test_off_marks_nothing(self):
        items = row(5)
        with mock.patch.object(housekit, "ON", False):
            rows = bld.house_kit_rows(mock.Mock(), items, STREET, 0.0, 0.0)
        self.assertEqual(rows, [])
        self.assertEqual(bld.drawn_items(items), items)


class Catalog(unittest.TestCase):
    def test_models_and_assets_agree(self):
        root = Path(__file__).resolve().parents[2]
        lua = (root / "mod/beamng_earth/lua/ge/extensions/beamngEarth/houseKitAssets.lua").read_text()
        kit = root / "mod/beamng_earth/levels/beamng_earth/art/shapes/beamngEarth/house_kit"
        for name, m in housekit.housekit_catalog.MODELS.items():     # (the repository's; a local kit's are not here)
            self.assertIn(m["group"] + " = ", lua)
            self.assertTrue((kit / f"bne_hk_{name}.dae").is_file(), name)
            for side in ("L", "R", "B"):
                self.assertIn(m["sides"][side], ("party", "facade", "gable"))
            self.assertGreater(m["width"], 3.0)
            for dim in ("width", "depth", "height"):     # (metres: a model in cm needs its unit in the sources)
                self.assertLess(m[dim], 60.0, (name, dim))
            self.assertLess(max(m["tris"]), 5000)       # (a polygon budget per model)



class LocalKit(unittest.TestCase):
    """A local kit's catalog (housekit.load_local): read when there and well formed, ignored otherwise."""

    ENTRY = {"group": "hkl_test", "kind": "house", "roof": "pitched", "width": 10.0, "depth": 9.0, "height": 8.0,
             "sides": {"L": "facade", "R": "facade", "B": "facade"}, "classes": ["", "house"],
             "regions": ["europe_north"]}

    def write(self, doc):
        import json
        import tempfile
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        Path(d.name, "housekit_local.json").write_text(json.dumps(doc) if not isinstance(doc, str) else doc)
        return d.name

    def test_reads_models_and_hashes_the_file(self):
        folder = self.write({"format": 1, "models": {"hkl_test": self.ENTRY}})
        models, h = housekit.load_local(folder)
        self.assertEqual(list(models), ["hkl_test"])
        self.assertEqual(len(h), 16)
        folder2 = self.write({"format": 1, "models": {"hkl_test": dict(self.ENTRY, height=9.0)}})
        self.assertNotEqual(housekit.load_local(folder2)[1], h)      # (a changed kit: another road tile key)

    def test_none_bad_or_clashing_is_ignored(self):
        import tempfile
        with tempfile.TemporaryDirectory() as empty:
            self.assertEqual(housekit.load_local(empty), ({}, None))
        with mock.patch("sys.stderr"):
            self.assertEqual(housekit.load_local(self.write("{not json")), ({}, None))
            self.assertEqual(housekit.load_local(self.write({"format": 99, "models": {}})), ({}, None))
        repo_name, repo = next(iter(housekit.housekit_catalog.MODELS.items()))
        bad = {"format": 1, "models": {
            "clash": dict(self.ENTRY, group=repo["group"]),      # a group the mod already has
            repo_name: dict(self.ENTRY, group="hkl_other"),       # a name the catalog already has
            "missing": {k: v for k, v in self.ENTRY.items() if k != "sides"},
            "flat0": dict(self.ENTRY, group="hkl_zero", height=0),
            "ok": self.ENTRY}}
        self.assertEqual(list(housekit.load_local(self.write(bad))[0]), ["ok"])

    def test_folder_from_environment(self):
        with mock.patch.dict(os.environ, {"BNE_HOUSE_KIT_LOCAL": "/somewhere/kit"}):
            self.assertEqual(housekit.local_dir(), Path("/somewhere/kit"))
        with mock.patch.dict(os.environ, {"BNE_HOUSE_KIT_LOCAL": ""}):
            self.assertEqual(housekit.local_dir().parts[-2:], ("local", "house_kit"))



class Placed(unittest.TestCase):
    """housekit.placed_rows: a local kit's pinned model, drawn at its spot in the road tile that holds it, every time."""

    MODEL = {"group": "hkl_home", "width": 17.0, "depth": 11.0, "height": 7.5}

    class Frame:            # (1 degree = 100 km both ways: enough for the test)
        def geodetic_to_enu(self, lat, lon, h):
            return (lon - 6.0) * 1e5, (lat - 51.0) * 1e5, h

    def placed(self, yaw=310.9):
        return [{"model": "home", "lat": 51.0001, "lon": 6.0002, "yaw": yaw, "title": ""}]     # x 20, y 10

    def test_row_in_its_tile_only(self):
        ground = lambda xy: np.full(len(xy), 3.0) + np.asarray(xy)[:, 0] * 0.01
        props = []
        rows = housekit.placed_rows(self.Frame(), ground, [], props, 0.0, 0.0, 256.0, self.placed(), {"home": self.MODEL})
        self.assertEqual(len(rows), 1)
        g, x, y, z, yaw, scale, h, rank = rows[0]
        self.assertEqual((g, x, y, yaw, scale, h, rank), ("hkl_home", 20.0, 10.0, 310.9, 1.0, 7.5, 0.0))
        self.assertLess(z, 3.2)                         # (the lowest corner's ground: never floating)
        self.assertEqual(housekit.placed_rows(self.Frame(), ground, [], [], 256.0, 0.0, 256.0, self.placed(),
                                              {"home": self.MODEL}), [])

    def test_clears_what_is_under_it(self):
        under = mock.Mock(kit=None, ring=np.array([[18.0, 8.0], [22.0, 8.0], [22.0, 12.0], [18.0, 12.0]]))
        away = mock.Mock(kit=None, ring=np.array([[80.0, 80.0], [84.0, 80.0], [84.0, 84.0], [80.0, 84.0]]))
        props = [["street_tree", 21.0, 11.0, 0, 0, 1, 5, 0], ["street_tree", 60.0, 60.0, 0, 0, 1, 5, 0]]
        housekit.placed_rows(self.Frame(), lambda xy: np.zeros(len(xy)), [(under, 0, 0), (away, 0, 0)], props,
                             0.0, 0.0, 256.0, self.placed(), {"home": self.MODEL})
        self.assertEqual(under.kit, "hkl_home")
        self.assertIsNone(away.kit)
        self.assertEqual([r[1] for r in props], [60.0])

    def test_box_turns_with_yaw(self):
        box = housekit._placed_box(self.MODEL, 0.0, 0.0, 90.0)     # facing east: its front (-Y) onto +X
        np.testing.assert_allclose(np.abs(box).max(0), [5.5, 8.5], atol=1e-9)
        front = housekit._placed_box(self.MODEL, 0.0, 0.0, 90.0)[:2].mean(0)     # (corners 0, 1: the front's)
        self.assertGreater(front[0], 5.0)

    def test_placed_read_from_local_kit(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            Path(d, "housekit_local.json").write_text(json.dumps({"format": 1, "models": {"home": dict(
                LocalKit.ENTRY, group="hkl_home", classes=[])}, "placed": [
                {"model": "home", "lat": 51.14, "lon": 6.75, "yaw": 370}, {"model": "nope", "lat": 1, "lon": 2, "yaw": 0}]}))
            models, _h, placed = housekit._read_local(d)
        self.assertEqual([p["model"] for p in placed], ["home"])
        self.assertAlmostEqual(placed[0]["yaw"], 10.0)

    def test_matcher_skips_a_placed_building(self):
        items = row(3)
        items[0][0].kit = "hkl_home"
        rows, keep = place(items)
        self.assertNotIn(items[0], keep)
        self.assertEqual(items[0][0].kit, "hkl_home")


if __name__ == "__main__":
    unittest.main()
