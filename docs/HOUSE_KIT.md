# House kit: realistic building models on real footprints

Ordinary buildings that fit a model from a small library of realistic, photo-textured models are drawn as that model
instead of the procedural building. Everything else is drawn exactly as before. Switch: `BNE_HOUSE_KIT` (on by
default in this fork; `off` restores the procedural buildings everywhere). `BNE_HOUSE_KIT_SHARE` (0–1, default 1) is
the share of fitting buildings that take a model, chosen by hash so it never changes between visits. Both are build
switches: changing one rebuilds the road tiles (their cache key holds every `BNE_*` variable).

## How it works

```
road tile (blockworker / earthd)
  tile_buildings()          footprints -> Specs (buildings.plan: heights, LoD2 roofs, classes)    unchanged
  house_kit_rows()          housekit.place: which Specs fit a model -> Forest rows, spec.kit set     NEW
  doors()                   only for buildings still drawn (drawn_items)                            changed
  road_tile()               drawn mesh of drawn_items; collision mesh + collider boxes of ALL items changed
far tiles (bldfar)          the procedural lite mesh of every building, hidden while the road
                            tile shows (also when every building of it is a model: bldNone)       unchanged
mod: trees.lua              rows of group hk_<model> -> Forest items (instanced shape, 3 LODs,
                            rank 0, cap 1000 m: drawn as long as the road tile is; rigid; no
                            collision of their own)                                               NEW groups
```

### Which building gets which model (`server/housekit.py`)

A building may take a model only if all of this holds; otherwise it stays procedural:

- **Ordinary building:** its class is in the model's allow list (empty class, house, residential, apartments, terrace,
  ...; never churches, garages, sheds, industry); it stands on the ground in one piece (no building parts stacked on
  it, no courtyard, no parking deck, no regional French model, no tunnel or road through it); its roof is the model's
  kind (pitched or flat; mapped LoD2 roofs in Germany decide this).
- **Region:** the tile's `buildings.region_style` is one of the model's regions, and its box (the Belgian models: the
  Benelux and the Rhineland, `[2.5, 49.4, 8.6, 53.6]`).
- **Shape:** the footprint fills at least 88 % of its oriented box, and one side of that box faces a road within 30 m.
  That side is the street front; the model's front (−Y) is turned to it.
- **Size, one uniform scale (0.88–1.12, never stretched one way):** front width within 7 %, depth within 15 % (at
  least 1.2 m), top (eaves plus roof) within 22 %.
- **Neighbours:** every model side is tagged `party` (a blank wall that must touch a neighbour), `facade` (windows:
  must stand free) or `gable` (a blank end wall: either). A terraced model never stands alone with blank walls showing.
- **Ground:** at most 0.6 m between the highest and the lowest ground under it (a model has no plinth). It stands at
  the middle of the two.

Among the models that fit, one is picked by hashing the building's seed (its position), among those within 0.15 of
the best fit's error, so it keeps its model on every visit and from any anchor, and a row of similar houses varies.

### What stays exactly as it was

Footprints and positions (the model is placed on the building's own box), Overture and LoD2 data, building parts
(buildings with parts are left procedural), tile streaming, the floating origin (rows are in the anchor frame like
every other prop), the far field, **collision** (the procedural building's collision mesh and collider box are kept for
modelled buildings too), roads, and every building no model fits.

## Performance design

- One shape per model, instanced by the Forest: N houses of the same model cost one mesh in memory.
- Three detail levels per model (the model, then vertex-clustered at 0.75 m and 2.5 m): the farthest is 26–570
  triangles. The engine picks them by on-screen size.
- Textures: one BC7 sRGB DDS per model, 1024 px at most, with mipmaps (the whole kit of 22 models is about 15 MB on disk).
- Models are shown only while their road tile is loaded (within about 640–960 m); beyond that, the far tiles' existing
  lite procedural buildings take over. No model is ever loaded for a building kilometres away.
- No per-frame work is added: rows are made and removed by trees.lua's existing time-sliced Forest passes.
- Server cost: one oriented box and a few point tests per building, at tile build time only.

**Not measured yet:** frame time and memory in game, in a dense town. See "Not verified" below.

## Adding more models

1. Find a model with a licence that allows shipping it (CC0 or CC BY), and check the licence on the model's own
   page. Prefer low-poly, photo-textured building shells: no interiors, under about 5,000 triangles, one or two
   textures. Download its glTF binary (`.glb`).
2. Look at it from all four sides (`tools/build_house_kit.py` does not do this for you). The front must face −Y (all
   Sketchfab exports of Lost Gecko's models do; turn other models in Blender first). Note which sides are blank walls.
3. Add an entry to `tools/house_kit_sources.json`: the file name, title, author, licence, URL, `kind`, `sides`
   (L = −X, R = +X, B = +Y, each `party` / `facade` / `gable`), `roof`, `classes`, `regions` and an optional `box`.
4. Run `python tools/build_house_kit.py --src <folder with all the .glb files>`. It writes the shapes, textures,
   materials, `houseKitAssets.lua`, `server/housekit_catalog.py` and `docs/HOUSE_KIT_CREDITS.md`.
5. Run `python tools/run_tests.py test_housekit test_buildings`.

No server or mod code changes are needed for a new model.

## Not verified

- **Not tested in game.** The placement logic, orientation and fitting are covered by unit tests and offline renders
  of the real models placed by the real code. How the models look under BeamNG's lighting, the LOD switch distances,
  Forest draw cost in a dense town, and the material files loading correctly have not been checked in a running game.
- The procedural far tiles still draw every building as before, so a modelled building changes look when its road
  tile loads or drops (about 640–960 m out).
- Buildings that straddle a road-tile edge see only their own tile's neighbours: a terraced house at a tile edge may
  stay procedural.


## A local kit (your own models, never committed)

Models you may use yourself but not share (no licence, or one that forbids redistribution) go in a local kit: a
folder outside the repository's files, `local/house_kit/` in your copy (git-ignored), or any folder the environment
variable `BNE_HOUSE_KIT_LOCAL` names. It holds

- `housekit_local.json`: `{"format": 1, "models": {name: entry}}`, each entry the same fields as
  `server/housekit_catalog.py`'s (group, kind, roof, width, depth, height, sides, classes, regions, optional box);
- `mod/`: a BeamNG mod folder with the shapes and `lua/ge/extensions/beamngEarth/houseKitLocalAssets.lua` (the same
  table as `houseKitAssets.lua`), shapes under `/levels/beamng_earth/art/shapes/beamngEarth/house_kit/local/`.

The server adds the entries to the catalog (a group or name the repository already has is left out) and keys the road
tiles with the file's hash, so a changed kit rebuilds them. `install.py` (and so `start.py` / `run_server.bat`) links
`mod/` into the game as `mods/unpacked/bne_house_kit_local` (a junction on Windows): its files stay where you keep
them and are never copied. Remove the folder and the next start removes the link.

A local kit may also pin a model to one spot: `"placed": [{"model": name, "lat": ..., "lon": ..., "yaw": degrees,
"title": "..."}]` in `housekit_local.json` (yaw as trees.lua's rows: the model's front, -Y, turned onto
(sin yaw, -cos yaw); 0 faces south). The road tile that holds the spot draws it every time, on the lowest ground
under its footprint box; buildings and props under it (within 1 m of the box) are left out, and the matcher never
gives that building another model. A pinned model is usually solid (its own collision mesh; its Forest group without
the no-collision flag), since no procedural building is there to collide with. Give it no classes so the matcher
never offers it elsewhere.
