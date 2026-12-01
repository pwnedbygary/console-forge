"""Headless Blender "finalize console" for the 3D-print/preview pipeline.

Takes a raw generated GLB plus orthographic reference photos and produces a
single clean, watertight, texture-budgeted GLB with a baked PBR material,
four studio preview renders and a metrics JSON.

Run with:

    blender --background --python blender_finalize_console.py -- \
        --raw-glb raw.glb --front front.png --back back.png \
        --left left.png --top top.png [--right right.png] \
        --out-glb out/model.glb --preview-dir out/preview \
        --name widget --target-width 0.34 \
        [--center-mode bottom|center] [--rot-xyz 0,0,0] \
        [--left-front-edge left|right] [--target-tris 9000] [--tex-size 512] \
        [--normal-map out/normal.png] [--sharp-angle 35]

Only Blender built-ins (``bpy``, ``bmesh``, ``mathutils``, ``numpy``) plus the
sibling :mod:`blender_proj_bake` helper module are used.
"""

import argparse
import json
import math
import os
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Euler

# Make the sibling helper module importable when Blender runs this script from
# an arbitrary working directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from blender_proj_bake import build_projection_material, bake_and_assign_pbr  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PREVIEW_RES = 640
RENDER_SAMPLES = 48
WORLD_COLOR = (0.04, 0.045, 0.06, 1.0)   # neutral dark slate
WORLD_STRENGTH = 0.8
CAMERA_LENS = 55.0
LIGHT_REF_RADIUS = 0.18                  # radius the base energy was tuned at
LIGHT_BASE_ENERGY = 25.0                 # ~25 W softbox at ~0.6 m
VIEW_FOV_DEG = 20.0                      # half-angle used to frame the object

# name -> (elevation_deg, azimuth_deg); azimuth 0 = front (-Y), +90 = right (+X)
VIEWS = (
    ("front_34", 22.0, 28.0),
    ("rear_34", 22.0, 152.0),
    ("side", 5.0, -90.0),
    ("top", 84.0, 0.0),
)


def log(msg):
    print("[finalize] %s" % msg, flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    """Parse the arguments that follow Blender's ``--`` separator."""
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    p = argparse.ArgumentParser(
        prog="blender_finalize_console.py",
        description="Clean, texture, export and preview a generated GLB.",
    )
    p.add_argument("--raw-glb", required=True, help="input raw .glb path")
    p.add_argument("--front", required=True, help="front reference PNG")
    p.add_argument("--back", required=True, help="back reference PNG")
    p.add_argument("--left", required=True, help="left reference PNG")
    p.add_argument("--top", required=True, help="top reference PNG")
    p.add_argument("--right", default=None, help="optional right reference PNG")
    p.add_argument("--out-glb", required=True, help="output .glb path")
    p.add_argument("--preview-dir", required=True, help="preview/metrics output dir")
    p.add_argument("--name", required=True, help="asset name (file prefix)")
    p.add_argument("--target-width", required=True, type=float,
                   help="final X extent in metres")
    p.add_argument("--center-mode", choices=("bottom", "center"), default="bottom",
                   help="'bottom' puts minZ at 0, 'center' centres Z on 0")
    p.add_argument("--rot-xyz", default="0,0,0",
                   help="Euler XYZ rotation in degrees, 'rx,ry,rz'")
    p.add_argument("--left-front-edge", choices=("left", "right"), default="left",
                   help="which vertical edge of the side refs faces the front")
    p.add_argument("--target-tris", type=int, default=9000, help="triangle budget")
    p.add_argument("--tex-size", type=int, default=512, help="baked texture size")
    p.add_argument("--normal-map", default="",
                   help="optional path to write a baked tangent normal map PNG")
    p.add_argument("--sharp-angle", type=float, default=35.0,
                   help="Edge Split angle threshold in degrees")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def read_coords(me):
    """Return a ``(n, 3)`` float64 view of the vertex coordinates."""
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def write_coords(me, co):
    """Write back a ``(n, 3)`` coordinate array and refresh the depsgraph."""
    me.vertices.foreach_set("co", np.ascontiguousarray(co, dtype=np.float64).reshape(-1))
    me.update()
    bpy.context.view_layer.update()


def count_tris(me):
    """Triangle count of a mesh (ngons count as ``n - 2`` triangles)."""
    return int(sum(len(p.vertices) - 2 for p in me.polygons))


def mesh_defects(me):
    """Return ``(boundary_edges, non_manifold_edges)`` for ``me``."""
    bm = bmesh.new()
    bm.from_mesh(me)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    bm.free()
    return boundary, non_manifold


def isolate_largest_component(obj):
    """Drop floaters: keep only the largest connected component of ``obj``."""
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")

    parts = [o for o in bpy.context.view_layer.objects if o.type == "MESH"]
    if not parts:
        raise SystemExit("finalize: mesh vanished during loose separation")

    kept = max(parts, key=lambda o: len(o.data.polygons))
    for o in parts:
        if o is kept:
            continue
        bpy.data.objects.remove(o, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    kept.select_set(True)
    bpy.context.view_layer.objects.active = kept
    log("components kept=%s polys=%d dropped=%d"
        % (kept.name, len(kept.data.polygons), len(parts) - 1))
    return kept


def clean_and_triangulate(obj, target_tris):
    """Watertight the mesh, respect the triangle budget, triangulate, shade."""
    boundary, non_manifold = mesh_defects(obj.data)
    log("defects boundary=%d non_manifold=%d" % (boundary, non_manifold))

    if boundary > 0 or non_manifold > 0:
        obj.data.remesh_voxel_size = float(_BBOX_SIZE_CACHE[0].max()) / 240.0
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        try:
            bpy.ops.object.voxel_remesh(use_smooth_shade=False)
        except TypeError:      # operator signature differs across releases
            bpy.ops.object.voxel_remesh()
        boundary, non_manifold = mesh_defects(obj.data)
        log("voxel_remesh voxel_size=%.6f -> boundary=%d non_manifold=%d polys=%d"
            % (obj.data.remesh_voxel_size, boundary, non_manifold,
               len(obj.data.polygons)))

    n_tris = count_tris(obj.data)
    if n_tris > target_tris:
        dec = obj.modifiers.new("Decimate", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = float(target_tris) / float(n_tris)
        dec.use_collapse_triangulate = True
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=dec.name)
        log("decimate %d -> %d tris" % (n_tris, count_tris(obj.data)))

    # Triangulate ngons, drop loose geometry, write the mesh back.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    ngons = [f for f in bm.faces if len(f.verts) > 3]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons)
    loose_edges = [e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    # Defensive: never ship an EdgeSplit modifier (smooth shading only).
    for mod in list(obj.modifiers):
        if mod.type == "EDGE_SPLIT":
            obj.modifiers.remove(mod)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    try:
        bpy.ops.object.shade_smooth()
    except RuntimeError as exc:
        log("shade_smooth unavailable (%s); setting polygon smooth flags" % exc)
        for poly in obj.data.polygons:
            poly.use_smooth = True

    boundary, non_manifold = mesh_defects(obj.data)
    verts = len(obj.data.vertices)
    tris = count_tris(obj.data)
    log("final mesh verts=%d tris=%d boundary=%d non_manifold=%d"
        % (verts, tris, boundary, non_manifold))
    return verts, tris, boundary, non_manifold


def ensure_uv(obj):
    """Guarantee the mesh owns a UV layer named ``UVMap``."""
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    else:
        obj.data.uv_layers.active = obj.data.uv_layers[0]


def smart_unwrap(obj):
    """Smart-UV-project the whole mesh (island margin keeps texels separate)."""
    ensure_uv(obj)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")
    log("smart_project done uv_layers=%d" % len(obj.data.uv_layers))


def apply_edge_split(obj, sharp_angle_deg):
    """Split hard edges so baked normals keep crisp corners under smooth shading."""
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    mod = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
    mod.use_edge_angle = True
    mod.split_angle = math.radians(float(sharp_angle_deg))
    bpy.ops.object.modifier_apply(modifier=mod.name)
    log("edge_split angle=%.2f deg verts=%d" % (sharp_angle_deg, len(obj.data.vertices)))


def bake_normal_map(obj, high_obj, out_png, size=1024):
    """Bake a tangent normal map from ``high_obj`` onto ``obj``'s UVs."""
    sc = bpy.context.scene
    prev_engine = sc.render.engine
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 16

    img = bpy.data.images.new("%s_Normal" % obj.name, size, size, alpha=False,
                              float_buffer=False)
    img.colorspace_settings.name = "Non-Color"

    slot = obj.material_slots[0] if obj.material_slots else None
    mat = slot.material if slot else None
    if mat is None:
        mat = bpy.data.materials.new("%s_NormalMat" % obj.name)
        mat.use_nodes = True
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    if not mat.use_nodes:
        mat.use_nodes = True

    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    node.select = True
    mat.node_tree.nodes.active = node

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    high_obj.select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    bpy.ops.object.bake(type="NORMAL", use_selected_to_active=True,
                        cage_extrusion=0.01, margin=8)

    out_png = os.path.abspath(out_png)
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    img.filepath_raw = out_png
    img.file_format = "PNG"
    img.save()
    mat.node_tree.nodes.remove(node)

    sc.render.engine = prev_engine
    log("normal map baked (%dx%d) -> %s" % (size, size, out_png))
    return out_png


# ---------------------------------------------------------------------------
# Studio preview rig
# ---------------------------------------------------------------------------

def set_world():
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = WORLD_COLOR
        bg.inputs[1].default_value = WORLD_STRENGTH
    return world


def add_aim(location):
    aim = bpy.data.objects.new("Aim", None)
    bpy.context.collection.objects.link(aim)
    aim.location = location
    return aim


def add_area_light(name, location, energy, size, target):
    data = bpy.data.lights.new(name, "AREA")
    data.energy = energy
    data.size = size
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    ob.location = location
    con = ob.constraints.new("TRACK_TO")
    con.target = target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    return ob


def add_camera(aim):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = CAMERA_LENS
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    con = cam.constraints.new("TRACK_TO")
    con.target = aim
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    return cam


def render_previews(obj, bbox_min, bbox_max, bbox_size, preview_dir, name):
    """Render the four studio views; returns the list of PNG paths written."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = RENDER_SAMPLES
    sc.cycles.use_denoising = True
    sc.render.resolution_x = PREVIEW_RES
    sc.render.resolution_y = PREVIEW_RES
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.view_settings.view_transform = "Filmic"
        sc.view_settings.look = "Medium Contrast"
    except TypeError as exc:
        log("view transform/look not available: %s" % exc)

    set_world()

    bbox_center = 0.5 * (bbox_min + bbox_max)
    radius = 0.5 * float(np.linalg.norm(bbox_size))
    # Frame the object: distance so the object subtends ~2*VIEW_FOV_DEG.
    dist = max(radius / math.tan(math.radians(VIEW_FOV_DEG)) * 1.45, 0.1)

    aim = add_aim(tuple(float(v) for v in bbox_center))

    # Energy scales with area^2 so the same exposure holds at 0.34 m and 0.21 m.
    # 25 W softbox at ~0.6 m (r = 0.18 m) is the calibration point; Fill/Rim keep
    # the 12/40 and 20/40 ratios of the original 3-point rig.
    base_energy = LIGHT_BASE_ENERGY * (radius / LIGHT_REF_RADIUS) ** 2
    size = 2.2 * radius
    key_e = base_energy
    fill_e = base_energy * (12.0 / 40.0)
    rim_e = base_energy * (20.0 / 40.0)
    log("studio radius=%.4f dist=%.4f size=%.4f energies key=%.3f fill=%.3f rim=%.3f"
        % (radius, dist, size, key_e, fill_e, rim_e))

    add_area_light("Key", (bbox_center[0] + 2.2 * radius,
                           bbox_center[1] - 2.0 * radius,
                           bbox_center[2] + 2.6 * radius), key_e, size, aim)
    add_area_light("Fill", (bbox_center[0] - 2.4 * radius,
                            bbox_center[1] - 1.6 * radius,
                            bbox_center[2] + 1.2 * radius), fill_e, size, aim)
    add_area_light("Rim", (bbox_center[0] - 0.6 * radius,
                           bbox_center[1] + 2.6 * radius,
                           bbox_center[2] + 2.0 * radius), rim_e, size, aim)

    cam = add_camera(aim)
    bpy.context.view_layer.update()

    # Keep the object selected/active so nothing else is treated as a subject.
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    written = []
    for view_name, elev, azim in VIEWS:
        e, a = math.radians(elev), math.radians(azim)
        cam.location = (
            bbox_center[0] + dist * math.cos(e) * math.sin(a),
            bbox_center[1] - dist * math.cos(e) * math.cos(a),
            bbox_center[2] + dist * math.sin(e),
        )
        bpy.context.view_layer.update()
        out_path = os.path.join(preview_dir, "%s_%s.png" % (name, view_name))
        sc.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        written.append(out_path)
        log("RENDERED %s" % out_path)
    return written


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

_BBOX_SIZE_CACHE = [np.array([1.0, 1.0, 1.0])]


def main():
    args = parse_args()

    raw_glb = os.path.abspath(args.raw_glb)
    out_glb = os.path.abspath(args.out_glb)
    preview_dir = os.path.abspath(args.preview_dir)
    name = args.name
    target_width = float(args.target_width)
    target_tris = int(args.target_tris)
    tex_size = int(args.tex_size)

    if not os.path.isfile(raw_glb):
        raise SystemExit("finalize: raw glb not found: %s" % raw_glb)

    refs = {
        "front": os.path.abspath(args.front),
        "back": os.path.abspath(args.back),
        "left": os.path.abspath(args.left),
        "top": os.path.abspath(args.top),
    }
    if args.right:
        refs["right"] = os.path.abspath(args.right)

    os.makedirs(preview_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_glb) or preview_dir, exist_ok=True)

    # -- 1. empty scene -----------------------------------------------------
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images,
                 bpy.data.lights, bpy.data.cameras):
        for block in list(coll):
            if block.users == 0:
                coll.remove(block)

    # -- 2. import + join + bake transform ---------------------------------
    bpy.ops.import_scene.gltf(filepath=raw_glb)
    meshes = [o for o in bpy.context.view_layer.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("finalize: no MESH objects imported from %s" % raw_glb)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    log("imported %s verts=%d polys=%d" % (obj.name, len(obj.data.vertices),
                                           len(obj.data.polygons)))

    obj.data.materials.clear()

    me = obj.data
    mw = np.array(obj.matrix_world, dtype=np.float64)
    co = read_coords(me)
    co = co @ mw[:3, :3].T + mw[:3, 3]
    me.vertices.foreach_set("co", np.ascontiguousarray(co).reshape(-1))
    no = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("normal", no)
    no = no.reshape(-1, 3) @ mw[:3, :3].T
    nrm = np.maximum(np.linalg.norm(no, axis=1, keepdims=True), 1e-12)
    me.vertices.foreach_set("normal", np.ascontiguousarray(no / nrm).reshape(-1))
    me.update()

    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    # -- 3. drop floaters ---------------------------------------------------
    obj = isolate_largest_component(obj)
    me = obj.data

    # -- 4. rotate / scale / centre ----------------------------------------
    try:
        rx, ry, rz = (float(v) for v in str(args.rot_xyz).split(","))
    except ValueError:
        raise SystemExit("finalize: --rot-xyz must be 'rx,ry,rz' degrees")

    if (rx, ry, rz) != (0.0, 0.0, 0.0):
        rot = np.array(Euler((math.radians(rx), math.radians(ry),
                              math.radians(rz)), "XYZ").to_matrix(),
                       dtype=np.float64)
        co = read_coords(me)
        co = co @ rot.T
        write_coords(me, co)
        log("rot-xyz applied rx=%.3f ry=%.3f rz=%.3f" % (rx, ry, rz))

    co = read_coords(me)
    span_x = float(co[:, 0].max() - co[:, 0].min())
    if span_x <= 1e-9:
        raise SystemExit("finalize: degenerate X extent")
    scale = target_width / span_x
    co = co * scale

    span = co.max(0) - co.min(0)
    shift = np.empty(3, dtype=np.float64)
    shift[0] = -0.5 * (co[:, 0].max() + co[:, 0].min())
    shift[1] = -0.5 * (co[:, 1].max() + co[:, 1].min())
    if args.center_mode == "center":
        shift[2] = -0.5 * (co[:, 2].max() + co[:, 2].min())
    else:                                   # 'bottom': sit on Z = 0
        shift[2] = -co[:, 2].min()
    co = co + shift
    write_coords(me, co)

    bbox_min = co.min(0)
    bbox_max = co.max(0)
    bbox_size = np.maximum(bbox_max - bbox_min, 1e-6)
    _BBOX_SIZE_CACHE[0] = bbox_size
    log("normalised scale=%.6f extents=%s min=%s"
        % (scale, np.round(bbox_size, 5).tolist(), np.round(bbox_min, 5).tolist()))

    # -- 5. manifold + triangle budget --------------------------------------
    # Keep an untouched high-poly copy as the selected-to-active bake source.
    high_obj = None
    if args.normal_map:
        high_obj = obj.copy()
        high_obj.data = obj.data.copy()
        bpy.context.collection.objects.link(high_obj)
        log("normal map: high-poly source '%s' tris=%d"
            % (high_obj.name, count_tris(high_obj.data)))

    verts, tris, boundary_edges, non_manifold = clean_and_triangulate(obj, target_tris)

    # Projection bounds must match the *final* geometry exactly.
    co = read_coords(me)
    bbox_min = co.min(0)
    bbox_max = co.max(0)
    bbox_size = np.maximum(bbox_max - bbox_min, 1e-6)
    _BBOX_SIZE_CACHE[0] = bbox_size
    log("projection bbox min=%s size=%s"
        % (np.round(bbox_min, 5).tolist(), np.round(bbox_size, 5).tolist()))

    # -- 6. UVs -------------------------------------------------------------
    smart_unwrap(obj)

    # Hard-angle splits keep crisp corners once the mesh is smooth-shaded.
    apply_edge_split(obj, args.sharp_angle)

    # -- 7. projection + PBR bake ------------------------------------------
    proj_mat, temp_imgs = build_projection_material(
        name, tuple(bbox_min.tolist()), tuple(bbox_size.tolist()),
        refs, args.left_front_edge)
    albedo_png = bake_and_assign_pbr(obj, proj_mat, temp_imgs, preview_dir,
                                     name, tex_size)
    log("albedo baked -> %s" % albedo_png)

    # -- 7b. normal map from the pre-decimation copy ------------------------
    normal_png = None
    if args.normal_map and high_obj is not None:
        normal_png = bake_normal_map(obj, high_obj, args.normal_map, size=1024)
        bpy.data.objects.remove(high_obj, do_unlink=True)
        high_obj = None
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        log("normal map source removed")
    elif high_obj is not None:
        bpy.data.objects.remove(high_obj, do_unlink=True)
        high_obj = None

    # -- 8. export GLB ------------------------------------------------------
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format="GLB",
        export_yup=True,
        export_materials="EXPORT",
        export_texcoords=True,
        export_normals=True,
        use_selection=False,
    )
    glb_bytes = os.path.getsize(out_glb)
    log("exported %s (%d bytes)" % (out_glb, glb_bytes))

    # -- 9. studio previews -------------------------------------------------
    render_previews(obj, bbox_min, bbox_max, bbox_size, preview_dir, name)

    # -- 10. metrics --------------------------------------------------------
    metrics = {
        "name": name,
        "verts": int(verts),
        "tris": int(tris),
        "boundary_edges": int(boundary_edges),
        "non_manifold": int(non_manifold),
        "glb_bytes": int(glb_bytes),
        "bbox_min": [float(v) for v in bbox_min],
        "bbox_max": [float(v) for v in bbox_max],
        "extents_m": [float(v) for v in bbox_size],
        "tex_size": int(tex_size),
        "albedo_png": os.path.abspath(albedo_png),
        "normal_png": (os.path.abspath(normal_png) if normal_png else None),
    }
    metrics_path = os.path.join(preview_dir, "%s_metrics.json" % name)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
        fh.write("\n")
    log("metrics -> %s" % metrics_path)
    print("FINALIZE_OK " + json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
