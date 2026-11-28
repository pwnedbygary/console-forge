#!/usr/bin/env python3
"""Render 4 preview PNGs of a GLB with Cycles (headless, CPU)."""

import argparse, math, os, sys  # noqa: E401
import bpy, numpy as np  # noqa: E401


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(description="GLB -> 4 preview PNGs")
    p.add_argument("--glb", required=True)
    p.add_argument("--preview-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--res", type=int, default=640)
    return p.parse_args(argv)


def world_bbox():
    """Combined world-space bbox over all imported MESH objects."""
    mins, maxs = [], []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        co = np.array([obj.matrix_world @ v.co for v in obj.data.vertices], dtype=float)
        if co.size:
            mins.append(co.min(axis=0))
            maxs.append(co.max(axis=0))
    if not mins:
        raise RuntimeError("no mesh objects imported")
    bbox_min, bbox_max = np.min(mins, axis=0), np.max(maxs, axis=0)
    bbox_size = bbox_max - bbox_min
    bbox_center = (bbox_min + bbox_max) / 2.0
    radius = max(0.5 * float(np.linalg.norm(bbox_size)), 1e-4)
    return bbox_min, bbox_max, bbox_size, bbox_center, radius


def track_to(obj, target):
    c = obj.constraints.new("TRACK_TO")
    c.target, c.track_axis, c.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # Import as-is: keep the GLB's own materials/textures untouched.
    bpy.ops.import_scene.gltf(filepath=args.glb)
    _, _, _, center, radius = world_bbox()

    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = args.samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x = sc.render.resolution_y = args.res
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Filmic"
    sc.view_settings.look = "Medium Contrast"

    world = bpy.data.worlds.new("PreviewWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.04, 0.045, 0.06, 1.0)
    bg.inputs["Strength"].default_value = 0.8

    aim = bpy.data.objects.new("Aim", None)
    bpy.context.collection.objects.link(aim)
    aim.location = center

    base_energy = 25.0 * (radius / 0.18) ** 2
    off = 2.2 * radius
    for name, loc, mult in (("Key", (off, -off, 0.9 * off), 1.0),
                            ("Fill", (-off, -0.6 * off, 0.3 * off), 0.3),
                            ("Rim", (0.4 * off, off, 0.8 * off), 0.5)):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.size = base_energy * mult, 2.2 * radius
        lamp = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(lamp)
        lamp.location = center + np.array(loc)
        track_to(lamp, aim)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 55.0
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    track_to(cam, aim)
    sc.camera = cam
    dist = max(radius / math.tan(math.radians(20.0)) * 1.45, 0.1)

    os.makedirs(args.preview_dir, exist_ok=True)
    for tag, elev, azim in (("front_34", 22, 28), ("rear_34", 22, 152),
                            ("side", 5, -90), ("top", 84, 0)):
        e, a = math.radians(elev), math.radians(azim)
        cam.location = center + np.array([dist * math.cos(e) * math.sin(a),
                                         -dist * math.cos(e) * math.cos(a),
                                         dist * math.sin(e)])
        sc.render.filepath = os.path.join(args.preview_dir, "{}_{}.png".format(args.name, tag))
        bpy.ops.render.render(write_still=True)
        print("wrote", sc.render.filepath)


if __name__ == "__main__":
    main()
