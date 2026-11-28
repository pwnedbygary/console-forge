"""Planar-projection reference baking helpers for Blender (Cycles, CPU).

Two public helpers:

* :func:`build_projection_material` builds a purely node-based "smart
  projection" emission material: object-space position is normalised into
  ``[0, 1]`` over the object bounding box and projected along the six axis
  directions. Each direction is weighted by ``max(0, +-N)^6`` so the branch
  whose axis best matches the shading normal wins, and the weighted colours
  are normalised by the summed weights.
* :func:`bake_and_assign_pbr` bakes that emission (``EMIT``) plus ambient
  occlusion (``AO``), multiplies AO into the albedo with numpy, saves a PNG,
  packs it and assigns a clean Principled BSDF material to the object.

Only Blender built-ins are used (``bpy``, ``numpy``, ``os``).
"""

import os

import bpy
import numpy as np

__all__ = ["build_projection_material", "bake_and_assign_pbr"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EPS = 1e-5            # avoids a divide-by-zero for normals on hard edges
_SHARPNESS = 6.0       # exponent of the directional weight falloff
_MIN_SIZE = 1e-6       # guards against a degenerate bounding box
_BOTTOM_RGB = (0.06, 0.06, 0.065, 1.0)   # fake ambient underside colour

# AO is blended as ``0.82 + 0.18 * ao`` so cavities darken but never go black.
_AO_KEEP = 0.82
_AO_RANGE = 0.18

# Principled BSDF defaults for the final PBR material.
_ROUGHNESS = 0.45
_METALLIC = 0.05
_SPECULAR = 0.35


# ---------------------------------------------------------------------------
# Small node-graph utilities
# ---------------------------------------------------------------------------

def _link_or_set(tree, socket, value):
    """Link ``value`` into ``socket`` when it is a socket, else set default."""
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, socket)
    elif value is not None:
        socket.default_value = value
    return socket


def _vec_math(tree, operation, a, b, loc=(0.0, 0.0)):
    """``ShaderNodeVectorMath`` wrapper (SUBTRACT / DIVIDE / SCALE / ADD)."""
    node = tree.nodes.new("ShaderNodeVectorMath")
    node.operation = operation
    node.location = loc
    _link_or_set(tree, node.inputs[0], a)
    _link_or_set(tree, node.inputs[1], b)
    return node


def _math(tree, operation, a, b, loc=(0.0, 0.0)):
    """``ShaderNodeMath`` wrapper (SUBTRACT / MULTIPLY / MAXIMUM / POWER / ADD)."""
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = operation
    node.location = loc
    _link_or_set(tree, node.inputs[0], a)
    _link_or_set(tree, node.inputs[1], b)
    return node


def _combine(tree, x, y, z, loc=(0.0, 0.0)):
    """``ShaderNodeCombineXYZ`` wrapper."""
    node = tree.nodes.new("ShaderNodeCombineXYZ")
    node.location = loc
    _link_or_set(tree, node.inputs["X"], x)
    _link_or_set(tree, node.inputs["Y"], y)
    _link_or_set(tree, node.inputs["Z"], z)
    return node


def _separate(tree, vector, loc=(0.0, 0.0)):
    """``ShaderNodeSeparateXYZ`` wrapper."""
    node = tree.nodes.new("ShaderNodeSeparateXYZ")
    node.location = loc
    _link_or_set(tree, node.inputs["Vector"], vector)
    return node


# ---------------------------------------------------------------------------
# 1. Projection material
# ---------------------------------------------------------------------------

def build_projection_material(name, bbox_min, bbox_size, refs, left_front_edge="left"):
    """Build a six-direction planar projection emission material.

    Parameters
    ----------
    name:
        Base name; the material is created as ``"<name>_ProjMat"``.
    bbox_min, bbox_size:
        Object-space bounding box corner and size used to normalise position.
    refs:
        Dict with ``'front'``, ``'back'``, ``'left'``, ``'top'`` and optional
        ``'right'``. Values may be ``bpy.types.Image`` datablocks or file
        paths. A missing/empty ``'right'`` falls back to ``refs['left']``.
    left_front_edge:
        ``'left'`` uses ``ny`` as the horizontal axis of the side views,
        anything else uses ``1 - ny``.

    Returns
    -------
    (material, loaded_images)
        The material and the list of image datablocks this function loaded
        from disk (so the caller can purge temporary reference images).
    """
    mat = bpy.data.materials.new(name="%s_ProjMat" % name)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()

    # -- output / emission -------------------------------------------------
    out_node = tree.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (3200, 0)
    emit_node = tree.nodes.new("ShaderNodeEmission")
    emit_node.location = (2950, 0)
    tree.links.new(emit_node.outputs["Emission"], out_node.inputs["Surface"])

    # -- geometry ----------------------------------------------------------
    geo = tree.nodes.new("ShaderNodeNewGeometry")
    geo.location = (-1600, 0)

    # (position - bbox_min) / bbox_size  ->  (nx, ny, nz) in [0, 1]
    sub = _vec_math(tree, "SUBTRACT", geo.outputs["Position"],
                    (float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])),
                    (-1350, 150))
    size = (max(float(bbox_size[0]), _MIN_SIZE),
            max(float(bbox_size[1]), _MIN_SIZE),
            max(float(bbox_size[2]), _MIN_SIZE))
    div = _vec_math(tree, "DIVIDE", sub.outputs["Vector"], size, (-1100, 150))
    sep_p = _separate(tree, div.outputs["Vector"], (-850, 150))
    nx, ny, nz = sep_p.outputs["X"], sep_p.outputs["Y"], sep_p.outputs["Z"]

    # normal -> (Nx, Ny, Nz)
    sep_n = _separate(tree, geo.outputs["Normal"], (-850, -250))
    n_x, n_y, n_z = sep_n.outputs["X"], sep_n.outputs["Y"], sep_n.outputs["Z"]

    # flipped texture coordinates
    inv_nx = _math(tree, "SUBTRACT", 1.0, nx, (-600, 300)).outputs["Value"]
    inv_ny = _math(tree, "SUBTRACT", 1.0, ny, (-600, 150)).outputs["Value"]

    # -- directional weight: max(0, +-N) ** 6 ------------------------------
    def dir_weight(val, negate=False):
        v = val
        if negate:
            v = _math(tree, "MULTIPLY", val, -1.0).outputs["Value"]
        v = _math(tree, "MAXIMUM", v, 0.0).outputs["Value"]
        return _math(tree, "POWER", v, _SHARPNESS).outputs["Value"]

    # -- reference images --------------------------------------------------
    loaded_images = []

    def as_image(value):
        """Return a ``bpy.types.Image`` for an Image or a file path."""
        if value is None:
            return None
        if isinstance(value, bpy.types.Image):
            return value
        path = bpy.path.abspath(str(value))
        if not path or not os.path.exists(path):
            print("[proj_bake] missing reference image: %r" % (value,))
            return None
        img = bpy.data.images.load(path, check_existing=True)
        if img not in loaded_images:
            loaded_images.append(img)
        return img

    def proj_tex(image, u, v, loc=(0.0, 0.0)):
        """Image texture fed by a combined (u, v, 0) projection vector."""
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.location = loc
        tex.extension = "CLIP"
        if image is not None:
            tex.image = image
        comb = _combine(tree, u, v, 0.0, (loc[0] - 250, loc[1]))
        tree.links.new(comb.outputs["Vector"], tex.inputs["Vector"])
        return tex

    img_front = as_image(refs.get("front"))
    img_back = as_image(refs.get("back"))
    img_left = as_image(refs.get("left"))
    img_top = as_image(refs.get("top"))
    img_right = as_image(refs.get("right")) or img_left

    # horizontal axis of the side projections
    u_side = ny if left_front_edge == "left" else inv_ny

    branches = []

    # -Y  front
    w_front = dir_weight(n_y, negate=True)
    tex_front = proj_tex(img_front, nx, nz, (200, 900))
    branches.append((tex_front.outputs["Color"], w_front))

    # +Y  back
    w_back = dir_weight(n_y, negate=False)
    tex_back = proj_tex(img_back, inv_nx, nz, (200, 650))
    branches.append((tex_back.outputs["Color"], w_back))

    # -X  left
    w_left = dir_weight(n_x, negate=True)
    tex_left = proj_tex(img_left, u_side, nz, (200, 400))
    branches.append((tex_left.outputs["Color"], w_left))

    # +X  right
    w_right = dir_weight(n_x, negate=False)
    tex_right = proj_tex(img_right, u_side, nz, (200, 150))
    branches.append((tex_right.outputs["Color"], w_right))

    # +Z  top
    w_top = dir_weight(n_z, negate=False)
    tex_top = proj_tex(img_top, nx, ny, (200, -100))
    branches.append((tex_top.outputs["Color"], w_top))

    # -Z  bottom: flat ambient tint instead of a photo
    w_bottom = dir_weight(n_z, negate=True)
    rgb_bottom = tree.nodes.new("ShaderNodeRGB")
    rgb_bottom.location = (200, -350)
    rgb_bottom.outputs["Color"].default_value = _BOTTOM_RGB
    branches.append((rgb_bottom.outputs["Color"], w_bottom))

    # -- weighted accumulation --------------------------------------------
    acc = None
    w_acc = None
    for i, (color, weight) in enumerate(branches):
        scaled = _vec_math(tree, "SCALE", color, weight, (1100, 900 - 200 * i))
        acc = scaled if acc is None else _vec_math(
            tree, "ADD", acc.outputs["Vector"], scaled.outputs["Vector"],
            (1600, 300))
        w_acc = weight if w_acc is None else _math(
            tree, "ADD", w_acc, weight, (1100, -500 - 60 * i)).outputs["Value"]

    w_total = _math(tree, "ADD", w_acc, _EPS, (1400, -500)).outputs["Value"]
    inv_w = _math(tree, "DIVIDE", 1.0, w_total, (1600, -500)).outputs["Value"]
    final = _vec_math(tree, "SCALE", acc.outputs["Vector"], inv_w, (2000, 200))

    tree.links.new(final.outputs["Vector"], emit_node.inputs["Color"])

    return mat, loaded_images


# ---------------------------------------------------------------------------
# 2. Bake + assign
# ---------------------------------------------------------------------------

def _ensure_uv(obj):
    """Baking needs a UV map; smart-project only when the mesh has none."""
    try:
        if obj.type != "MESH" or not obj.data or obj.data.uv_layers:
            return
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=1.15192, island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")
    except RuntimeError as exc:
        print("[proj_bake] UV setup skipped: %s" % exc)


def _set_principled(bsdf, names, value):
    """Set the first matching input name (Blender 4.x vs 3.x socket names)."""
    for n in names:
        if n in bsdf.inputs:
            _link_or_set(bsdf.id_data, bsdf.inputs[n], value)
            return True
    return False


def bake_and_assign_pbr(obj, proj_mat, temp_images, preview_dir, name, tex_size=512):
    """Bake ``proj_mat`` to an AO-tinted albedo PNG and assign a PBR material.

    Returns the path of the written albedo texture.
    """
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False

    # -- assign the projection material, isolate the object ---------------
    obj.data.materials.clear()
    obj.data.materials.append(proj_mat)

    for ob in bpy.context.view_layer.objects:
        ob.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    _ensure_uv(obj)

    os.makedirs(preview_dir, exist_ok=True)

    # -- bake EMIT (the projected reference colour) -----------------------
    img_alb = bpy.data.images.new("%s_alb_raw" % name, tex_size, tex_size, alpha=False)
    bake_node = proj_mat.node_tree.nodes.new("ShaderNodeTexImage")
    bake_node.image = img_alb
    bake_node.select = True
    proj_mat.node_tree.nodes.active = bake_node
    bpy.ops.object.bake(type="EMIT", margin=8)

    # -- bake AO ----------------------------------------------------------
    img_ao = bpy.data.images.new("%s_ao_raw" % name, tex_size, tex_size, alpha=False)
    img_ao.colorspace_settings.name = "Non-Color"
    bake_node.image = img_ao
    proj_mat.node_tree.nodes.active = bake_node
    bpy.ops.object.bake(type="AO", margin=8)

    # -- composite albedo * AO with numpy ---------------------------------
    alb = np.asarray(img_alb.pixels[:], dtype=np.float32).reshape(-1, 4)
    ao = np.asarray(img_ao.pixels[:], dtype=np.float32).reshape(-1, 4)
    out_px = alb.copy()
    out_px[:, :3] = np.clip(alb[:, :3] * (_AO_KEEP + _AO_RANGE * ao[:, :3]), 0.0, 1.0)
    out_px[:, 3] = 1.0

    img_out = bpy.data.images.new("%s_out" % name, tex_size, tex_size, alpha=False)
    img_out.pixels[:] = out_px.ravel().tolist()

    albedo_path = os.path.join(preview_dir, "%s_albedo.png" % name)
    img_out.filepath_raw = albedo_path
    img_out.file_format = "PNG"
    img_out.save()

    # -- reload, tag sRGB and pack so the .blend stays self-contained -----
    img_packed = bpy.data.images.load(albedo_path, check_existing=False)
    img_packed.colorspace_settings.name = "sRGB"
    img_packed.pack()

    # -- final PBR material ------------------------------------------------
    final_mat = bpy.data.materials.new("%s_Mat" % name)
    final_mat.use_nodes = True
    ftree = final_mat.node_tree
    bsdf = ftree.nodes.get("Principled BSDF")
    if bsdf is None:
        for node in ftree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
                break

    tex_node = ftree.nodes.new("ShaderNodeTexImage")
    tex_node.image = img_packed
    tex_node.location = (-400, 300)
    if bsdf is not None:
        ftree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        _set_principled(bsdf, ("Roughness",), _ROUGHNESS)
        _set_principled(bsdf, ("Metallic",), _METALLIC)
        _set_principled(bsdf, ("Specular IOR Level", "Specular"), _SPECULAR)

    obj.data.materials.clear()
    obj.data.materials.append(final_mat)

    # -- cleanup ------------------------------------------------------------
    if proj_mat.name in bpy.data.materials:
        bpy.data.materials.remove(proj_mat)

    for img in list(temp_images or []) + [img_alb, img_ao, img_out]:
        if img is None:
            continue
        try:
            if img.name in bpy.data.images:
                bpy.data.images.remove(img)
        except RuntimeError as exc:
            print("[proj_bake] could not remove image %r: %s" % (img.name, exc))

    return albedo_path
