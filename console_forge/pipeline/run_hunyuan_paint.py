#!/usr/bin/env python3
"""Texture a clean decimated GLB with Hunyuan3D-2 paint (turbo) + delight.

Designed for 10 GB VRAM: models are built on CPU, then handed to diffusers'
sequential CPU offload so delight/multiview sub-models stream between RAM and VRAM.
"""

import argparse
import os
import time
from pathlib import Path

BASE = "/home/garyb/Mounts/Hot Stick/.mcp-scratch/3d-pipeline"
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf-cache"))
os.environ.setdefault("HY3DGEN_MODELS", os.path.join(BASE, "hf-cache", "hy3dgen"))
os.environ.setdefault("TORCH_HOME", os.path.join(BASE, "torch-cache"))
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageEnhance  # noqa: E402
from scipy import ndimage  # noqa: E402

CANON_EXTENT = 1.8  # Hunyuan3D canonical [-1, 1] framing


def white_bg_to_rgba(path: str, thresh: int = 242) -> Image.Image:
    """Remove white background, keeping interior whites (switches, stripes, labels).

    Only white pixels whose connected component touches an outer image border
    are made transparent.
    """
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    white = np.all(arr >= thresh, axis=-1)

    labels, n = ndimage.label(white)
    border_labels = set(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]).tolist()
    )
    border_labels.discard(0)

    alpha = np.full(arr.shape[:2], 255, dtype=np.uint8)
    if border_labels:
        alpha[np.isin(labels, list(border_labels))] = 0

    return Image.fromarray(np.dstack([arr, alpha]), "RGBA")


def texture_material_image(mesh: trimesh.Trimesh):
    """Best-effort fetch of the embedded PIL texture of a textured mesh."""
    vis = getattr(mesh, "visual", None)
    mat = getattr(vis, "material", None)
    if mat is None:
        return None, None
    for attr in ("image", "baseColorTexture"):
        img = getattr(mat, attr, None)
        if isinstance(img, Image.Image):
            return img, attr
    return None, None


def main() -> None:
    ap = argparse.ArgumentParser(description="Hunyuan3D-2 texture painting (single view)")
    ap.add_argument("--mesh", required=True, help="Clean decimated watertight GLB (e.g. 9k tris)")
    ap.add_argument("--image", required=True, help="Studio front reference PNG on white background")
    ap.add_argument("--out-glb", required=True, help="Output textured GLB")
    ap.add_argument("--render-size", type=int, default=1024)
    ap.add_argument("--tex-size", type=int, default=1024)
    ap.add_argument("--max-tex", type=int, default=1024)
    ap.add_argument(
        "--skip-delight",
        action="store_true",
        help="bypass delight_model (identity passthrough) so already flat-lit studio "
        "references keep deep charcoal/black plastics without shadow lift",
    )
    ap.add_argument(
        "--sharpen",
        type=float,
        default=1.15,
        help="sharpness factor applied to the embedded texture after resizing to --max-tex "
        "(1.0 disables)",
    )
    ap.add_argument(
        "--metallic",
        type=float,
        default=0.0,
        help="glTF PBR metallicFactor (0.0=plastic, 1.0=bare metal)",
    )
    ap.add_argument(
        "--roughness",
        type=float,
        default=0.48,
        help="glTF PBR roughnessFactor (0.05=glossy, 0.48=satin plastic, 0.90=matte)",
    )
    ap.add_argument(
        "--normal-map",
        type=str,
        default="",
        help="optional tangent-space normal map PNG/JPG to attach to the exported material",
    )
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from hy3dgen.texgen import Hunyuan3DPaintPipeline
    from hy3dgen.texgen.pipelines import Hunyuan3DTexGenConfig

    # --- mesh: keep original transform, work in canonical [-1, 1] space ---
    mesh = trimesh.load(args.mesh, force="mesh")
    orig_center = mesh.bounds.mean(axis=0)
    orig_scale = float(mesh.extents.max()) / CANON_EXTENT
    if orig_scale <= 0:
        orig_scale = 1.0
    work_mesh = mesh.copy()
    work_mesh.apply_translation(-orig_center)
    work_mesh.apply_scale(1.0 / orig_scale)

    # --- pipeline: build on CPU to dodge the 10 GB init OOM, then offload ---
    snap = snapshot_download(
        "tencent/Hunyuan3D-2",
        allow_patterns=["hunyuan3d-delight-v2-0/*", "hunyuan3d-paint-v2-0-turbo/*"],
        local_files_only=True,
    )
    cfg = Hunyuan3DTexGenConfig(
        os.path.join(snap, "hunyuan3d-delight-v2-0"),
        os.path.join(snap, "hunyuan3d-paint-v2-0-turbo"),
        "hunyuan3d-paint-v2-0-turbo",
    )
    cfg.device = "cpu"
    cfg.render_size = args.render_size
    cfg.texture_size = args.tex_size

    pipe = Hunyuan3DPaintPipeline(cfg)

    cfg.device = "cuda"
    pipe.models["delight_model"].device = "cuda"
    pipe.models["multiview_model"].device = "cuda"
    pipe.enable_model_cpu_offload()

    if args.skip_delight:
        # Flat-lit studio refs: skip the delight pass so deep charcoal/black plastics
        # are painted as-is instead of having their shadows lifted.
        pipe.models["delight_model"] = lambda img: img.convert("RGB")
        print("[paint] delight_model bypassed (--skip-delight)", flush=True)

    rgba_img = white_bg_to_rgba(args.image)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    textured = pipe(work_mesh, image=rgba_img)

    # --- restore original scale/center ---
    textured.vertices = textured.vertices * orig_scale + orig_center

    img, attr = texture_material_image(textured)
    if img is not None and max(img.size) > args.max_tex:
        img = img.resize((args.max_tex, args.max_tex), Image.Resampling.LANCZOS)
        if args.sharpen != 1.0:
            img = ImageEnhance.Sharpness(img).enhance(args.sharpen)
            print(f"[paint] sharpened texture x{args.sharpen}", flush=True)
        setattr(textured.visual.material, attr, img)

    out = Path(args.out_glb)
    out.parent.mkdir(parents=True, exist_ok=True)

    _ = textured.vertex_normals
    mat = textured.visual.material
    if hasattr(mat, "metallicFactor"):
        mat.metallicFactor = args.metallic
    if hasattr(mat, "roughnessFactor"):
        mat.roughnessFactor = args.roughness

    if args.normal_map and Path(args.normal_map).is_file():
        norm_img = Image.open(args.normal_map).convert("RGB")
        if max(norm_img.size) > args.max_tex:
            norm_img = norm_img.resize((args.max_tex, args.max_tex), Image.Resampling.LANCZOS)
        if hasattr(textured.visual.material, "normalTexture"):
            textured.visual.material.normalTexture = norm_img
            print(f"[paint] normal map attached: {args.normal_map}", flush=True)

    textured.export(str(out), include_normals=True)

    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1048576
    print(
        f"[paint] {dt:.1f}s verts={len(textured.vertices)} faces={len(textured.faces)} "
        f"glb_bytes={out.stat().st_size} peak_vram={peak:.1f} MiB -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
