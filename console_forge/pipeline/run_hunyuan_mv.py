#!/usr/bin/env python3
"""Batch multi-view shape generation with Hunyuan3D-2mv (turbo)."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

BASE = "/home/garyb/Mounts/Hot Stick/.mcp-scratch/3d-pipeline"
os.environ.setdefault("HF_HOME", os.path.join(BASE, "hf-cache"))
os.environ.setdefault("HY3DGEN_MODELS", os.path.join(BASE, "hf-cache", "hy3dgen"))
os.environ.setdefault("TORCH_HOME", os.path.join(BASE, "torch-cache"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402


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

    rgba = np.dstack([arr, alpha])
    return Image.fromarray(rgba, "RGBA")


def main() -> None:
    ap = argparse.ArgumentParser(description="Hunyuan3D-2mv batch GLB generator")
    ap.add_argument("--batch-json", required=True, help="Path to batch JSON")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--octree-res", type=int, default=384)
    ap.add_argument("--num-chunks", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--guidance-scale", type=float, default=5.0)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.models.autoencoders import SurfaceExtractors

    cfg_path = hf_hub_download(
        "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo/config.yaml"
    )
    ckpt_path = hf_hub_download(
        "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors"
    )
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        ckpt_path, cfg_path, device="cuda", dtype=torch.float16, use_safetensors=True
    )
    pipeline.vae.surface_extractor = SurfaceExtractors["mc"]()

    with open(args.batch_json, "r", encoding="utf-8") as f:
        items = json.load(f)

    for i, item in enumerate(items):
        item_id = item.get("id", f"item_{i}")
        image_dict = {}
        for key in ("front", "left", "back", "right"):
            path = item.get(key)
            if path:
                image_dict[key] = white_bg_to_rgba(path)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        gen = torch.Generator(device="cpu").manual_seed(args.seed)
        meshes = pipeline(
            image=image_dict,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            octree_resolution=args.octree_res,
            num_chunks=args.num_chunks,
            mc_algo="mc",
            generator=gen,
            output_type="trimesh",
        )
        mesh = meshes[0]

        out_glb = item["out_glb"]
        Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
        mesh.export(out_glb)

        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1048576
        print(
            f"[{item_id}] {dt:.1f}s verts={len(mesh.vertices)} "
            f"faces={len(mesh.faces)} peak_vram={peak:.1f} MiB -> {out_glb}",
            flush=True,
        )

        del meshes, mesh, image_dict
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
