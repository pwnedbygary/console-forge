"""Toolchain manager: probe, install and upgrade Console Forge's external tools.

Stdlib only (subprocess / urllib / tarfile ...) so the GUI can call these helpers
without pulling heavy imports into the UI process.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from console_forge.config import Settings, find_uv

HY3D_URL = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"
DEFAULT_MODEL = "qwen3.8-flash-next-unsloth-ud-iq4_xs-v31"

_TORCH_PKGS = ["torch==2.9.1", "torchvision"]
_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
_PY_DEPS = [
    "transformers==4.49.0", "diffusers==0.32.2", "huggingface-hub<1.0", "numpy<2.3",
    "accelerate", "einops", "omegaconf", "safetensors", "trimesh>=4.12.2",
    "scikit-image", "scipy", "opencv-python-headless", "rembg[cpu]", "onnxruntime",
    "pillow", "tqdm", "timm", "pyyaml", "pygltflib", "xatlas",
]


def _log(on_log):
    return on_log if on_log else print


def _run_stream(cmd: list[str], env=None, cwd=None, on_log=None, timeout=None) -> int:
    """Run *cmd*, streaming merged stdout/stderr line-by-line through *on_log*."""
    log = _log(on_log)
    log("$ " + " ".join(str(c) for c in cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env, cwd=cwd)
    if proc.stdout is not None:
        for line in proc.stdout:
            log(line.rstrip())
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        log(f"[tools] timed out after {timeout}s: {cmd[0]}")
        return proc.wait()


def _env(cfg: Settings) -> dict[str, str]:
    """Cache-hygiene environment: everything lands inside cfg.data_dir."""
    env = dict(os.environ)
    env["HF_HOME"] = str(cfg.data_dir / "hf-cache")
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    env["UV_CACHE_DIR"] = str(cfg.data_dir / "uv-cache")
    env["PIP_CACHE_DIR"] = str(cfg.data_dir / "pip-cache")
    env["TORCH_HOME"] = str(cfg.data_dir / "torch-cache")
    return env


def get_gpu_vram() -> dict:
    cmd = ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total",
           "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=5).stdout.strip().splitlines()[0]
        name, used, free, total = [p.strip() for p in out.split(",")]
        return {"available": True, "name": name, "used_mib": int(used),
                "free_mib": int(free), "total_mib": int(total)}
    except Exception:
        return {"available": False, "name": "", "used_mib": 0, "free_mib": 0, "total_mib": 0}


def _post_json(url: str, payload: dict | None, timeout: float) -> tuple[int, str]:
    data = json.dumps(payload if payload is not None else {}).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")[:400]
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:400]
    except Exception as exc:
        return -1, str(exc)


def polystrata_status(url: str) -> dict:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=2) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        models = [m.get("id", "") for m in body.get("data", []) if m.get("id")]
        return {"reachable": True, "models": models}
    except Exception:
        return {"reachable": False, "models": []}


def unload_polystrata(url: str, on_log=None) -> tuple[bool, str]:
    """Free VRAM by asking PolyStrata to drop its loaded model."""
    log = _log(on_log)
    base = url.rstrip("/")
    for path in ("/api/unload", "/unload"):
        code, body = _post_json(base + path, {}, 10)
        log(f"[polystrata] POST {path} -> {code}")
        if code == 200:
            return True, "Model unloaded from VRAM."
    return False, ("PolyStrata did not answer an unload request (tried /api/unload and "
                   "/unload). Free VRAM manually - stop the server or use its web UI - "
                   "before running the 3D generators.")


def reload_polystrata(url: str, model: str | None = None, on_log=None) -> tuple[bool, str]:
    """Warm the LLM back up with a 1-token completion."""
    log = _log(on_log)
    payload = {"model": model or DEFAULT_MODEL,
               "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}
    code, body = _post_json(url.rstrip("/") + "/v1/chat/completions", payload, 300)
    log(f"[polystrata] reload -> {code}")
    if code == 200:
        return True, f"Reloaded {payload['model']} into VRAM."
    return False, f"Reload failed (HTTP {code}): {body}"


def _probe_python(py: Path) -> dict:
    code = ("import importlib.util as u;"
            "f=lambda n:u.find_spec(n) is not None;"
            "print(int(f('torch')),int(f('custom_rasterizer')),int(f('xatlas')))")
    try:
        out = subprocess.run([str(py), "-c", code], capture_output=True, text=True,
                             timeout=30).stdout.split()
        torch, rast, xatlas = ((int(out[0]), int(out[1]), int(out[2]))
                              if len(out) >= 3 else (0, 0, 0))
    except Exception:
        torch = rast = xatlas = 0
    return {"ok": bool(torch), "path": str(py), "has_torch": bool(torch),
            "has_rasterizer": bool(rast), "has_xatlas": bool(xatlas)}


def _first_glob(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    return hits[0] if hits else ""


def inspect_status(cfg: Settings) -> dict:
    """Snapshot of every external dependency the pipelines need."""
    dd = Path(cfg.data_dir)
    blender = str(cfg.blender_path or "blender")
    ok, version = False, ""
    try:
        lines = subprocess.run([blender, "--version"], capture_output=True, text=True,
                               timeout=20).stdout.strip().splitlines()
        if lines:
            parts = lines[0].split()
            version = parts[1] if len(parts) > 1 else lines[0]
            ok = True
    except Exception:
        pass
    uv = find_uv(dd)
    repo = dd / "Hunyuan3D-2"
    commit = ""
    if (repo / ".git").exists():
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo),
                                    capture_output=True, text=True,
                                    timeout=15).stdout.strip()
        except Exception:
            commit = ""
    shape = _first_glob(str(dd / "hf-cache/hub/models--tencent--Hunyuan3D-2mv/snapshots/"
                            "*/hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors"))
    paint = _first_glob(str(dd / "hf-cache/hub/models--tencent--Hunyuan3D-2/snapshots/"
                             "*/hunyuan3d-paint-v2-0-turbo/unet/diffusion_pytorch_model.bin"))
    return {
        "blender": {"ok": ok, "path": blender, "version": version},
        "uv": {"ok": uv is not None, "path": str(uv) if uv else ""},
        "hunyuan_repo": {"ok": (repo / "hy3dgen").exists(), "path": str(repo), "commit": commit},
        "python_env": _probe_python(dd / "hunyuan3d-env/bin/python"),
        "shape_weights": {"ok": bool(shape), "path": shape},
        "paint_weights": {"ok": bool(paint), "path": paint},
        "gpu": get_gpu_vram(),
        "polystrata": polystrata_status(cfg.polystrata_url),
    }


def check_updates(cfg: Settings, on_log=None) -> dict:
    log = _log(on_log)
    repo = Path(cfg.data_dir) / "Hunyuan3D-2"
    local = ""
    if (repo / ".git").exists():
        try:
            local = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo),
                                   capture_output=True, text=True,
                                   timeout=15).stdout.strip()
        except Exception:
            local = ""
    remote = ""
    try:
        out = subprocess.run(["git", "ls-remote", HY3D_URL, "HEAD"], capture_output=True,
                             text=True, timeout=15).stdout.strip()
        remote = out.split()[0] if out else ""
    except Exception as exc:
        log(f"[tools] git ls-remote failed: {exc}")
    update = bool(local and remote) and not remote.startswith(local)
    return {"hunyuan_local": local, "hunyuan_remote": remote, "update_available": update}


def _guard_postprocessors(init_py: Path, log) -> None:
    """Make `from .postprocessors import ...` optional: it needs the compiled rasterizer."""
    if not init_py.exists():
        return
    out, changed = [], False
    for ln in init_py.read_text().splitlines():
        if ln.strip().startswith("from .postprocessors import") and not ln[:1].isspace():
            out += ["try:", "    " + ln, "except ImportError:", "    pass"]
            changed = True
        else:
            out.append(ln)
    if changed:
        init_py.write_text("\n".join(out) + "\n")
        log("[tools] patched hy3dgen/shapegen/__init__.py (postprocessors now optional)")


def _pip(cfg: Settings, uv: str | None, args: list[str], on_log) -> int:
    env = _env(cfg)
    py = str(Path(cfg.data_dir) / "hunyuan3d-env/bin/python")
    cmd = [uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install"]
    return _run_stream(cmd + args, env=env, on_log=on_log, timeout=3600)


def install_or_upgrade_tools(cfg: Settings, upgrade: bool = False, on_log=None) -> bool:
    """Sparse-clone hy3dgen, build the venv, install torch + deps. Idempotent."""
    log = _log(on_log)
    dd = Path(cfg.data_dir)
    dd.mkdir(parents=True, exist_ok=True)
    env = _env(cfg)
    uv = find_uv(dd)
    uv_bin = str(uv) if uv else None
    repo = dd / "Hunyuan3D-2"

    if not (repo / ".git").exists():
        if repo.exists():
            shutil.rmtree(repo, ignore_errors=True)
        if _run_stream(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
                        HY3D_URL, str(repo)], env=env, on_log=log, timeout=900) != 0:
            return False
        if _run_stream(["git", "sparse-checkout", "set", "hy3dgen"], cwd=str(repo), env=env,
                       on_log=log, timeout=120) != 0:
            return False
        if _run_stream(["git", "checkout", "HEAD"], cwd=str(repo), env=env, on_log=log,
                       timeout=300) != 0:
            return False
    elif upgrade:
        if _run_stream(["git", "pull", "--ff-only"], cwd=str(repo), env=env, on_log=log,
                       timeout=900) != 0:
            log("[tools] git pull failed; continuing with the existing checkout")

    _guard_postprocessors(repo / "hy3dgen" / "shapegen" / "__init__.py", log)

    py = dd / "hunyuan3d-env" / "bin" / "python"
    if not py.exists():
        if uv_bin:
            venv = [uv_bin, "venv", "--python", "3.11", str(dd / "hunyuan3d-env")]
        else:
            venv = ["python3", "-m", "venv", str(dd / "hunyuan3d-env")]
        if _run_stream(venv, env=env, on_log=log, timeout=900) != 0:
            return False
        if _pip(cfg, uv_bin, ["--upgrade", "pip", "setuptools", "wheel"], log) != 0:
            return False
        if _pip(cfg, uv_bin, ["--index-url", _TORCH_INDEX, *_TORCH_PKGS], log) != 0:
            return False
    elif upgrade:
        _pip(cfg, uv_bin, ["--index-url", _TORCH_INDEX, *_TORCH_PKGS], log)

    if _pip(cfg, uv_bin, ["--upgrade", *_PY_DEPS], log) != 0:
        return False
    if _pip(cfg, uv_bin, ["--no-deps", "-e", str(repo)], log) != 0:
        return False
    log("[tools] toolchain ready")
    return True


_MODEL_SCRIPT = r"""
import os, sys
from huggingface_hub import hf_hub_download, snapshot_download
which = sys.argv[1]
if which in ("all", "shape"):
    for f in ("hunyuan3d-dit-v2-mv-turbo/config.yaml",
              "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors"):
        print("shape: " + f, flush=True)
        hf_hub_download("tencent/Hunyuan3D-2mv", f)
if which in ("all", "paint"):
    print("paint: snapshot", flush=True)
    snapshot_download("tencent/Hunyuan3D-2",
                      allow_patterns=["hunyuan3d-delight-v2-0/*",
                                      "hunyuan3d-paint-v2-0-turbo/*"],
                      ignore_patterns=["*.bin", "*.md", "*.gitattributes"])
    for f in ("hunyuan3d-paint-v2-0-turbo/text_encoder/pytorch_model.bin",
              "hunyuan3d-paint-v2-0-turbo/vae/diffusion_pytorch_model.bin"):
        print("paint: " + f, flush=True)
        hf_hub_download("tencent/Hunyuan3D-2", f)
    src = hf_hub_download("tencent/Hunyuan3D-2",
                          "hunyuan3d-paint-v2-0-turbo/unet/diffusion_pytorch_model.safetensors")
    dst = os.path.join(os.path.dirname(src), "diffusion_pytorch_model.bin")
    if not os.path.exists(dst):
        import torch
        from safetensors.torch import load_file
        sd = {k: v for k, v in load_file(src).items()
              if "image_proj_model" not in k and "_ip." not in k}
        torch.save(sd, dst)
        print("converted %d tensors -> %s" % (len(sd), dst), flush=True)
print("MODELS_OK", flush=True)
"""


def download_or_update_models(cfg: Settings, which: str = "all", on_log=None) -> bool:
    """Fetch (or refresh) the Hunyuan3D shape/paint weights into cfg.data_dir."""
    log = _log(on_log)
    py = Path(cfg.data_dir) / "hunyuan3d-env" / "bin" / "python"
    if not py.exists():
        log("[tools] hunyuan3d-env is missing; install the toolchain first")
        return False
    env = _env(cfg)
    env["HF_HOME"] = str(Path(cfg.data_dir) / "hf-cache")
    return _run_stream([str(py), "-c", _MODEL_SCRIPT, which], env=env, on_log=log,
                       timeout=7200) == 0
