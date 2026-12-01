"""ConsoleForge pipeline engine: drives the Hunyuan3D + Blender stages."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from console_forge.config import Settings, pipeline_dir
from console_forge.tools_manager import get_gpu_vram

MIN_VRAM_MIB = 6500
REF_KEYS = ("front", "back", "left", "top", "right")
OPTIONAL_REF_KEYS = ("right",)

LogFn = Callable[[str], None]
StageFn = Callable[[int, int, str], None]


@dataclass
class JobConfig:
    """Everything needed to turn a set of console reference photos into a GLB."""

    name: str
    refs_dir: str = ""
    front: str = ""
    back: str = ""
    left: str = ""
    top: str = ""
    right: str = ""
    width: float = 0.34
    center_mode: str = "bottom"
    target_tris: int = 25000
    max_tex: int = 1024
    sharp_angle: float = 35.0
    bake_normal_map: bool = True
    steps: int = 15
    guidance_scale: float = 6.0
    skip_delight: bool = False
    sharpen: float = 1.15
    metallic: float = 0.0
    roughness: float = 0.48
    skip_shape: bool = False
    out_dir: str = ""
    import_phobos: bool = False
    credit: str = "Generated locally via ConsoleForge (Hunyuan3D-2mv + Hunyuan3D-2 Paint + Blender)"

    def resolve_refs(self) -> Dict[str, str]:
        """Explicit per-view paths win; otherwise look inside ``refs_dir``."""
        base = Path(self.refs_dir) if self.refs_dir else None
        refs: Dict[str, str] = {}
        for key in REF_KEYS:
            explicit = getattr(self, key)
            if explicit:
                path = Path(explicit)
                if not path.exists():
                    raise FileNotFoundError(f"{key} reference not found: {path}")
                refs[key] = str(path)
                continue
            if key in OPTIONAL_REF_KEYS:
                if base is not None and (base / f"{key}.png").exists():
                    refs[key] = str(base / f"{key}.png")
                continue
            if base is None:
                raise FileNotFoundError(f"No {key} reference and refs_dir is not set for '{self.name}'")
            candidates = [base / f"{key}_canonical.png", base / f"{key}.png"] if key == "left" else [base / f"{key}.png"]
            found = next((c for c in candidates if c.exists()), None)
            if found is None:
                raise FileNotFoundError(f"Missing {key} reference in {base} (looked for {', '.join(c.name for c in candidates)})")
            refs[key] = str(found)
        return refs


@dataclass
class JobResult:
    ok: bool
    painted_glb: str = ""
    contact_sheet: str = ""
    error: str = ""


def _noop_log(_msg: str) -> None:
    return None


def _noop_stage(_i: int, _n: int, _label: str) -> None:
    return None


def _terminate(proc: subprocess.Popen, log: LogFn) -> None:
    log("Cancelling running stage...")
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        log("Stage did not stop; killing process.")
        proc.kill()
        proc.wait(timeout=5)


def _run_stage(cmd: List[str], env: Dict[str, str], on_log: Optional[LogFn] = None,
               cancel_event: Optional[threading.Event] = None) -> None:
    """Run a subprocess, streaming merged stdout/stderr to ``on_log``."""
    log = on_log or _noop_log
    log("$ " + " ".join(str(part) for part in cmd))
    proc = subprocess.Popen([str(part) for part in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    assert proc.stdout is not None
    try:
        while True:
            line = proc.stdout.readline()
            if line:
                log(line.rstrip())
            elif proc.poll() is not None:
                break
            if cancel_event is not None and cancel_event.is_set():
                _terminate(proc, log)
                raise RuntimeError("Cancelled by user")
            if not line and proc.poll() is None:
                time.sleep(0.05)
    finally:
        proc.stdout.close()
    if proc.returncode != 0:
        raise RuntimeError(f"Stage failed with exit code {proc.returncode}: {Path(str(cmd[1])).name}")


def _require_vram(minimum: int = MIN_VRAM_MIB) -> None:
    free = int(get_gpu_vram().get("free_mib", 0) or 0)
    if free < minimum:
        raise RuntimeError(f"Only {free} MiB of VRAM free; {minimum} MiB needed. "
                           "Unload PolyStrata / close other GPU apps (Blender, games) and retry.")


def _build_env(cfg: Settings) -> Dict[str, str]:
    data = Path(cfg.data_dir)
    env = os.environ.copy()
    env["HF_HOME"] = str(data / "hf-cache")
    env["HY3DGEN_MODELS"] = str(data / "hf-cache" / "hy3dgen")
    env["TORCH_HOME"] = str(data / "torch-cache")
    env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for key in ("HF_HOME", "HY3DGEN_MODELS", "TORCH_HOME"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def run_pipeline(job: JobConfig, cfg: Settings, on_log: Optional[LogFn] = None,
                 on_stage: Optional[StageFn] = None,
                 cancel_event: Optional[threading.Event] = None) -> JobResult:
    """Run all enabled stages for ``job``; never raises, reports via ``JobResult``."""
    log, stage = on_log or _noop_log, on_stage or _noop_stage
    painted, sheet = "", ""
    try:
        refs = job.resolve_refs()
        out_dir = Path(job.out_dir or cfg.default_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pdir = pipeline_dir()
        env = _build_env(cfg)
        env_py, blender = Path(cfg.env_python), Path(cfg.blender_path)
        if not env_py.exists():
            raise FileNotFoundError(f"Python env not found: {env_py} (install the ConsoleForge env first)")
        if not blender.exists():
            raise FileNotFoundError(f"Blender not found: {blender} (set its path in Settings)")

        raw_glb = out_dir / f"{job.name}_raw.glb"
        clean_glb = out_dir / f"{job.name}_clean.glb"
        painted_glb = out_dir / f"{job.name}_painted.glb"
        contact_sheet = out_dir / f"{job.name}_contact_sheet.png"
        normal_map = out_dir / f"{job.name}_normal.png"
        painted, sheet = str(painted_glb), str(contact_sheet)

        stage(1, 5, "Shape Generation")
        if job.skip_shape and raw_glb.exists():
            log(f"Reusing existing raw mesh: {raw_glb}")
        else:
            _require_vram()
            batch = out_dir / f"{job.name}_batch.json"
            entry = {"name": job.name, "out_glb": str(raw_glb), **refs}
            batch.write_text(json.dumps([entry], indent=2), encoding="utf-8")
            _run_stage([env_py, pdir / "run_hunyuan_mv.py", "--batch-json", batch,
                        "--steps", job.steps, "--guidance-scale", job.guidance_scale], env, log, cancel_event)
            if not raw_glb.exists():
                raise RuntimeError(f"Shape stage finished but {raw_glb.name} is missing")

        stage(2, 5, "Mesh Cleanup & Decimation")
        cropped = out_dir / f"{job.name}_cropped"
        src_dir = job.refs_dir or str(Path(refs["front"]).parent)
        _run_stage([env_py, pdir / "prep_and_sheet.py", "--crop-refs", src_dir, str(cropped)], env, log, cancel_event)
        use = {}
        for k in refs.keys():
            cropped_png = cropped / f"{k}.png"
            if cropped_png.exists() and not (k == "left" and Path(refs[k]).name != "left.png"):
                use[k] = str(cropped_png)
            else:
                use[k] = refs[k]
        finalize_cmd = [blender, "--factory-startup", "-b", "--python", pdir / "blender_finalize_console.py", "--",
                        "--raw-glb", raw_glb, "--front", use["front"], "--back", use["back"], "--left", use["left"],
                        "--top", use["top"], "--out-glb", clean_glb, "--preview-dir", out_dir, "--name", job.name,
                        "--target-width", job.width, "--center-mode", job.center_mode, "--target-tris", job.target_tris,
                        "--sharp-angle", job.sharp_angle]
        if job.bake_normal_map:
            finalize_cmd += ["--normal-map", normal_map]
        _run_stage(finalize_cmd, env, log, cancel_event)
        if not clean_glb.exists():
            raise RuntimeError(f"Cleanup stage finished but {clean_glb.name} is missing")

        stage(3, 5, "Texture Painting")
        _require_vram()
        paint_cmd = [env_py, pdir / "run_hunyuan_paint.py", "--mesh", clean_glb, "--image", refs["front"],
                     "--out-glb", painted_glb, "--render-size", 1024, "--tex-size", 1024, "--max-tex", job.max_tex,
                     "--sharpen", job.sharpen, "--metallic", job.metallic, "--roughness", job.roughness]
        if job.bake_normal_map and normal_map.exists():
            paint_cmd += ["--normal-map", normal_map]
        if job.skip_delight:
            paint_cmd.append("--skip-delight")
        _run_stage(paint_cmd, env, log, cancel_event)
        if not painted_glb.exists():
            raise RuntimeError(f"Paint stage finished but {painted_glb.name} is missing")

        stage(4, 5, "Preview & Contact Sheet")
        _run_stage([blender, "--factory-startup", "-b", "--python", pdir / "blender_render_glb.py", "--",
                    "--glb", painted_glb, "--preview-dir", out_dir, "--name", f"{job.name}_painted"],
                   env, log, cancel_event)
        _run_stage([env_py, pdir / "prep_and_sheet.py", "--contact-sheet", out_dir, f"{job.name}_painted",
                    contact_sheet], env, log, cancel_event)

        if job.import_phobos:
            stage(5, 5, "Phobos Import")
            _run_stage([env_py, Path(cfg.phobos_repo) / "tools/cartouche/import_console_glb.py", job.name,
                        painted_glb, "--credit", job.credit], env, log, cancel_event)
        else:
            stage(5, 5, "Phobos Import (skipped)")

        log(f"Done: {painted_glb}")
        return JobResult(ok=True, painted_glb=str(painted_glb), contact_sheet=str(contact_sheet))
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI as JobResult.error
        log(f"ERROR: {exc}")
        return JobResult(ok=False, painted_glb=painted, contact_sheet=sheet, error=str(exc))
