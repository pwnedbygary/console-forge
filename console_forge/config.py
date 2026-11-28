"""Runtime settings for Console Forge (pure stdlib, importable from CLI and Qt)."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MCP_DATA_DIR = "/home/garyb/Mounts/Hot Stick/.mcp-scratch/3d-pipeline"
MCP_BLENDER = "/home/garyb/Mounts/Hot Stick/.mcp-scratch/blender-5.2.3-linux-x64/blender"
PHOBOS_REPO = "/home/garyb/Mounts/Hot Stick/LLM-Projects/phobos"

CONFIG_PATH = Path.home() / ".config" / "console-forge" / "settings.json"


def _default_data_dir() -> str:
    """Prefer the scratch 3D pipeline dir when it exists, else XDG data dir."""
    if os.path.isdir(MCP_DATA_DIR):
        return MCP_DATA_DIR
    return str(Path.home() / ".local" / "share" / "console-forge")


def _default_blender() -> str:
    return shutil.which("blender") or MCP_BLENDER


@dataclass
class Settings:
    """Everything the console needs to reach its external tools."""

    data_dir: str = field(default_factory=_default_data_dir)
    blender_path: str = field(default_factory=_default_blender)
    polystrata_url: str = "http://127.0.0.1:8080"
    phobos_repo: str = PHOBOS_REPO
    default_output_dir: str = ""  # filled from data_dir in __post_init__

    def __post_init__(self) -> None:
        self.data_dir = os.path.expanduser(self.data_dir) or _default_data_dir()
        if not self.default_output_dir:
            self.default_output_dir = os.path.join(self.data_dir, "pilot", "out")

    @property
    def env_python(self) -> str:
        """Interpreter of the Hunyuan3D uv-managed venv."""
        return os.path.join(self.data_dir, "hunyuan3d-env", "bin", "python")

    @property
    def hunyuan_repo(self) -> str:
        return os.path.join(self.data_dir, "Hunyuan3D-2")


def load_settings(path: Path | str | None = None) -> Settings:
    """Read settings.json, falling back to defaults for missing/bad keys."""
    cfg_path = Path(path) if path else CONFIG_PATH
    raw: dict = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8") or "{}")
            if isinstance(loaded, dict):
                raw = loaded
        except (OSError, ValueError) as exc:
            print(f"[config] ignoring unreadable {cfg_path}: {exc}")
    known = {f.name for f in fields(Settings)}
    kwargs = {k: v for k, v in raw.items() if k in known and isinstance(v, str)}
    return Settings(**kwargs)


def save_settings(s: Settings, path: Path | str | None = None) -> None:
    """Atomically write settings.json (creates the config dir if needed)."""
    cfg_path = Path(path) if path else CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_path.with_name(cfg_path.name + ".tmp")
    tmp.write_text(json.dumps(asdict(s), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(cfg_path)


def pipeline_dir() -> Path:
    """Bundled pipeline scripts (shipped next to this module)."""
    return Path(__file__).resolve().parent / "pipeline"


def find_uv(data_dir: str) -> str | None:
    """Locate a usable `uv` binary: AppImage bundle, PATH, data-dir sibling, home."""
    candidates: list[str] = []
    appdir = os.environ.get("APPDIR")
    if appdir:
        candidates.append(os.path.join(appdir, "usr", "bin", "uv"))
    on_path = shutil.which("uv")
    if on_path:
        candidates.append(on_path)
    if data_dir:
        candidates.append(str(Path(data_dir).expanduser().parent / "bin" / "uv"))
    candidates.append(str(Path.home() / ".local" / "bin" / "uv"))
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None
