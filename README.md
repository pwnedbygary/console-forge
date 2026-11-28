# ConsoleForge

Generate **watertight, textured 3D retro console GLBs** from studio reference views.

ConsoleForge wraps a full multi-view → mesh → texture pipeline behind a single
PySide6 GUI (and a scriptable CLI backend), so a set of 2D reference renders can
become a game-engine-ready asset without leaving the app.

## Screenshots

### Generate Tab

![ConsoleForge Generate Tab](docs/screenshots/gui_generate.png)

Generate tab showing 4-view studio reference thumbnails, parameters, 4-angle contact
sheet preview, and live pipeline log.

### Tools & Settings Tab

![ConsoleForge Tools & Settings Tab](docs/screenshots/gui_tools.png)

Upgradable external toolchain & model manager with live component status.

### Sample Results

| Atari 2600 | Sega Game Gear |
| --- | --- |
| ![Atari 2600 result](docs/screenshots/result_atari2600.png) | ![Sega Game Gear result](docs/screenshots/result_gamegear.png) |
| 12,500 tris, watertight (`0` non-manifold), `634 KB` GLB, `--sharpen 1.15 --skip-delight`, `14.0 s` paint @ `4.16 GB` peak VRAM. | 12,500 tris, watertight (`0` non-manifold), `520 KB` GLB, `--sharpen 1.15 --skip-delight`, `14.0 s` paint @ `4.16 GB` peak VRAM. |

## Pipeline

1. **4-view studio reference** — front / back / left / right (or top) renders of the
   console, laid out and validated as a coherent reference sheet.
2. **Hunyuan3D-2 `2mv` shape generation** — multi-view image conditioning produces the
   base geometry.
3. **Blender cleanup & decimation** — remesh/repair, non-manifold and interior geometry
   removal, decimation to a target budget, and a **watertight** manifold check before export.
4. **Hunyuan3D-2 Paint texturing** — texture projection onto the cleaned mesh, baked to
   PBR maps.
5. **Review & export** — a 4-angle contact sheet for quick visual QA, the final `.glb`,
   and an optional **Phobos Cartouche** import so the model lands straight in the
   Phobos workspace.

## Launch

### GUI

```bash
./ConsoleForge-x86_64.AppImage
```

### CLI backend

Everything the GUI does is available headless:

```bash
# Full end-to-end generation
./ConsoleForge-x86_64.AppImage generate --name atari2600 --refs ./refs/atari2600 --out ./out --width 0.34 --center-mode bottom --target-tris 12500 --sharpen 1.15 --skip-delight

# External toolchain / model management
./ConsoleForge-x86_64.AppImage tools status
./ConsoleForge-x86_64.AppImage tools install
./ConsoleForge-x86_64.AppImage tools upgrade
./ConsoleForge-x86_64.AppImage tools download-models
./ConsoleForge-x86_64.AppImage tools check-updates

# PolyStrata local LLM VRAM handoff
./ConsoleForge-x86_64.AppImage polystrata status
./ConsoleForge-x86_64.AppImage polystrata unload
./ConsoleForge-x86_64.AppImage polystrata reload
```

Run `--help` on any subcommand for the full flag list.

## Upgradable external data & tools

Heavy, fast-moving dependencies are **not** baked into the AppImage. They live in an
external, user-owned data directory:

```
~/.local/share/console-forge
```

Point ConsoleForge at a different location (data-directory field in the GUI settings, or
the corresponding CLI flag — see `--help`) to keep it on a scratch drive or a shared profile.

The directory holds the managed Python venvs, external tools (Blender, PolyStrata), and
downloaded Hunyuan3D checkpoints. Existing caches are reused rather than duplicated, so
an AppImage update never re-downloads models or reinstalls tools. Because the tools are
external, `tools upgrade` / `tools check-updates` refresh them independently of the
AppImage release cycle.

## Building the AppImage

```bash
bash packaging/build_appimage.sh
```

The script assembles `build/AppDir` (bundled `console_forge` package, a bundled `uv` for
later tool/venv management, and a relocatable CPython 3.11 with `PySide6-Essentials`),
then packs it with `appimagetool` into `dist/ConsoleForge-x86_64.AppImage` and smoke-tests
`--help`.

Override the inputs via environment variables if your toolchain lives elsewhere:

| Variable | Purpose |
| --- | --- |
| `UV` | Path to the `uv` executable to bundle |
| `PY_SRC` | Relocatable CPython 3.11 build to bundle as `usr/venv` |
| `APPIMAGETOOL` | `appimagetool` AppImage used for packing |
| `UV_CACHE_DIR` | uv cache to reuse during the build |

Requires `rsync` and FUSE (or `--appimage-extract-and-run`, which the script already uses).
