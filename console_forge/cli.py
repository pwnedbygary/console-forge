"""Command line interface for ConsoleForge."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

DEFAULT_CREDIT = "Generated locally via ConsoleForge (Hunyuan3D-2mv + Hunyuan3D-2 Paint + Blender)"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="console-forge", description="ConsoleForge: console shell generator.")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="Launch the Qt6 GUI.")

    gen = sub.add_parser("generate", help="Run the generation pipeline headlessly.")
    gen.add_argument("--name", required=True, help="Output / job name.")
    gen.add_argument("--refs-dir", default="", help="Directory of reference images.")
    gen.add_argument("--front", default=None, help="Front reference image.")
    gen.add_argument("--back", default=None, help="Back reference image.")
    gen.add_argument("--left", default=None, help="Left reference image.")
    gen.add_argument("--top", default=None, help="Top reference image.")
    gen.add_argument("--right", default=None, help="Right reference image.")
    gen.add_argument("--width", type=float, required=True, help="Target real-world width.")
    gen.add_argument("--center-mode", choices=["bottom", "center"], default="bottom")
    gen.add_argument("--target-tris", type=int, default=25000)
    gen.add_argument("--max-tex", type=int, default=1024, help="Maximum painted texture resolution.")
    gen.add_argument("--sharp-angle", type=float, default=35.0, help="Angle threshold (deg) for sharp-edge shading.")
    gen.add_argument("--no-normal-map", action="store_true", help="Skip normal map baking/usage.")
    gen.add_argument("--steps", type=int, default=15)
    gen.add_argument("--guidance-scale", type=float, default=6.0)
    gen.add_argument("--skip-delight", action="store_true")
    gen.add_argument("--sharpen", type=float, default=1.15)
    gen.add_argument("--metallic", type=float, default=0.0)
    gen.add_argument("--roughness", type=float, default=0.48)
    gen.add_argument("--skip-shape", action="store_true")
    gen.add_argument("--out-dir", default="", help="Output directory override.")
    gen.add_argument("--import-phobos", action="store_true", help="Import result into Phobos.")
    gen.add_argument("--credit", default=DEFAULT_CREDIT)
    gen.add_argument("--data-dir", default=None, help="Override the data directory.")
    gen.add_argument("--blender", default=None, help="Override the Blender executable.")

    tools = sub.add_parser("tools", help="Inspect / manage external tools.")
    tools_sub = tools.add_subparsers(dest="tools_action", required=True)
    tools_sub.add_parser("status", help="Print tool status as JSON.")
    tools_sub.add_parser("check-updates", help="Print available updates as JSON.")
    tools_sub.add_parser("install", help="Install missing tools.")
    tools_sub.add_parser("upgrade", help="Install and upgrade tools.")
    dl = tools_sub.add_parser("download-models", help="Download or update AI models.")
    dl.add_argument("--which", choices=["all", "shape", "paint"], default="all")

    poly = sub.add_parser("polystrata", help="Manage the PolyStrata backend.")
    poly_sub = poly.add_subparsers(dest="polystrata_action", required=True)
    poly_sub.add_parser("status", help="Print PolyStrata status as JSON.")
    poly_sub.add_parser("unload", help="Unload PolyStrata from the GPU.")
    rl = poly_sub.add_parser("reload", help="Reload PolyStrata on the GPU.")
    rl.add_argument("--model", default=None, help="Model to load after reloading.")

    return parser


def _cmd_generate(args: argparse.Namespace) -> int:
    from console_forge.config import load_settings
    from console_forge.engine import JobConfig, run_pipeline

    cfg = load_settings()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    if args.blender:
        cfg.blender_path = args.blender

    job = JobConfig(
        name=args.name,
        refs_dir=args.refs_dir,
        front=args.front,
        back=args.back,
        left=args.left,
        top=args.top,
        right=args.right,
        width=args.width,
        center_mode=args.center_mode,
        target_tris=args.target_tris,
        max_tex=args.max_tex,
        sharp_angle=args.sharp_angle,
        bake_normal_map=not args.no_normal_map,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        skip_delight=args.skip_delight,
        sharpen=args.sharpen,
        metallic=args.metallic,
        roughness=args.roughness,
        skip_shape=args.skip_shape,
        out_dir=args.out_dir,
        import_phobos=args.import_phobos,
        credit=args.credit,
    )

    result = run_pipeline(
        job,
        cfg,
        on_log=print,
        on_stage=lambda i, n, label: print(f"\n=== [{i}/{n}] {label} ===", flush=True),
    )

    if getattr(result, "ok", False):
        print(f"\nPainted GLB: {getattr(result, 'painted_glb', '')}")
        print(f"Contact sheet: {getattr(result, 'contact_sheet', '')}")
        return 0

    print(f"\nERROR: {getattr(result, 'error', 'pipeline failed')}", file=sys.stderr)
    return 1


def _cmd_tools(args: argparse.Namespace) -> int:
    from console_forge import tools_manager
    from console_forge.config import load_settings

    cfg = load_settings()
    action = args.tools_action

    if action == "status":
        print(json.dumps(tools_manager.inspect_status(cfg), indent=2, sort_keys=True))
    elif action == "check-updates":
        print(json.dumps(tools_manager.check_updates(cfg), indent=2, sort_keys=True))
    elif action == "install":
        print(json.dumps(tools_manager.install_or_upgrade_tools(cfg, upgrade=False), indent=2, sort_keys=True))
    elif action == "upgrade":
        print(json.dumps(tools_manager.install_or_upgrade_tools(cfg, upgrade=True), indent=2, sort_keys=True))
    elif action == "download-models":
        print(json.dumps(tools_manager.download_or_update_models(cfg, which=args.which), indent=2, sort_keys=True))
    return 0


def _cmd_polystrata(args: argparse.Namespace) -> int:
    from console_forge import tools_manager
    from console_forge.config import load_settings

    cfg = load_settings()
    action = args.polystrata_action

    if action == "status":
        print(json.dumps(tools_manager.polystrata_status(cfg), indent=2, sort_keys=True))
    elif action == "unload":
        print(json.dumps(tools_manager.unload_polystrata(cfg), indent=2, sort_keys=True))
    elif action == "reload":
        print(json.dumps(tools_manager.reload_polystrata(cfg, model=args.model), indent=2, sort_keys=True))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "gui"):
        from console_forge.gui import launch_gui

        return launch_gui()

    if args.command == "generate":
        return _cmd_generate(args)
    if args.command == "tools":
        return _cmd_tools(args)
    if args.command == "polystrata":
        return _cmd_polystrata(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
