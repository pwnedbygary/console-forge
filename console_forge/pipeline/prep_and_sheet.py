#!/usr/bin/env python3
"""Reference-image prep + contact-sheet assembly for the Hunyuan3D pipeline.

Modes:
  --crop-refs IN OUT        Trim white background borders from ortho refs.
  --contact-sheet DIR NAME OUT   Tile 4 labelled 640x640 views onto one sheet.
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

REF_NAMES = ("front.png", "back.png", "left.png", "top.png", "right.png")

TILE = 640
HEADER = 40
ROW_Y = (HEADER, TILE + HEADER + HEADER)  # tile rows start at y=40 and y=720
CANVAS_W = 2 * TILE                        # 1280
CANVAS_H = ROW_Y[1] + TILE                 # 1360
BG_COLOR = (22, 24, 32)      # #161820
HDR_COLOR = (34, 38, 51)     # #222633
FG_COLOR = (234, 236, 239)   # #EAECEF
FONT_PATH = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"


# ---------------------------------------------------------------- crop-refs

def crop_refs(in_dir: str, out_dir: str, thresh: int) -> int:
    os.makedirs(out_dir, exist_ok=True)
    done = 0
    for name in REF_NAMES:
        src = os.path.join(in_dir, name)
        if not os.path.isfile(src):
            continue

        arr = np.asarray(Image.open(src).convert("RGB"), dtype=np.uint8)
        h, w = arr.shape[:2]

        # Background = white pixels 8-connected to the outer border.
        white = np.all(arr >= thresh, axis=-1)
        labels, _ = ndimage.label(white)
        border_labels = np.unique(
            np.concatenate(
                [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
            )
        )
        border_labels = border_labels[border_labels != 0]
        bg = np.isin(labels, border_labels)
        fg = ~bg

        if not fg.any():
            print(f"{os.path.splitext(name)[0]}: no foreground, skipped")
            continue

        ys, xs = np.nonzero(fg)
        ymin, ymax = ys.min(), ys.max()
        xmin, xmax = xs.min(), xs.max()
        ymin = max(0, ymin - 1)
        ymax = min(h - 1, ymax + 1)
        xmin = max(0, xmin - 1)
        xmax = min(w - 1, xmax + 1)

        region = arr[ymin : ymax + 1, xmin : xmax + 1].copy()
        solid = np.where(bg[ymin : ymax + 1, xmin : xmax + 1, None], 255, region)

        ch, cw = solid.shape[:2]
        Image.fromarray(solid.astype(np.uint8), "RGB").save(
            os.path.join(out_dir, name)
        )
        print(
            f"{os.path.splitext(name)[0]}: src={w}x{h} "
            f"crop=({xmin},{ymin},{xmax},{ymax}) out={cw}x{ch}"
        )
        done += 1

    if done == 0:
        print(f"error: no reference PNGs found in {in_dir}", file=sys.stderr)
        return 1
    return 0


# ------------------------------------------------------------- contact-sheet

def _load_font():
    if os.path.isfile(FONT_PATH):
        try:
            return ImageFont.truetype(FONT_PATH, 22)
        except OSError:
            pass
    return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, text: str, x0: int, y0: int, font) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    draw.text(
        (x0 + (TILE - tw) // 2 - box[0], y0 + (HEADER - th) // 2 - box[1]),
        text,
        fill=FG_COLOR,
        font=font,
    )


def contact_sheet(dir_path: str, name: str, out_png: str) -> int:
    views = (
        (f"{name}_front_34.png", "Front 3/4", (0, ROW_Y[0])),
        (f"{name}_rear_34.png", "Rear 3/4", (TILE, ROW_Y[0])),
        (f"{name}_side.png", "Side", (0, ROW_Y[1])),
        (f"{name}_top.png", "Top", (TILE, ROW_Y[1])),
    )

    tiles = []
    for fname, label, pos in views:
        path = os.path.join(dir_path, fname)
        if not os.path.isfile(path):
            print(f"error: missing {path}", file=sys.stderr)
            return 1
        img = Image.open(path).convert("RGB")
        if img.size != (TILE, TILE):
            img = img.resize((TILE, TILE), Image.Resampling.LANCZOS)
        tiles.append((img, label, pos))

    sheet = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_COLOR)
    draw = ImageDraw.Draw(sheet)
    font = _load_font()

    for img, label, (x, y) in tiles:
        draw.rectangle([x, y - HEADER, x + TILE - 1, y - 1], fill=HDR_COLOR)
        _label(draw, label, x, y - HEADER, font)
        sheet.paste(img, (x, y))

    out_dir = os.path.dirname(os.path.abspath(out_png))
    os.makedirs(out_dir, exist_ok=True)
    sheet.save(out_png)
    print(f"contact sheet: {out_png} ({CANVAS_W}x{CANVAS_H})")
    return 0


# ----------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--crop-refs",
        nargs=2,
        metavar=("IN_DIR", "OUT_DIR"),
        help="trim white borders from front/back/left/top[/right].png",
    )
    modes.add_argument(
        "--contact-sheet",
        nargs=3,
        metavar=("DIR", "NAME", "OUT_PNG"),
        help="tile <NAME>_front_34/_rear_34/_side/_top PNGs into one sheet",
    )
    p.add_argument("--thresh", type=int, default=242, help="white threshold")
    a = p.parse_args(argv)

    if a.crop_refs:
        return crop_refs(a.crop_refs[0], a.crop_refs[1], a.thresh)
    return contact_sheet(*a.contact_sheet)


if __name__ == "__main__":
    sys.exit(main())
