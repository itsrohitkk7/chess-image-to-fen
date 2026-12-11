"""Learn a piece set from a screenshot whose position you already know.

    python -m tools.learn_piece_set SCREENSHOT.png NAME "FEN placement" [--flipped] [--crop x,y,w,h]

The FEN placement is just the first field of a FEN, e.g. the starting position is
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR. A screenshot of the start position
contains every piece type in both colours, which is ideal. Pieces that appear
several times are averaged, so the templates are cleaner than any single piece.

--crop gives a box around the board in image pixels (x,y,w,h) if auto-detection
picks the wrong thing. Templates are written to piece_sets/NAME/ and picked up
the next time the server starts.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from app import vision
from app.templates import PIECE_SETS_DIR, TILE


def parse_placement(placement: str) -> list[list[str]]:
    rows = placement.split("/")
    if len(rows) != 8:
        raise SystemExit("The placement needs 8 ranks separated by '/'.")
    grid = []
    for row in rows:
        out: list[str] = []
        for ch in row:
            out.extend([""] * int(ch)) if ch.isdigit() else out.append(ch)
        if len(out) != 8:
            raise SystemExit(f"Rank '{row}' doesn't add up to 8 squares.")
        grid.append(out)
    return grid


def board_tiles(img: np.ndarray, crop: tuple[int, int, int] | None):
    if crop:
        x, y, s = crop
        x, y, s = vision._refine(img, x, y, s, search=0.05)
    else:
        found = vision.find_board(img)
        if found is None:
            raise SystemExit("Couldn't find the board. Pass --crop x,y,w,h around it.")
        x, y, s = found
    board = cv2.resize(img[y:y + s, x:x + s], (vision.BOARD_PX, vision.BOARD_PX), interpolation=cv2.INTER_AREA)
    return board, (x, y, s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("screenshot")
    ap.add_argument("name")
    ap.add_argument("placement")
    ap.add_argument("--flipped", action="store_true", help="black is at the bottom of the screenshot")
    ap.add_argument("--crop", help="x,y,w,h of the board in image pixels")
    args = ap.parse_args()

    img = cv2.imread(args.screenshot)
    if img is None:
        raise SystemExit(f"Can't read {args.screenshot}")
    crop = None
    if args.crop:
        x, y, w, h = (int(v) for v in args.crop.split(","))
        crop = (x, y, (w + h) // 2)

    grid = parse_placement(args.placement)
    if args.flipped:  # the screenshot shows the board turned round
        grid = [row[::-1] for row in grid[::-1]]

    board, box = board_tiles(img, crop)
    squares = vision._square_colours(board)
    found: dict[str, list[np.ndarray]] = {}
    for r in range(8):
        for c in range(8):
            sym = grid[r][c]
            if not sym:
                continue
            tile = board[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
            sil = vision._silhouette(tile, vision.tile_background(tile), squares)
            found.setdefault(sym, []).append(sil > 0)

    out = PIECE_SETS_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    missing = [s for s in "PNBRQKpnbrqk" if s not in found]
    for sym, masks in sorted(found.items()):
        # Keep a few genuinely different copies (the same piece looks slightly different
        # on different squares: sub-pixel offsets, highlights). Near-duplicates are skipped.
        kept: list[np.ndarray] = []
        for m in masks:
            if all((m & k).sum() / max(1, (m | k).sum()) < 0.95 for k in kept) and len(kept) < 4:
                kept.append(m)
        colour = "white" if sym.isupper() else "black"
        for i, m in enumerate(kept, 1):
            rgba = np.zeros((TILE, TILE, 4), np.uint8)
            rgba[:, :, :3] = 255 if sym.isupper() else 0
            rgba[:, :, 3] = m.astype(np.uint8) * 255
            cv2.imwrite(str(out / f"{colour}_{sym.upper()}_{i}.png"), rgba)
        print(f"{sym}: saw {len(masks)}, kept {len(kept)}")
    if missing:
        print("Not in this position (so not learned):", " ".join(missing))
    if any(s in missing for s in "PNBRQK") and any(s.lower() in missing for s in "pnbrqk"):
        print("Warning: some piece types have no template at all; the set won't load until they do.")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
