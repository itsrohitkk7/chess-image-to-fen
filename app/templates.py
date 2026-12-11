"""Piece silhouette templates used to recognise pieces.

By default the templates are rendered from python-chess's built-in piece set
(the "cburnett" set, which is also lichess's default). More piece sets live in
``piece_sets/<name>/`` as transparent PNGs named ``white_P_1.png``,
``black_N_2.png`` and so on (colour, piece letter, optional number). Each file
is one silhouette; several per piece are fine, and a set needs at least one for
each of P, N, B, R, Q and K. The easy way to make them is
``python -m tools.learn_piece_set`` (see that file). They are loaded when the
server starts.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import cairosvg
import chess
import chess.svg
import cv2
import numpy as np

TILE = 64
PIECE_TYPES = "pnbrqk"
PIECE_SETS_DIR = Path(__file__).resolve().parent.parent / "piece_sets"


def _alpha_to_mask(rgba: np.ndarray) -> np.ndarray:
    """Resize an RGBA image to TILE x TILE and return its opaque area as 0/1 floats."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("piece template must be an RGBA PNG with transparency")
    alpha = cv2.resize(rgba[:, :, 3], (TILE, TILE), interpolation=cv2.INTER_AREA)
    return (alpha > 100).astype(np.float32)


def _builtin() -> dict[str, np.ndarray]:
    out = {}
    for t in PIECE_TYPES:
        svg = chess.svg.piece(chess.Piece.from_symbol(t.upper()), size=TILE)
        png = cairosvg.svg2png(bytestring=svg.encode(), output_width=TILE, output_height=TILE)
        rgba = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        out[t] = _alpha_to_mask(rgba)
    return out


_FILE = re.compile(r"^(?:white|black)_([PNBRQK])(?:_\d+)?\.png$")
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_templates() -> dict[str, list[np.ndarray]]:
    """Return {piece letter (lowercase): [mask, ...]} - every silhouette we know for it."""
    templates = {t: [m] for t, m in _builtin().items()}
    if PIECE_SETS_DIR.is_dir():
        for folder in sorted(p for p in PIECE_SETS_DIR.iterdir() if p.is_dir()):
            found: dict[str, list[np.ndarray]] = {t: [] for t in PIECE_TYPES}
            for f in sorted(folder.glob("*.png")):
                m = _FILE.match(f.name)
                if m:
                    found[m.group(1).lower()].append(_alpha_to_mask(cv2.imread(str(f), cv2.IMREAD_UNCHANGED)))
            missing = [t.upper() for t, v in found.items() if not v]
            if missing:
                log.warning("piece set %s skipped: no template for %s", folder.name, " ".join(missing))
                continue
            for t, masks in found.items():
                templates[t].extend(masks)
            log.info("loaded piece set %s", folder.name)
    return templates
