"""Find a chessboard in a screenshot and read the pieces on it.

Pipeline
  1. find_board      -> locate the 8x8 grid (or use the box the user drew)
  2. refine_box      -> snap the box to the real grid lines
  3. read_tiles      -> cut into 64 tiles, work out each tile's background colour,
                        build a silhouette of whatever sits on it, and match
                        that silhouette against piece templates.

Matching is done on silhouettes, not colours, so it works across board colour
themes. Piece *colour* (white/black) is decided from how bright the inside of
the silhouette is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .templates import TILE, get_templates

BOARD_PX = TILE * 8  # the board is resampled to 512x512 before reading tiles
MAX_DETECT_DIM = 1000  # detection runs on an image no larger than this
MAX_WORK_DIM = 3000  # very large uploads are shrunk to this before anything else

EMPTY_FILL = 0.10  # silhouette covering less than this share of a tile = empty square
LOW_CONFIDENCE = 0.80  # shape similarity below this gets flagged in the UI


class BoardNotFound(Exception):
    pass


@dataclass
class BoardReading:
    grid: list[list[str]]  # 8x8, row 0 = rank 8 side; '' = empty; FEN orientation
    confidence: list[list[float]]  # 1.0 for empty squares, shape similarity for pieces
    box: tuple[float, float, float, float]  # x, y, w, h as fractions of the image
    autodetected: bool
    grid_score: float  # how checkerboard-like the chosen region is (0..1)
    flipped: bool  # True if black was judged (or told) to be at the bottom of the screenshot
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Board location
# --------------------------------------------------------------------------

def _tile_backgrounds(board: np.ndarray) -> np.ndarray:
    """Median colour of each tile's four corners, i.e. the square's own colour.

    Pieces rarely reach the corners of a square, so this ignores them.
    Returns (8, 8, 3) float32.
    """
    t = board.shape[0] // 8
    p = max(3, t // 10)
    inset = max(1, t // 32)
    out = np.zeros((8, 8, 3), np.float32)
    for r in range(8):
        for c in range(8):
            tile = board[r * t:(r + 1) * t, c * t:(c + 1) * t]
            patches = (
                tile[inset:inset + p, inset:inset + p],
                tile[inset:inset + p, t - inset - p:t - inset],
                tile[t - inset - p:t - inset, inset:inset + p],
                tile[t - inset - p:t - inset, t - inset - p:t - inset],
            )
            px = np.concatenate([q.reshape(-1, 3) for q in patches])
            out[r, c] = np.median(px, axis=0)
    return out


_PARITY = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)


def grid_score(board_img: np.ndarray) -> float:
    """0..1: how much a square crop looks like an 8x8 two-colour checkerboard."""
    small = cv2.resize(board_img, (256, 256), interpolation=cv2.INTER_AREA)
    bg = _tile_backgrounds(small)
    a, b = bg[~_PARITY], bg[_PARITY]
    ma, mb = np.median(a, axis=0), np.median(b, axis=0)
    dist = float(np.linalg.norm(ma - mb))
    if dist < 25:
        return 0.0
    ok_a = float(np.mean(np.linalg.norm(a - ma, axis=1) < 30))
    ok_b = float(np.mean(np.linalg.norm(b - mb, axis=1) < 30))
    return min(ok_a, ok_b) * min(dist, 120.0) / 120.0


def _crop_square(img: np.ndarray, x: int, y: int, s: int) -> np.ndarray | None:
    h, w = img.shape[:2]
    if s < 16 or x < 0 or y < 0 or x + s > w or y + s > h:
        return None
    return img[y:y + s, x:x + s]


def _candidates(small: np.ndarray) -> list[tuple[int, int, int]]:
    """Square-ish regions that might be the board, as (x, y, size)."""
    h, w = small.shape[:2]
    found: set[tuple[int, int, int]] = set()
    if 0.97 <= w / h <= 1.03:
        found.add((0, 0, min(w, h)))  # the screenshot may already be a tight crop

    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    min_side = max(100, int(0.15 * min(w, h)))
    for lo, hi in ((20, 60), (40, 120), (80, 200)):
        edges = cv2.Canny(gray, lo, hi)
        for k in (3, 5, 9):
            blob = cv2.dilate(edges, np.ones((k, k), np.uint8))
            contours, _ = cv2.findContours(blob, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                if cw < min_side or ch < min_side:
                    continue
                if not 0.93 <= cw / ch <= 1.07:
                    continue
                s = (cw + ch) // 2
                found.add((x, y, s))
                found.add((x + k // 2, y + k // 2, s - k + 1))  # undo dilation growth
    found.update(_lattice_candidates(small))
    return list(found)


def _lattice_candidates(small: np.ndarray) -> list[tuple[int, int, int]]:
    """Find boards from their squares: flat-coloured blobs of equal size on a regular lattice.

    Robust to things touching the board's outline (text, buttons, arrows), which
    can merge with the outline and defeat plain contour finding.
    """
    h, w = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.dilate(cv2.Canny(gray, 30, 90), np.ones((3, 3), np.uint8))
    flat = (edges == 0).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(flat, connectivity=4)

    max_side = 0.2 * min(h, w)
    blobs = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (14 <= bw <= max_side and 14 <= bh <= max_side):
            continue
        if not 0.85 <= bw / bh <= 1.18 or area < 0.45 * bw * bh:
            continue
        blobs.append((x + bw / 2.0, y + bh / 2.0, (bw + bh) / 2.0))
    if len(blobs) < 12:
        return []

    sizes = np.array([b[2] for b in blobs])
    # most common blob size (3% wide bins)
    bins = np.round(np.log(sizes) / 0.03).astype(int)
    modal = np.bincount(bins - bins.min()).argmax() + bins.min()
    size = float(np.exp(modal * 0.03))
    pts = np.array([(cx, cy) for cx, cy, s in blobs if abs(s - size) <= 0.12 * size])
    if len(pts) < 12:
        return []

    # lattice pitch = typical centre-to-centre distance between side-by-side squares
    dx = pts[:, None, 0] - pts[None, :, 0]
    dy = pts[:, None, 1] - pts[None, :, 1]
    side = (np.abs(dy) < 0.3 * size) & (dx > 0.9 * size) & (dx < 1.5 * size)
    if side.sum() < 8:
        return []
    pitch = float(np.median(dx[side]))

    best_ref, best_count = None, 0
    for r in range(len(pts)):
        ix, iy = (pts[:, 0] - pts[r, 0]) / pitch, (pts[:, 1] - pts[r, 1]) / pitch
        on = (np.abs(ix - np.round(ix)) < 0.2) & (np.abs(iy - np.round(iy)) < 0.2) \
            & (np.abs(ix) < 8) & (np.abs(iy) < 8)
        if on.sum() > best_count:
            best_ref, best_count = r, int(on.sum())
    if best_ref is None or best_count < 12:
        return []

    ref = pts[best_ref]
    ix, iy = (pts[:, 0] - ref[0]) / pitch, (pts[:, 1] - ref[1]) / pitch
    on = (np.abs(ix - np.round(ix)) < 0.2) & (np.abs(iy - np.round(iy)) < 0.2) \
        & (np.abs(ix) < 8) & (np.abs(iy) < 8)
    ii, jj = np.round(ix[on]).astype(int), np.round(iy[on]).astype(int)
    if ii.max() - ii.min() > 7 or jj.max() - jj.min() > 7:
        return []

    out = []
    for ox in range(int(ii.max()) - 7, int(ii.min()) + 1):
        for oy in range(int(jj.max()) - 7, int(jj.min()) + 1):
            x0 = ref[0] + ox * pitch - pitch / 2
            y0 = ref[1] + oy * pitch - pitch / 2
            out.append((int(round(x0)), int(round(y0)), int(round(8 * pitch))))
    return out


def _dominant_colour(pixels: np.ndarray) -> np.ndarray:
    """Most common colour in an (N,3) array (16-level histogram, then averaged)."""
    q = (pixels >> 4).astype(np.int32)
    key = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    top = np.bincount(key, minlength=4096).argmax()
    centre = np.array([(top >> 8) & 15, (top >> 4) & 15, top & 15], np.float32) * 16 + 8
    near = pixels[np.linalg.norm(pixels.astype(np.float32) - centre, axis=1) < 30]
    return near.mean(axis=0) if len(near) else centre


def tile_background(tile: np.ndarray) -> np.ndarray:
    """A tile's own square colour: the most common colour in a ring near its edge.

    Pieces sit in the middle of the square, so the ring is nearly all square colour,
    whereas the most common colour of the whole tile can be a big black piece.
    The outermost few pixels are skipped (neighbouring squares and outlines leak in there).
    """
    n = tile.shape[0]
    idx = np.arange(n)
    edge = np.minimum(idx, n - 1 - idx)
    d = np.minimum(edge[:, None], edge[None, :])
    ring = (d >= max(2, n // 20)) & (d <= max(4, n // 5))
    return _dominant_colour(tile[ring])


def _square_colours(crop: np.ndarray) -> np.ndarray:
    """The two square colours of a roughly-aligned board crop, as a (2,3) array.

    Row 0 belongs to squares where (rank+file) is even in crop coordinates (the
    top-left square counts as even), row 1 to the others. Works even when the
    crop is a few pixels off, unlike sampling at exact tile corners.
    """
    small = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    c1 = _dominant_colour(small)
    rest = small[np.linalg.norm(small.astype(np.float32) - c1, axis=1) > 40]
    c2 = _dominant_colour(rest) if len(rest) > 500 else c1
    # which colour sits on the even squares? vote over the 64 tiles
    tiles = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
    agree = 0
    for r in range(8):
        for c in range(8):
            px = tiles[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32].reshape(-1, 3).astype(np.float32)
            n1 = int((np.linalg.norm(px - c1, axis=1) < 35).sum())
            n2 = int((np.linalg.norm(px - c2, axis=1) < 35).sum())
            is_c1 = n1 >= n2
            agree += 1 if is_c1 == ((r + c) % 2 == 0) else -1
    return np.stack([c1, c2]) if agree >= 0 else np.stack([c2, c1])


def _refine(img: np.ndarray, x: int, y: int, s: int, search: float = 0.03) -> tuple[int, int, int]:
    """Snap a box onto the real board.

    The objective is how well the colours sampled at every tile's four corners
    agree with the board's two square colours. It peaks when the 8x8 grid lines
    up with the squares and, unlike edge strength, isn't fooled by piece outlines.
    A coarse search within +/- `search` (fraction of board size) is followed by
    hill-climbing down to single pixels.
    """
    h, w = img.shape[:2]
    first = _crop_square(img, *(max(0, min(v, lim)) for v, lim in ((x, w - s), (y, h - s), (s, s))))
    if first is None:
        return x, y, s
    cls = _square_colours(first)
    cls_grid = np.where(_PARITY[:, :, None], cls[1], cls[0])[:, :, None, :]  # (8,8,1,3)
    imgf = img.astype(np.float32)

    def score(px: int, py: int, sx: int, sy: int, patch: float) -> float:
        """Share of corner-patch pixels that match their square's colour."""
        if sx < 64 or sy < 64 or px < 0 or py < 0 or px + sx > w or py + sy > h:
            return -1.0
        tx, ty = sx / 8.0, sy / 8.0
        p = max(3, int(min(tx, ty) * patch))
        rows = np.round(py + np.arange(8)[:, None] * ty + np.array([1, ty - 1 - p])[None, :]).astype(int)
        cols = np.round(px + np.arange(8)[:, None] * tx + np.array([1, tx - 1 - p])[None, :]).astype(int)
        span = np.arange(0, p, max(1, p // 6))  # at most ~6 samples per side keeps this fast
        ry = (rows[:, :, None] + span)[:, None, :, None, :, None]
        cx = (cols[:, :, None] + span)[None, :, None, :, None, :]
        pix = imgf[ry, cx].reshape(8, 8, -1, 3)
        return float(np.mean(np.linalg.norm(pix - cls_grid, axis=-1) < 35))

    # Horizontal alignment (x, width) and vertical alignment (y, height) barely
    # depend on each other, so each is searched exhaustively in a small window,
    # coarse to fine, alternating between the two axes. Wide corner patches make
    # the objective a smooth ramp at first; small patches give pixel accuracy.
    limit = max(8, int(round(search * s)))
    coarse = max(2, int(0.35 * s / 8 / 3))
    stages = ((0.35, coarse, limit, 2 * limit), (0.22, max(2, coarse // 2), 2 * coarse, 2 * coarse),
              (0.12, 1, 3, 3))
    px, py, sx, sy = x, y, s, s
    for _ in range(2):
        for axis in "xy":
            for patch, step, rp, rs in stages:
                best, best_args = -2.0, None
                for dp in range(-rp, rp + 1, step):
                    for ds in range(-rs, rs + 1, step):
                        if axis == "x":
                            args = (px + dp, py, sx + ds, sy)
                        else:
                            args = (px, py + dp, sx, sy + ds)
                        sc = score(*args, patch)
                        if sc > best + 1e-9:
                            best, best_args = sc, args
                if best_args is not None:
                    px, py, sx, sy = best_args
    return px, py, int(round((sx + sy) / 2))


def find_board(img: np.ndarray) -> tuple[int, int, int] | None:
    """Locate the board automatically. Returns (x, y, size) in image pixels."""
    h, w = img.shape[:2]
    scale = min(1.0, MAX_DETECT_DIM / max(h, w))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img

    best, best_key = None, (0.0, 0)
    for x, y, s in _candidates(small):
        crop = _crop_square(small, x, y, s)
        if crop is None:
            continue
        sc = grid_score(crop)
        if sc < 0.45:
            continue
        key = (round(sc, 2), s)
        if key > best_key:
            best, best_key = (x, y, s), key
    if best is None:
        return None
    x, y, s = (int(round(v / scale)) for v in best)
    return _refine(img, x, y, s)


# --------------------------------------------------------------------------
# Reading the pieces
# --------------------------------------------------------------------------

def _silhouette(tile: np.ndarray, bg: np.ndarray, squares: np.ndarray | None = None) -> np.ndarray:
    """Filled mask (uint8 0/255) of everything on the tile that isn't square colour.

    bg      - this tile's own background colour (it may be a highlighted square)
    squares - the board's two square colours; pixels close to either also count as
              background, which erases coordinate labels drawn in the other colour
    """
    px = tile.astype(np.float32)
    dist = np.linalg.norm(px - bg, axis=2)
    keep = dist > 40
    if squares is not None:
        for colour in squares:
            keep &= np.linalg.norm(px - colour, axis=2) > 28
    mask = keep.astype(np.uint8) * 255
    # Ignore a thin margin: a grid that is a pixel off lets slivers of the neighbouring
    # square (or a drawn outline) leak in along the tile edge, and joined up they look
    # like one big piece. Real pieces never touch the edge of their square.
    m = max(2, tile.shape[0] // 20)
    mask[:m, :] = 0
    mask[-m:, :] = 0
    mask[:, :m] = 0
    mask[:, -m:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    min_area = 0.04 * tile.shape[0] * tile.shape[1]  # drops stray specks and move dots
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(out, [cnt], -1, 255, thickness=cv2.FILLED)
    # shave off thin slivers (leftovers of coordinate letters touching a piece)
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def _match(sil: np.ndarray) -> tuple[str, float, float]:
    """Best piece type for a silhouette: (letter, similarity, margin over runner-up)."""
    pad = 4
    padded = cv2.copyMakeBorder((sil > 0).astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    scores: dict[str, float] = {}
    for letter, masks in get_templates().items():
        best = 0.0
        for tpl in masks:
            res = cv2.matchTemplate(padded, tpl, cv2.TM_CCORR_NORMED)
            best = max(best, float(res.max()))
        scores[letter] = best
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[0][0], ranked[0][1], ranked[0][1] - ranked[1][1]


def _is_white(tile: np.ndarray, sil: np.ndarray) -> bool:
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    inner = cv2.erode(sil, np.ones((3, 3), np.uint8), iterations=3) > 0
    if inner.sum() < 20:
        inner = sil > 0
    return float(np.median(gray[inner])) > 140


def read_tiles(board: np.ndarray) -> tuple[list[list[str]], list[list[float]]]:
    board = cv2.resize(board, (BOARD_PX, BOARD_PX), interpolation=cv2.INTER_AREA)
    squares = _square_colours(board)
    grid = [[""] * 8 for _ in range(8)]
    conf = [[1.0] * 8 for _ in range(8)]
    for r in range(8):
        for c in range(8):
            tile = board[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
            sil = _silhouette(tile, tile_background(tile), squares)
            if (sil > 0).mean() < EMPTY_FILL:
                continue
            letter, sim, margin = _match(sil)
            grid[r][c] = letter.upper() if _is_white(tile, sil) else letter
            conf[r][c] = round(min(sim, sim if margin > 0.04 else sim - 0.1), 3)
    return grid, conf


def guess_flipped(grid: list[list[str]]) -> bool:
    """Is black at the bottom? Looks at where each side's pieces sit on the screen.

    `grid` is in screenshot orientation (row 0 = top of the screenshot). In a normal
    game White's pawns, king and pieces on average sit lower on the screen than
    Black's; each of those three comparisons casts a vote. A tie means "not flipped".
    """
    def rows(pred):
        return [r for r in range(8) for c in range(8) if grid[r][c] and pred(grid[r][c])]

    def vote(white: list[int], black: list[int]) -> int:
        if not white or not black:
            return 0
        d = sum(white) / len(white) - sum(black) / len(black)
        return (d > 0) - (d < 0)  # +1: white is lower on screen, as in a normal view

    votes = vote(rows(lambda s: s == "P"), rows(lambda s: s == "p"))
    votes += vote(rows(lambda s: s == "K"), rows(lambda s: s == "k"))
    votes += vote(rows(str.isupper), rows(str.islower))
    return votes < 0


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def read_board(
    img: np.ndarray,
    crop: tuple[float, float, float, float] | None = None,
    flipped: bool | None = None,
) -> BoardReading:
    """Read a position from a screenshot.

    crop    - optional (x, y, w, h) as fractions of the image, e.g. a box the user drew.
    flipped - True if black is at the bottom of the screenshot; None to work it out.
    """
    h, w = img.shape[:2]
    if max(h, w) > MAX_WORK_DIM:
        f = MAX_WORK_DIM / max(h, w)
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    warnings: list[str] = []
    if crop is not None:
        cx, cy, cw, ch = crop
        s = int(round((cw * w + ch * h) / 2))
        x = int(round(cx * w))
        y = int(round(cy * h))
        s = max(16, min(s, w, h))
        x = max(0, min(x, w - s))
        y = max(0, min(y, h - s))
        x, y, s = _refine(img, x, y, s, search=0.05)
        auto = False
    else:
        found = find_board(img)
        if found is None:
            raise BoardNotFound(
                "Couldn't find a board in this image. Drag a box around the board to point me at it."
            )
        x, y, s = found
        auto = True

    crop_img = _crop_square(img, x, y, s)
    if crop_img is None:  # refinement pushed it out of bounds; fall back
        x, y = max(0, min(x, w - s)), max(0, min(y, h - s))
        crop_img = img[y:y + s, x:x + s]
    gscore = grid_score(crop_img)
    if gscore < 0.35:
        warnings.append("This region doesn't look much like an 8×8 board. Check the box.")

    grid, conf = read_tiles(crop_img)
    if flipped is None:
        flipped = guess_flipped(grid)
    if flipped:
        grid = [row[::-1] for row in grid[::-1]]
        conf = [row[::-1] for row in conf[::-1]]

    return BoardReading(
        grid=grid,
        confidence=conf,
        box=(x / w, y / h, s / w, s / h),
        autodetected=auto,
        grid_score=round(gscore, 3),
        flipped=flipped,
        warnings=warnings,
    )
