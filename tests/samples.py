"""Generate fake screenshots of chess positions for testing the recogniser."""
from __future__ import annotations

import random

import cairosvg
import chess
import chess.svg
import cv2
import numpy as np

THEMES = {
    "lichess-brown": {"square light": "#f0d9b5", "square dark": "#b58863",
                      "square light lastmove": "#cdd26a", "square dark lastmove": "#aaa23b"},
    "green": {"square light": "#eeeed2", "square dark": "#769656",
              "square light lastmove": "#f6f669", "square dark lastmove": "#baca2b"},
    "blue": {"square light": "#dee3e6", "square dark": "#8ca2ad",
             "square light lastmove": "#cdd26a", "square dark lastmove": "#aaa23b"},
    "purple": {"square light": "#f0f1f0", "square dark": "#8476ba",
               "square light lastmove": "#cdd26a", "square dark lastmove": "#aaa23b"},
}


def random_position(rng: random.Random) -> tuple[chess.Board, chess.Move | None]:
    board = chess.Board()
    last = None
    for _ in range(rng.randint(0, 90)):
        moves = list(board.legal_moves)
        if not moves or board.is_game_over():
            break
        last = rng.choice(moves)
        board.push(last)
    return board, last


def board_png(board, theme, size, flipped=False, lastmove=None, labels=False) -> np.ndarray:
    svg = chess.svg.board(board, size=size, coordinates=False, flipped=flipped,
                          lastmove=lastmove, colors=theme)
    png = cairosvg.svg2png(bytestring=svg.encode())
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if labels:  # tiny in-square coordinates like lichess draws
        t = size // 8
        for i, ch in enumerate("abcdefgh"):
            cv2.putText(img, ch, (i * t + t - 12, size - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
        for i in range(8):
            cv2.putText(img, str(8 - i), (size - 12, i * t + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
    return img


def screenshot(rng: random.Random, board, last, theme_name=None, tight=False, flipped=False):
    """A board dropped into a page with margins, a sidebar and some text."""
    theme = THEMES[theme_name or rng.choice(list(THEMES))]
    size = rng.randint(360, 760)
    b = board_png(board, theme, size, flipped=flipped, lastmove=last if rng.random() < 0.7 else None,
                  labels=rng.random() < 0.5)
    if tight:
        return b
    W, H = rng.randint(size + 300, 1500), rng.randint(size + 120, 1000)
    bgc = rng.choice([(38, 36, 33), (245, 245, 245), (30, 40, 55), (230, 220, 200)])
    canvas = np.full((H, W, 3), bgc, np.uint8)
    x, y = rng.randint(20, W - size - 20), rng.randint(20, H - size - 20)
    canvas[y:y + size, x:x + size] = b
    for _ in range(rng.randint(3, 8)):  # sidebar/UI clutter
        rx, ry = rng.randint(0, W - 120), rng.randint(0, H - 60)
        rw, rh = rng.randint(190, 320), rng.randint(24, 80)
        if rx < x + size and rx + rw > x and ry < y + size and ry + rh > y:
            continue  # keep clutter off the board
        col = tuple(int(v) for v in np.clip(np.array(bgc) + rng.randint(-40, 40), 0, 255))
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), col, -1)
        cv2.putText(canvas, "e4 Nf3 Bb5 O-O", (rx + 6, ry + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200) if sum(bgc) < 300 else (60, 60, 60), 1, cv2.LINE_AA)
    ok, enc = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)
