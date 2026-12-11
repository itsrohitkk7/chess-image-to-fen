import random

import chess
import pytest
from fastapi.testclient import TestClient

from app import vision
from app.chessutil import build_position, grid_to_placement
from app.main import app
from tests.samples import THEMES, random_position, screenshot
import cv2


def placement_of(board: chess.Board) -> str:
    return board.board_fen()


def test_start_position_every_theme():
    rng = random.Random(1)
    for name in THEMES:
        img = screenshot(rng, chess.Board(), None, theme_name=name)
        r = vision.read_board(img)
        assert grid_to_placement(r.grid) == placement_of(chess.Board()), name


def test_random_positions_screenshots():
    rng = random.Random(7)
    exact, squares_ok, total_sq = 0, 0, 0
    n = 40
    for i in range(n):
        board, last = random_position(rng)
        img = screenshot(rng, board, last)
        r = vision.read_board(img)
        got = grid_to_placement(r.grid)
        want = placement_of(board)
        exact += got == want
        gb = chess.Board(f"{got} w - - 0 1")
        for sq in chess.SQUARES:
            total_sq += 1
            squares_ok += gb.piece_at(sq) == board.piece_at(sq)
    print(f"exact positions {exact}/{n}, squares {squares_ok}/{total_sq}")
    assert squares_ok / total_sq > 0.995
    assert exact >= n - 2


def test_tight_crop_and_flipped():
    rng = random.Random(3)
    board, last = random_position(rng)
    img = screenshot(rng, board, last, tight=True, flipped=True)
    r = vision.read_board(img, flipped=True)
    assert grid_to_placement(r.grid) == placement_of(board)


def test_manual_crop_is_snapped():
    rng = random.Random(11)
    board, last = random_position(rng)
    img = screenshot(rng, board, last, theme_name="green")
    auto = vision.read_board(img)
    x, y, w, h = auto.box
    sloppy = (x + 0.01, y - 0.008, w + 0.012, h + 0.012)  # a hand-drawn box, a bit off
    r = vision.read_board(img, crop=sloppy)
    assert grid_to_placement(r.grid) == placement_of(board)


def test_no_board_found():
    import numpy as np
    img = np.full((600, 800, 3), 200, np.uint8)
    with pytest.raises(vision.BoardNotFound):
        vision.read_board(img)


def test_position_api():
    client = TestClient(app)
    r = client.post("/api/position", json={"placement": chess.Board().board_fen(), "turn": "w", "castling": "KQkq"})
    body = r.json()
    assert body["valid"] and body["fen"] == chess.STARTING_FEN
    assert body["lichess_url"].startswith("https://lichess.org/analysis/rnbqkbnr/")
    assert "[FEN" not in body["pgn"]  # start position needs no FEN header
    r = client.post("/api/position", json={"placement": "4k3/8/8/8/8/8/8/4K2R", "turn": "b", "castling": "KQkq"}).json()
    assert r["fen"] == "4k3/8/8/8/8/8/8/4K2R b K - 0 1"  # only castling that is possible is kept
    assert '[SetUp "1"]' in r["pgn"] and '[FEN "4k3/8/8/8/8/8/8/4K2R b K - 0 1"]' in r["pgn"]
    bad = client.post("/api/position", json={"placement": "8/8/8/8/8/8/8/8", "turn": "w"}).json()
    assert not bad["valid"] and bad["issues"]


def test_analyze_endpoint():
    rng = random.Random(5)
    board, last = random_position(rng)
    img = screenshot(rng, board, last)
    ok, enc = cv2.imencode(".png", img)
    client = TestClient(app)
    r = client.post("/api/analyze", files={"file": ("s.png", enc.tobytes(), "image/png")})
    assert r.status_code == 200
    assert r.json()["placement"] == placement_of(board)
    bad = client.post("/api/analyze", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert bad.status_code == 400


def test_chesscom_board_fixture():
    """A real chess.com board (crop of a user screenshot). Uses the learned chesscom-default set."""
    import os
    img = cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "chesscom_board.png"))
    want = "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R"
    r = vision.read_board(img)
    assert grid_to_placement(r.grid) == want
    assert not [1 for i in range(8) for j in range(8) if r.grid[i][j] and r.confidence[i][j] < vision.LOW_CONFIDENCE]


def test_orientation_is_detected_automatically():
    """Black at the bottom is worked out without being told."""
    rng = random.Random(21)
    for flipped in (False, True):
        for _ in range(4):
            board, last = random_position(rng)
            if len(board.piece_map()) < 6:
                continue
            img = screenshot(rng, board, last, flipped=flipped)
            r = vision.read_board(img)  # no flipped argument
            assert r.flipped == flipped
            assert grid_to_placement(r.grid) == placement_of(board)


def test_flipped_chesscom_board_auto():
    import os
    import numpy as np
    img = cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "chesscom_board.png"))
    b = cv2.resize(img, (496, 496), interpolation=cv2.INTER_AREA)
    t = 62
    flip = np.zeros_like(b)
    for r in range(8):
        for c in range(8):  # move each tile to the opposite square (same colour); pieces stay upright
            flip[(7 - r) * t:(8 - r) * t, (7 - c) * t:(8 - c) * t] = b[r * t:(r + 1) * t, c * t:(c + 1) * t]
    r = vision.read_board(flip)
    assert r.flipped is True
    assert grid_to_placement(r.grid) == "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R"


def test_en_passant_options_and_fen():
    client = TestClient(app)
    # 1.e4 d5 2.e5 f5: White can capture on d6 or f6
    pl = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR"
    r = client.post("/api/position", json={"placement": pl, "turn": "w", "castling": "KQkq"}).json()
    assert r["ep_available"] == ["d", "f"] and r["ep"] == ""
    assert r["fen"] == pl + " w KQkq - 0 1"
    r = client.post("/api/position", json={"placement": pl, "turn": "w", "castling": "KQkq", "ep": "f"}).json()
    assert r["fen"] == pl + " w KQkq f6 0 1" and r["valid"]
    assert '[FEN "' + r["fen"] + '"]' in r["pgn"]
    # an option that isn't available is ignored, and it can't leak across to the other side to move
    r = client.post("/api/position", json={"placement": pl, "turn": "b", "castling": "KQkq", "ep": "f"}).json()
    assert r["ep"] == "" and r["ep_available"] == []
    r = client.post("/api/position", json={"placement": chess.Board().board_fen(), "turn": "w", "ep": "e"}).json()
    assert r["ep"] == "" and r["fen"].split()[3] == "-"
    assert client.post("/api/position", json={"placement": pl, "ep": "z"}).status_code == 422
