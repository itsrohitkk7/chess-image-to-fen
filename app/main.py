"""Board to FEN: upload a chess screenshot, get a FEN, a PGN and lichess/chess.com links."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import chess
import chess.svg
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import vision
from .chessutil import build_position, grid_to_placement

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Board to FEN")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/pieces/{symbol}.svg")
def piece_svg(symbol: str) -> Response:
    """Piece artwork for the board editor (same set the recogniser is built on)."""
    if len(symbol) != 1 or symbol not in "PNBRQKpnbrqk":
        raise HTTPException(404, "Unknown piece")
    svg = chess.svg.piece(chess.Piece.from_symbol(symbol), size=90)
    return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


def _parse_crop(raw: str | None) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    try:
        x, y, w, h = (float(v) for v in raw.split(","))
    except ValueError:
        raise HTTPException(400, "crop must be four comma-separated numbers: x,y,w,h")
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
        raise HTTPException(400, "crop values must be fractions of the image between 0 and 1")
    return x, y, w, h


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    crop: str | None = Form(None),
    flipped: bool | None = Form(None),
) -> dict:
    """Read the pieces from a screenshot. `crop` (x,y,w,h as fractions) skips board detection;
    `flipped` (black at the bottom) is worked out automatically unless given."""
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "That image is over 15 MB. Try a smaller screenshot.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "That file isn't an image I can read. Try a PNG or JPG screenshot.")

    try:
        reading = vision.read_board(img, crop=_parse_crop(crop), flipped=flipped)
    except vision.BoardNotFound as e:
        raise HTTPException(422, str(e))

    low = [
        [r, c]
        for r in range(8)
        for c in range(8)
        if reading.grid[r][c] and reading.confidence[r][c] < vision.LOW_CONFIDENCE
    ]
    return {
        "grid": reading.grid,
        "confidence": reading.confidence,
        "low_confidence": low,
        "box": dict(zip("xywh", reading.box)),
        "autodetected": reading.autodetected,
        "flipped": reading.flipped,
        "grid_score": reading.grid_score,
        "warnings": reading.warnings,
        "placement": grid_to_placement(reading.grid),
    }


class PositionIn(BaseModel):
    placement: str = Field(..., max_length=100)
    turn: Literal["w", "b"] = "w"
    castling: str = Field("", max_length=4)
    flipped: bool = False
    ep: str = Field("", pattern=r"^[a-h]?$")


@app.post("/api/position")
def position(body: PositionIn) -> dict:
    """Validate a position and return its FEN, PGN and links."""
    return build_position(body.placement, body.turn, body.castling, body.flipped, body.ep)
