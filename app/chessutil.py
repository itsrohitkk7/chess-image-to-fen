"""FEN / PGN / link helpers built on python-chess."""
from __future__ import annotations

from urllib.parse import quote

import chess
import chess.pgn

_STATUS_TEXT = {
    chess.Status.EMPTY: "The board is empty.",
    chess.Status.NO_WHITE_KING: "White has no king.",
    chess.Status.NO_BLACK_KING: "Black has no king.",
    chess.Status.TOO_MANY_KINGS: "There is more than one king for a side.",
    chess.Status.TOO_MANY_WHITE_PAWNS: "White has more than 8 pawns.",
    chess.Status.TOO_MANY_BLACK_PAWNS: "Black has more than 8 pawns.",
    chess.Status.PAWNS_ON_BACKRANK: "There is a pawn on the first or eighth rank.",
    chess.Status.TOO_MANY_WHITE_PIECES: "White has more than 16 pieces.",
    chess.Status.TOO_MANY_BLACK_PIECES: "Black has more than 16 pieces.",
    chess.Status.BAD_CASTLING_RIGHTS: "The castling rights don't match the king and rook squares.",
    chess.Status.INVALID_EP_SQUARE: "The en passant square is invalid.",
    chess.Status.OPPOSITE_CHECK: "The side that isn't to move is in check. Try switching the side to move.",
    chess.Status.TOO_MANY_CHECKERS: "The king is in check from too many pieces at once.",
    chess.Status.IMPOSSIBLE_CHECK: "The check on the king couldn't have happened in a real game.",
}


def grid_to_placement(grid: list[list[str]]) -> str:
    """8x8 grid (row 0 = rank 8, '' = empty) -> FEN piece placement field."""
    ranks = []
    for row in grid:
        out, empty = "", 0
        for sq in row:
            if sq:
                if empty:
                    out += str(empty)
                    empty = 0
                out += sq
            else:
                empty += 1
        if empty:
            out += str(empty)
        ranks.append(out)
    return "/".join(ranks)


def available_castling(placement: str) -> str:
    """Castling rights that the piece placement permits (king and rook on home squares)."""
    try:
        board = chess.Board(f"{placement} w KQkq - 0 1")
    except ValueError:
        return ""
    board.clean_castling_rights()
    return board.castling_xfen() if board.castling_rights else ""


def available_ep(board: chess.Board) -> list[str]:
    """Files on which an en passant capture is possible right now (e.g. ['d', 'f']).

    The target square is on the 6th rank with White to move, the 3rd with Black to move.
    A file is offered only if the opponent's pawn could just have made the double step
    (python-chess's rule) and the side to move really has a legal en passant capture.
    """
    rank = 5 if board.turn == chess.WHITE else 2
    out = []
    for f in range(8):
        sq = chess.square(f, rank)
        trial = board.copy(stack=False)
        trial.ep_square = sq
        if not trial.status() & chess.STATUS_INVALID_EP_SQUARE and trial.has_legal_en_passant():
            out.append(chess.FILE_NAMES[f])
    return out


def build_position(placement: str, turn: str = "w", castling: str = "", flipped: bool = False, ep: str = "") -> dict:
    """Validate a position and produce the FEN, PGN and site links for it.

    `flipped` only says which side the board is viewed from (it sets lichess's colour).
    `ep` is the file letter of an en passant target, or "" for none.
    """
    turn = "b" if turn == "b" else "w"
    avail = available_castling(placement)
    wanted = "".join(c for c in "KQkq" if c in castling and c in avail)

    try:
        board = chess.Board(f"{placement} {turn} {wanted or '-'} - 0 1")
    except ValueError:
        return {
            "fen": None, "valid": False, "issues": ["That piece layout isn't a well-formed position."],
            "pgn": "", "lichess_url": None, "chesscom_url": None,
            "castling": "", "castling_available": avail, "ep": "", "ep_available": [],
        }

    ep_options = available_ep(board)
    ep_file = ep if ep in ep_options else ""
    if ep_file:
        board.ep_square = chess.square(chess.FILE_NAMES.index(ep_file), 5 if board.turn == chess.WHITE else 2)

    status = board.status()
    issues = [text for flag, text in _STATUS_TEXT.items() if status & flag]
    fen = board.fen(en_passant="fen")  # keep the chosen en passant square in the FEN

    game = chess.pgn.Game()
    game.headers["Event"] = "Position from screenshot"
    game.setup(board)
    for tag in ("Site", "Date", "Round", "White", "Black"):  # placeholder "?" tags add nothing
        game.headers.pop(tag, None)
    if "FEN" in game.headers:  # conventional order: SetUp, then FEN
        game.headers.pop("FEN")
        game.headers.pop("SetUp", None)
        game.headers["SetUp"] = "1"
        game.headers["FEN"] = fen
    pgn = str(game)

    lichess = "https://lichess.org/analysis/" + fen.replace(" ", "_")
    if flipped:
        lichess += "?color=black"
    chesscom = "https://www.chess.com/analysis?fen=" + quote(fen, safe="")

    return {
        "fen": fen,
        "valid": status == chess.STATUS_VALID,
        "issues": issues,
        "pgn": pgn,
        "lichess_url": lichess,
        "chesscom_url": chesscom,
        "castling": wanted,
        "castling_available": avail,
        "ep": ep_file,
        "ep_available": ep_options,
    }
