# BoardScan

Upload a screenshot of a chess position and get:

- the **FEN**
- a **PGN** that starts from that position (a screenshot has no move history, so there are no moves)
- links to open the position on **lichess.org** and **chess.com**

You can fix any misread square on an editable board before copying anything.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000, then drop a screenshot on the page, press **Paste** (or Ctrl+V), or use **Upload**.
The board's orientation (black at the bottom) is worked out automatically.
**Flip** just views the board from the other side, like lichess's "Flip board"; the position doesn't change.
**Rotate** is for the rare case where the orientation was guessed wrong and the FEN came out upside-down.
Fix or build a position by hand: drag a piece to another square to move it (dropping onto a piece
replaces it), drag it off the board to remove it, or drag one from the palette onto a square. Clicking
a palette piece and then a square also works, and right-click clears a square. Esc cancels a drag.
Side to move, castling rights and en passant are set in the side panel. Castling boxes grey out when the
pieces rule them out, and the en passant menu only lists squares where a capture is really possible.
The sun/moon button switches between light and dark.

`cairosvg` needs the Cairo library. On Debian/Ubuntu/Kali: `sudo apt install libcairo2`.

## Tests

```bash
python -m pytest -q
```

The tests build fake screenshots (random positions, four board colour themes, sidebar clutter,
JPEG compression, last-move highlights, small in-square coordinates) and check that the FEN comes back exactly.

## How it works

| Step | File | What happens |
|------|------|--------------|
| Find the board | `app/vision.py` `find_board` | Two detectors propose square regions: contours of edges, and a lattice of 64 equal flat-coloured squares (this one survives text or buttons touching the board). Each candidate is scored on how checkerboard-like it is. |
| Snap to the grid | `_refine` | A coarse-to-fine search aligns the box so every tile corner sits on its square colour. This also cleans up a box you draw by hand. |
| Read the pieces | `read_tiles` | Each tile's square colour is taken from its corners, everything else on the tile becomes a filled silhouette, and the silhouette is matched against piece templates. White or black is decided from how bright the inside of the silhouette is. |
| FEN, PGN, links | `app/chessutil.py` | python-chess validates the position and builds the PGN. Only castling rights the piece placement allows are kept. |

Matching uses silhouettes, so it doesn't care about the board colours, only about the **piece shapes**.

## Supported piece sets

| Set | Where it comes from |
|-----|---------------------|
| lichess default (cburnett) | built in, drawn by python-chess |
| `piece_sets/chesscom-default` | learned from a real chess.com screenshot |

Recognition compares piece **shapes**, so each piece set the site draws needs its shapes known.
If your board uses a different theme and pieces come out wrong, teach it that theme from one screenshot
of a position you know (the starting position is ideal because it has every piece):

```bash
python -m tools.learn_piece_set my-screenshot.png my-theme "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
# add --flipped if black is at the bottom, or --crop x,y,w,h (pixels) if the board isn't found
```

It writes silhouettes into `piece_sets/my-theme/` and they load the next time the server starts.
Any position works as long as you give its piece placement correctly and every piece type shows up
at least once, in either colour.

## Limits

- It reads screenshots, not photos of physical boards.
- Side to move, castling and en passant can't be seen in an image. They default to white to move, every castling right the pieces allow, and no en passant; set them in the side panel.
- Arrows, circles and move dots drawn over the board can confuse it. Squares it is unsure about get an amber frame in the editor.
- Lichess pieces were tested on generated boards, and chess.com pieces on one real screenshot (resized, JPEG-compressed and flipped). Treat both as lightly tested, and teach it your theme if a piece is misread.
- The lichess and chess.com URL formats were not opened during development. Try both links once.
