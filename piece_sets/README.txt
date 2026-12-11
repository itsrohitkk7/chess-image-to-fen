Piece sets live here, one folder per set, e.g. piece_sets/my-theme/

Files are transparent PNGs named <colour>_<piece>_<number>.png, for example
white_P_1.png, white_P_2.png, black_N_1.png. Each file is one piece silhouette;
a set needs at least one for each of P, N, B, R, Q, K (either colour).

Make them with:  python -m tools.learn_piece_set --help
They are loaded when the server starts.
