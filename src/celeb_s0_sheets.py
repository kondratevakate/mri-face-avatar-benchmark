"""S0 label-noise QC sheets for the PI (docs/PROTOCOL_photo_identity_spread.md, "Identity selection" step 4).

One private sheet per identity (primary 20 plus the reserve that may enter): all 40 selected photos in a 5 x 8 grid,
each tile numbered 1..40 with the age, sorted by age. the PI marks the numbers that are not the person and, per
amendment A2, the tiles with a beard or stubble (letter B).

Usage (Python env with mediapipe): python -I src/celeb_s0_sheets.py S0_DIR [N_RESERVE]
Writes S0_DIR/sheets/<index>_PRIVATE.png. Sheets never go to git or into agent prompts.
"""
import json
import os
import sys

import cv2
import numpy as np

IMDB = os.path.join(os.environ.get("DATA_ROOT", "DATA_ROOT_NOT_SET"), "datasets", "biometrics", "imdb-wiki", "version-unverified", "raw", "imdb_crop")


def main():
    s0 = sys.argv[1]
    n_res = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    sel = json.load(open(os.path.join(s0, "s0_selection_PRIVATE.json")))
    out = os.path.join(s0, "sheets")
    os.makedirs(out, exist_ok=True)
    n_prim = sel["p0"]["n_ids"]
    T = 200
    for ident in sel["identities"][:n_prim + n_res]:
        tiles = []
        for k, (p, age) in enumerate(zip(ident["photos"], ident["ages"])):
            img = cv2.imread(os.path.join(IMDB, p))
            canvas = np.full((T + 24, T, 3), 255, np.uint8)
            if img is not None:
                s = T / max(img.shape[:2])
                im = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
                canvas[24:24 + im.shape[0], :im.shape[1]] = im
            cv2.putText(canvas, f"{k + 1}  age {age}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
            tiles.append(canvas)
        while len(tiles) % 8:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        tag = "primary" if ident["primary"] else "reserve"
        head = np.full((40, grid.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{ident['index']} ({tag}): list tile numbers that are NOT this person; "
                    "add B to tiles with a beard or stubble (amendment A2)", (10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.imwrite(os.path.join(out, f"{ident['index']}_PRIVATE.png"), np.vstack([head, grid]))
    print(json.dumps({"sheets": n_prim + n_res, "dir": out}))


if __name__ == "__main__":
    main()
