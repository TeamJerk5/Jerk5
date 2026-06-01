"""Extract SMPL-X faces (triangle topology) from the licensed model zip.

Only `f` (faces) is needed — NLF already provides posed vertices. Produces
``smplx_faces.npy`` next to this script (gs_dual.py reads it by default).

Usage: env.bat extract_faces.py --zip <SMPL-X model zip> [--out <dir>]
"""
import argparse
import os
import zipfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True,
                help="SMPL-X model zip (licensed; download from smpl-x.is.tue.mpg.de)")
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)),
                help="output dir for smplx_faces.npy (default: this script's dir)")
args = ap.parse_args()

zf = zipfile.ZipFile(args.zip)
names = zf.namelist()
cand = [n for n in names if n.lower().endswith(".npz") and "smplx" in n.lower()
        and "neutral" in n.lower()]
if not cand:
    cand = [n for n in names if n.lower().endswith(".npz") and "smplx" in n.lower()]
assert cand, "no SMPLX npz found in zip"
name = cand[0]
print("using:", name)

npz_path = os.path.join(args.out, "SMPLX_NEUTRAL.npz")
with open(npz_path, "wb") as fo:
    fo.write(zf.read(name))

d = np.load(npz_path, allow_pickle=True)
faces = np.asarray(d["f"]).astype(np.int64)
print("faces:", faces.shape, faces.dtype, "min", int(faces.min()), "max", int(faces.max()))

out_path = os.path.join(args.out, "smplx_faces.npy")
np.save(out_path, faces)
print("saved:", out_path)
