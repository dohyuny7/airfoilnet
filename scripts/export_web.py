"""Pack the saved models and the test airfoils for the browser demo in web/.

    .venv/bin/python scripts/export_web.py --transfer models/transfer_n100_s0.pt --lf models/lf_e600.pt

Writes web/data/weights.bin (float16, little-endian), web/data/model.json, web/data/airfoils.json, and
tests/web/check.json: PyTorch predictions that tests/web/model.test.mjs compares the JavaScript model with.
Seed 0 is used because it is the first, not because it scored best.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from airfoilnet.geometry.named import named_cst
from airfoilnet.geometry.sampling import BOUNDS, CURV_EPS, is_valid
from airfoilnet.mf.data import ALPHA_HALF, ALPHA_MID, C, LOGRE_HALF, LOGRE_MID, load_hf
from airfoilnet.mf.models import TransferNet
from airfoilnet.mf.surrogate import LFSurrogate

ROOT = Path(__file__).resolve().parents[1]
NAMED = {100000: "NACA 0012", 100001: "NACA 4412", 100002: "SD7037", 100003: "S809"}  # make_hf_cases.py order


def pack(net, blobs: list) -> dict:
    """Append the weights layer by layer: (members, n_in, n_out) matrix, then (members, n_out) bias."""
    for w, b in zip(net.w, net.b):
        blobs += [w.detach().cpu().numpy(), b.detach().cpu().numpy()]
    return {k: int(v) for k, v in net.shape.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--lf", type=Path, required=True)
    p.add_argument("--labels", type=Path, default=ROOT / "data" / "hf_labels_L3.parquet")
    p.add_argument("--out", type=Path, default=ROOT / "web" / "data")
    p.add_argument("--base64", action="store_true", help="weights.json instead of weights.bin, for hosts that refuse .bin")
    p.add_argument("--check", type=Path, default=ROOT / "tests" / "web" / "check.json")
    a = p.parse_args()
    mf, lf, blobs = TransferNet.load(a.transfer), LFSurrogate.load(a.lf), []
    meta = {
        "inputs": {"bounds": BOUNDS.tolist(), "logre": [LOGRE_MID, LOGRE_HALF], "alpha": [ALPHA_MID, ALPHA_HALF]},
        "curv_eps": CURV_EPS,
        "nets": {"mf": {"shape": pack(mf.net, blobs), "shift": mf.shift.tolist(), "scale": mf.scale.tolist(),
                        "cal": [{"p": c.p.tolist(), "s2": float(c.s2)} for c in mf.cal]},
                 "xfoil": {"shape": pack(lf.net, blobs), "shift": lf.mean.tolist(), "scale": lf.std.tolist()}}}
    a.out.mkdir(parents=True, exist_ok=True)
    a.check.parent.mkdir(parents=True, exist_ok=True)
    raw, meta["weights"] = np.concatenate([b.ravel() for b in blobs]).astype("<f2").tobytes(), "weights.bin"
    if a.base64:  # lines of 30,000 bytes, a multiple of 3, so each decodes on its own
        meta["weights"] = "weights.json"
        rows = [json.dumps(base64.b64encode(raw[i:i + 30000]).decode()) for i in range(0, len(raw), 30000)]
        raw = ("[\n" + ",\n".join(rows) + "\n]\n").encode()
    (a.out / meta["weights"]).write_bytes(raw)
    meta["bytes"] = len(raw)
    (a.out / "model.json").write_text(json.dumps(meta))

    test = load_hf(a.labels, "test", "flat")
    foils = []
    for did, g in test.groupby("design_id"):
        c = g[C].iloc[0].to_numpy(float)
        name = NAMED.get(did)
        if name:  # the coefficients in the table must be this airfoil's
            assert np.allclose(np.concatenate(named_cst(name.lower().replace(" ", ""))), c, atol=1e-6), name
        foils.append({"id": int(did), "name": name or f"Test airfoil {did}", "named": bool(name),
                      "valid": bool(is_valid(c[:7], c[7:])), "c": [round(v, 7) for v in c],
                      "rans": [{"re": float(re), "rows": [[float(r.alpha), round(r.cl, 5), round(r.cd, 7), round(r.cm, 5)]
                                                             for r in h[h.usable].sort_values("alpha").itertuples()]}
                               for re, h in g.groupby("re")]})
    foils.sort(key=lambda f: (not f["named"], f["id"]))
    (a.out / "airfoils.json").write_text("[\n" + ",\n".join(json.dumps(f) for f in foils) + "\n]\n")

    s = test.iloc[::7]
    mean, std = mf.predict(s)
    a.check.write_text(json.dumps({"c": s[C].to_numpy(float).tolist(), "re": s.re.tolist(), "alpha": s.alpha.tolist(),
                                   "mean": mean.tolist(), "std": std.tolist(), "xfoil": lf.predict(s).tolist()}))
    print(f"weights {len(raw) / 1e6:.1f} MB, {len(foils)} airfoils, {len(s)} check points")


if __name__ == "__main__":
    main()
