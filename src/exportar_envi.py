"""Exporta los productos derivados de 10 ms a formato ENVI (BSQ, little-endian) para la publicacion.

Salida en release/HSHD_v2/ (dentro del proyecto):
  reflectance_10ms/<id>_refl.dat/.hdr   12 bandas float32 (558-905 nm), reflectancia relativa (metodo A)
  indices_10ms/<id>_idx.dat/.hdr        2 bandas float32: NDVI, NDRE
  masks_10ms/<id>_mask.dat/.hdr         1 banda uint8: 1 = zona danada; y application zone (banda 2)
Cada .hdr guarda 'x start'/'y start' (posicion del recorte en el cubo original de 1024 x 1024, base 1),
el cubo de origen y el metodo de calibracion.
Uso: python3 src/exportar_envi.py [id ...]   (sin argumentos: los 31 cubos; omite los ya exportados)
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INT = ROOT / "data/interim"
OUT = ROOT / "release/HSHD_v2"
WL = [557.9, 589.5, 621.1, 652.6, 684.2, 715.8, 747.4, 778.9, 810.5, 842.1, 873.7, 905.3]
FWHM = [12, 11, 13, 10, 11, 11, 11, 11, 11, 17, 16, 16]
EN = {"m": "clean control", "g": "gasoline", "d": "paint thinner", "a": "used motor oil"}
cat = pd.read_csv(ROOT / "docs/catalogo_dataset.csv")
meta = pd.read_csv(INT / "muestras_meta.csv").set_index("id")


def escribir(base, arr, dtype_code, nombres, desc, y0, x0, extra=""):
    base.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(arr).tofile(str(base) + ".dat")
    b, h, w = arr.shape
    lines = ["ENVI", f"description = {{{desc}}}", f"samples = {w}", f"lines = {h}", f"bands = {b}",
             "header offset = 0", "file type = ENVI Standard", f"data type = {dtype_code}", "interleave = bsq",
             "byte order = 0", f"x start = {x0 + 1}", f"y start = {y0 + 1}",
             "band names = {" + ", ".join(nombres) + "}"]
    open(str(base) + ".hdr", "w").write("\n".join(lines) + ("\n" + extra if extra else "") + "\n")


ids = sys.argv[1:] or list(cat[cat.exp_ms == 10].id)
for cid in ids:
    r = cat.set_index("id").loc[cid]
    if (OUT / "masks_10ms" / f"{cid}_mask.hdr").exists():
        continue
    z = np.load(INT / f"reflectancia_A/{cid}.npz")
    R = z["R"].astype(np.float32); y0, y1, x0, x1 = [int(v) for v in z["bbox"]]
    estado = {"control": "control", "pre_contaminacion": "pre-contamination", "contaminado": "contaminated"}[r.estado]
    info = (f"HSHD v2 | cube {cid} | treatment {EN[cid[0]]} | day {r.dia} | {estado} | "
            f"acquired {r.fecha} {r.hora_utc} UTC | exposure {r.exp_ms:.0f} ms")
    wl = "wavelength units = Nanometers\nwavelength = {" + ", ".join(f"{w:.1f}" for w in WL) + "}\n" \
         "fwhm = {" + ", ".join(str(f) for f in FWHM) + "}"
    escribir(OUT / "reflectance_10ms" / f"{cid}_refl", R, 4, [f"{w:.1f} nm" for w in WL],
             info + " | relative reflectance, method A (panel 779-905 nm, tray rim 558-747 nm"
             + (", terracotta-rim correction" if cid.startswith("m") else "") + ")", y0, x0, wl)
    zi = np.load(INT / f"indices_A/{cid}.npz")
    I = np.stack([zi["ndvi"].astype(np.float32), zi["ndre"].astype(np.float32)])
    escribir(OUT / "indices_10ms" / f"{cid}_idx", I, 4, ["NDVI (842/653 nm)", "NDRE (842/716 nm)"],
             info + " | vegetation indices from method-A reflectance", y0, x0)
    zm = np.load(INT / f"mascaras_auto/{cid}.npz")
    m = zm["mask"].astype(np.uint8)
    cy, cx = int(meta.loc[cid, "bandeja_cy"]), int(meta.loc[cid, "bandeja_cx"])
    Y, X = np.ogrid[:m.shape[0], :m.shape[1]]
    disco = (((Y + y0 - cy) ** 2 + (X + x0 - cx) ** 2) <= 110 ** 2).astype(np.uint8)
    escribir(OUT / "masks_10ms" / f"{cid}_mask", np.stack([m, disco]), 1,
             ["damaged area (1 = damaged)", "application zone (disc r = 110 px)"],
             info + f" | damaged-area mask: smoothed NDVI < {float(zm['umbral']):.3f} "
             "(1st percentile of the same tray before contamination), tray interior 40 px from rim", y0, x0)
    print(cid, R.shape, flush=True)
