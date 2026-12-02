"""Reduce los cubos del metodo A (10 ms) promediando bloques de 4x4 px y anade mascara, bandeja y disco central.

Salida: data/interim/reducidos_4x4.npz con un arreglo por cubo:
  R_<id>     : (12, h, w) float16 reflectancia
  mask_<id>  : (h, w) uint8 mascara automatica (mayoria del bloque)
  tray_<id>  : (h, w) uint8 interior de la bandeja (a 40 px del borde)
  disco_<id> : (h, w) uint8 disco de radio 110 px en el centro de la bandeja (zona de aplicacion)
"""
import csv, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/interim/muestras_meta.csv"))}
cat = [r for r in csv.DictReader(open(ROOT / "docs/catalogo_dataset.csv")) if r["exp_ms"] == "10.0"]
F = 4
def red(a):
    h, w = a.shape[-2] // F * F, a.shape[-1] // F * F
    a = a[..., :h, :w]
    return a.reshape(a.shape[:-2] + (h // F, F, w // F, F)).mean((-3, -1))
out = {}
for r in cat:
    cid = r["id"]
    z = np.load(ROOT / f"data/interim/reflectancia_A/{cid}.npz"); R = z["R"].astype(np.float32); oy, ox = z["bbox"][0], z["bbox"][2]
    m = np.load(ROOT / f"data/interim/mascaras_auto/{cid}.npz")["mask"].astype(np.float32)
    mt = meta[cid]; y0, y1, x0, x1, cy, cx = [int(mt[k]) for k in ("bandeja_y0","bandeja_y1","bandeja_x0","bandeja_x1","bandeja_cy","bandeja_cx")]
    H, W = R.shape[1:]
    tray = np.zeros((H, W), np.float32); tray[y0-oy+40:y1-oy-40, x0-ox+40:x1-ox-40] = 1
    Y, X = np.ogrid[:H, :W]; disco = (((Y - (cy - oy)) ** 2 + (X - (cx - ox)) ** 2) <= 110 ** 2).astype(np.float32)
    out[f"R_{cid}"] = red(R).astype(np.float16)
    out[f"mask_{cid}"] = (red(m) > 0.5).astype(np.uint8)
    out[f"tray_{cid}"] = (red(tray) > 0.99).astype(np.uint8)
    out[f"disco_{cid}"] = (red(disco) > 0.5).astype(np.uint8)
np.savez_compressed(ROOT / "data/interim/reducidos_4x4.npz", **out)
print("ok", len(cat), out[f"R_{cat[0]['id']}"].shape)
