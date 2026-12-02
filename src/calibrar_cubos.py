"""Calibra con el metodo A los cubos completos (recorte de la bandeja) y los guarda como float16.

Salida: data/interim/reflectancia_A/<id>.npz con
  R   : (12, alto, ancho) reflectancia relativa, bandas 557.9-905.3 nm
  bbox: (y0, y1, x0, x1) del recorte en el cubo original
Usa las referencias (panel y borde) ya extraidas en data/interim/muestras/<id>.npz.
"""
import sys, csv, numpy as np
from pathlib import Path
from hsi_io import memmap, VALID
from calibracion import metodo_A, bandas, forma_borde
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/interim/reflectancia_A"; OUT.mkdir(parents=True, exist_ok=True)
meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/interim/muestras_meta.csv"))}
exp = sys.argv[1] if len(sys.argv) > 1 else "10.0"
for cid, r in sorted(meta.items()):
    if r["exp_ms"] != exp or (OUT / f"{cid}.npz").exists(): continue
    y0, y1, x0, x1 = [int(r[k]) for k in ("bandeja_y0", "bandeja_y1", "bandeja_x0", "bandeja_x1")]
    y0, y1, x0, x1 = max(y0 - 30, 0), min(y1 + 30, 1023), max(x0 - 30, 0), min(x1 + 30, 1023)
    z = np.load(ROOT / f"data/interim/muestras/{cid}.npz")
    c = np.asarray(memmap(cid)[VALID][:, y0:y1 + 1, x0:x1 + 1])
    h, w = c.shape[1:]
    R = metodo_A(c.reshape(13, -1).T, z["panel"], z["borde"], forma_borde(cid)).T.reshape(-1, h, w)
    np.savez_compressed(OUT / f"{cid}.npz", R=R.astype(np.float16), bbox=np.array([y0, y1, x0, x1]),
                        wl=bandas("A"))
    print(cid, R.shape, flush=True)
