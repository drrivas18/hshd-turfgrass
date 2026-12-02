"""Extrae muestras de pixeles (DN crudos, 13 bandas validas) de cada cubo.

Regiones por cubo:
  centro   : disco de radio 110 px en el centro de la bandeja (zona de aplicacion del contaminante)
  esquinas : 4 cuadrados de 90 px dentro de la bandeja, lejos del centro
  panel    : ROI 21x21 en el panel blanco (detectado automaticamente)
  borde    : anillo oscuro (borde plastico de la bandeja) justo fuera del cesped
Salida: data/interim/muestras/<id>.npz + data/interim/muestras_meta.csv
"""
import csv, sys, numpy as np
from pathlib import Path
from hsi_io import RAW, VALID, WL, memmap, header
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "interim" / "muestras"; OUT.mkdir(parents=True, exist_ok=True)
qc = {}
for r in csv.DictReader(open(ROOT / "results/tables/qc_saturacion.csv")):
    qc[r["id"]] = (int(r["pan_cy"]), int(r["pan_cx"]))
rng = np.random.default_rng(42)
N = 3000

def longest_run(v):
    best=(0,-1,-1); s=None
    for i,ok in enumerate(list(v)+[False]):
        if ok and s is None: s=i
        if not ok and s is not None:
            if i-s>best[0]: best=(i-s,s,i-1)
            s=None
    return best[1], best[2]

def sample(cube, mask, n):
    ys, xs = np.nonzero(mask)
    k = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
    return cube[:, ys[k], xs[k]].T, ys[k], xs[k]

ids = sorted(p.stem for p in RAW.glob("*.dat"))
BBOX = {}
lo, hi = int(sys.argv[1]), int(sys.argv[2])
meta = open(ROOT / "data/interim/muestras_meta.csv", "a", newline=""); w = csv.writer(meta)
for cid in ids[lo:hi]:
    mm = memmap(cid); h = header(cid)
    c = np.asarray(mm[VALID], dtype=np.float32)          # 13 x 1024 x 1024
    nir = c[10]                                           # 842.1 nm
    ses = (cid[0], (int(cid[1:]) - 1) // 4)               # 4 cubos seguidos = misma sesion (10,15,20,25 ms)
    vis = c[1]                                            # 557.9 nm: el fondo blanco esta casi saturado
    if ses not in BBOX:                                   # se detecta en el cubo de 10 ms (fondo sin saturar)
        t = vis < 0.55 * np.percentile(vis, 99)           # bandeja (cesped + borde) frente al fondo claro
        rows = t[:, 150:900].mean(1) > 0.6; y0, y1 = longest_run(rows)
        cols = t[y0:y1 + 1].mean(0) > 0.6;  x0, x1 = longest_run(cols)
        y1 = min(y1, y0 + (x1 - x0) + 10)                 # la bandeja es cuadrada
        BBOX[ses] = (y0 + 20, y1 - 20, x0 + 20, x1 - 20)  # quita el borde plastico (~20 px)
    y0, y1, x0, x1 = BBOX[ses]
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    Y, X = np.ogrid[:1024, :1024]
    centro = (Y - cy) ** 2 + (X - cx) ** 2 <= 110 ** 2
    esq = np.zeros_like(centro)
    for yy in (y0 + 40, y1 - 130):
        for xx in (x0 + 40, x1 - 130):
            esq[yy:yy + 90, xx:xx + 90] = True
    ring = np.zeros_like(centro)
    ring[max(y0-22,0):y1+23, max(x0-22,0):x1+23] = True
    ring[y0-4:y1+5, x0-4:x1+5] = False
    ring &= nir < np.percentile(nir[ring], 40)            # parte oscura = plastico del borde
    py, px = qc[cid]
    panel = c[:, py-10:py+11, px-10:px+11].reshape(13, -1).T
    Xc, yc_, xc_ = sample(c, centro, N); Xe, ye_, xe_ = sample(c, esq, N); Xb, _, _ = sample(c, ring, N)
    np.savez_compressed(OUT / f"{cid}.npz",
        centro=Xc.astype(np.uint16), centro_yx=np.c_[yc_, xc_].astype(np.int16),
        esquinas=Xe.astype(np.uint16), esquinas_yx=np.c_[ye_, xe_].astype(np.int16),
        borde=Xb.astype(np.uint16), panel=panel.astype(np.uint16),
        wl=WL, gain=h["gain"], exp_ms=h["exp_ms"])
    w.writerow([cid, h["exp_ms"], h["acq"], y0, y1, x0, x1, cy, cx, py, px, int(ring.sum())])
    meta.flush()
print("ok", lo, hi)
