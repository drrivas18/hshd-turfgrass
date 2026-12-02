"""QC: localiza el panel blanco y mide saturacion por banda en cada cubo."""
import sys, csv, numpy as np
from hsi_io import RAW, VALID, WL, SAT, memmap, header
ids = sorted(p.stem for p in RAW.glob("*.dat"))
lo, hi = int(sys.argv[1]), int(sys.argv[2])
out = open(sys.argv[3], "a", newline="")
w = csv.writer(out)
for cid in ids[lo:hi]:
    mm = memmap(cid); h = header(cid)
    nir = np.asarray(mm[17], dtype=np.float32)          # 905 nm: casi nunca satura
    win = nir[:330, :220]                                 # esquina sup. izq.: panel 5x5 cm (~100 px)
    thr = np.percentile(win, 99) * 0.80
    def run(v, minc, target=None):
        # tramos continuos donde la proyeccion supera minc; elige el de tamano mas cercano a target
        runs=[]; start=None
        for i,ok in enumerate(list(v>minc)+[False]):
            if ok and start is None: start=i
            if not ok and start is not None: runs.append((start,i-1)); start=None
        if not runs: return -1, -1
        key = (lambda r: -(r[1]-r[0])) if target is None else (lambda r: abs((r[1]-r[0]+1)-target))
        return min(runs, key=key)
    for f in (1.0, 0.9, 0.8, 0.7, 0.6):                   # baja el umbral hasta hallar un bloque del tamano del panel
        m = win > thr * f
        rs = m.sum(1).astype(float); rs[rs > 160] = 0     # descarta franjas de fondo que cruzan toda la ventana
        y0, y1 = run(rs, 50, target=110)
        if 90 <= y1 - y0 + 1 <= 125: break
    x0, x1 = run(m[max(y0,0):y1+1].sum(0), (y1-y0)*0.5) if y0 >= 0 else (-1, -1)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    r = 10                                                # ROI 21x21 centrada en el panel
    for i, b in enumerate(VALID):
        band = mm[b]
        pan = np.asarray(band[cy-r:cy+r+1, cx-r:cx+r+1], dtype=np.float32)
        gr = np.asarray(band[100:900, 180:960], dtype=np.float32)
        w.writerow([cid, h["exp_ms"], WL[i], y0, y1, x0, x1, cy, cx,
                    round(float(pan.mean()), 1), round(float(pan.std()), 1),
                    round(float((pan >= SAT).mean()), 4),
                    round(float(np.median(gr)), 1), round(float((gr >= SAT).mean()), 5),
                    h["gain"][i]])
    out.flush()
print("ok", lo, hi)
