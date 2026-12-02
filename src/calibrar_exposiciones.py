"""Calibra los cubos de 15 y 20 ms (el panel se satura en el infrarrojo a esas exposiciones).

Metodo A' (borde transferido): R(b) = DN(b) / borde_propio(b) * rho_borde(b)
  rho_borde(b) se mide en el cubo de 10 ms de la MISMA sesion (1-2 min antes, mismo encuadre):
    infrarrojo 779-905 nm: borde/panel de ese cubo;  visible 558-747 nm: la mediana de borde/panel en 779-842 nm
    (borde gris, como en el metodo A). A 10 ms equivale exactamente al metodo A.
  El borde de cada cubo corrige la iluminacion de su propia captura.
Usa el mismo recorte, mascara, interior de bandeja y disco central que el cubo de 10 ms de la sesion.
Salida: data/interim/reducidos_4x4_<exp>ms.npz (mismas claves que reducidos_4x4.npz, mas sesion_10ms_<id>).
"""
import sys, csv, numpy as np
from pathlib import Path
from hsi_io import memmap, VALID
from calibracion import NIR, VIS, REF_BORDE, USO, panel_ref, forma_borde
ROOT = Path(__file__).resolve().parents[1]
cat = list(csv.DictReader(open(ROOT / "docs/catalogo_dataset.csv")))
F = 4
def red(a):
    h, w = a.shape[-2] // F * F, a.shape[-1] // F * F
    a = a[..., :h, :w]
    return a.reshape(a.shape[:-2] + (h // F, F, w // F, F)).mean((-3, -1))
base = np.load(ROOT / "data/interim/reducidos_4x4.npz")
for exp in sys.argv[1:]:
    out = {}
    for r in cat:
        if r["exp_ms"] != exp: continue
        cid = r["id"]; n = int(cid[1:]); id10 = f"{cid[0]}{(n - 1) // 4 * 4 + 1:04d}"
        z10 = np.load(ROOT / f"data/interim/muestras/{id10}.npz"); zc = np.load(ROOT / f"data/interim/muestras/{cid}.npz")
        p10 = panel_ref(z10["panel"]); b10 = np.median(z10["borde"].astype(np.float64), 0)
        rho = np.empty(13); rho[NIR] = b10[NIR] / p10[NIR]; rho[VIS] = np.nanmedian(b10[REF_BORDE] / p10[REF_BORDE]) * forma_borde(cid)[VIS]
        b = np.median(zc["borde"].astype(np.float64), 0)
        y0, y1, x0, x1 = np.load(ROOT / f"data/interim/reflectancia_A/{id10}.npz")["bbox"]
        c = np.asarray(memmap(cid)[VALID][:, y0:y1 + 1, x0:x1 + 1], dtype=np.float64)
        R = (c / b[:, None, None] * rho[:, None, None])[USO]
        out[f"R_{cid}"] = red(R).astype(np.float16)
        for k in ("mask", "tray", "disco"): out[f"{k}_{cid}"] = base[f"{k}_{id10}"]
        out[f"sesion_10ms_{cid}"] = np.array(id10)
        assert out[f"R_{cid}"].shape[1:] == base[f"tray_{id10}"].shape, cid
    np.savez_compressed(ROOT / f"data/interim/reducidos_4x4_{exp.split('.')[0]}ms.npz", **out)
    print(exp, len([k for k in out if k.startswith("R_")]), "cubos", flush=True)
