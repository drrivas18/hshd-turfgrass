"""Reflectancia espectral del borde terracota de la bandeja de control (correccion del metodo A).

Problema: el metodo A usa el borde de la bandeja como referencia gris en el visible y supone que su
reflectancia es plana (igual a la medida con el panel en 779-842 nm). Las bandejas g, d y a son negras
(borde casi gris), pero la del control (m) es terracota: refleja relativamente menos en el visible, y el
metodo A sobreestima la reflectancia visible del control.

Solucion (transferencia con un borde negro del mismo dia):
  Para un cubo c, DN_borde_c(b) = s_c * E(b) * rho_c(b), con E(b) la forma espectral de la luz solar
  (igual en capturas separadas por pocos minutos) y s_c un factor de escala que se mide con el panel en el
  infrarrojo (P_c(NIR) = s_c * E(NIR)). Entonces, con una bandeja negra k del mismo dia:
      rho_m(b) = [K_m(b) / K_k(b)] * [P_k / P_m]_NIR * rho_k(b)
  con rho_k(b) = rho_k,ref (borde negro gris, el mismo supuesto del metodo A para esas bandejas).
  Se guarda la FORMA f(b) = rho_m(b) / rho_m,ref, con rho_m,ref = mediana de K_m/P_m en 779-842 nm.
  Comprobacion: en el infrarrojo (779-905 nm) el panel no satura y rho_m(b) se mide directamente;
  la transferencia debe reproducirlo.
Salida: data/interim/forma_borde_control.csv (una fila por dia y por bandeja negra, mas la mediana final)
"""
import numpy as np, pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibracion import WL, NIR, REF_BORDE, panel_ref

ROOT = Path(__file__).resolve().parents[1]
MU = ROOT / "data/interim/muestras"
cat = pd.read_csv(ROOT / "docs/catalogo_dataset.csv"); cat = cat[cat.exp_ms == 10]
ESC = slice(9, 13)  # 810-905 nm: panel sin saturar en todos los cubos de 10 ms, para la escala


def refs(cid):
    z = np.load(MU / f"{cid}.npz")
    return panel_ref(z["panel"]), np.median(z["borde"].astype(np.float64), 0)


filas = []
for dia in sorted(cat.dia.unique()):
    m = cat[(cat.agente == "m") & (cat.dia == dia)].id.iloc[0]
    Pm, Km = refs(m)
    rho_m_ref = np.nanmedian(Km[REF_BORDE] / Pm[REF_BORDE])
    for ag in "gda":
        for k in cat[(cat.agente == ag) & (cat.dia == dia)].id:
            Pk, Kk = refs(k)
            rho_k_ref = np.nanmedian(Kk[REF_BORDE] / Pk[REF_BORDE])
            s = np.median(Pk[ESC] / Pm[ESC])                     # P_k / P_m
            rho_m = Km / Kk * s * rho_k_ref                     # supuesto: borde negro plano
            rho_m_nir_transfer = Km[NIR] / Kk[NIR] * s * (Kk[NIR] / Pk[NIR])  # usando rho_k medido en NIR
            rho_m_nir_directo = Km[NIR] / Pm[NIR]
            err = np.nanmax(np.abs(rho_m_nir_transfer / rho_m_nir_directo - 1))
            filas.append(dict(dia=dia, control=m, negra=k, rho_m_ref=rho_m_ref, rho_k_ref=rho_k_ref,
                              error_nir_max=err, **{f"f_{w:.1f}": v for w, v in zip(WL, rho_m / rho_m_ref)}))
d = pd.DataFrame(filas)
F = [c for c in d if c.startswith("f_")]
med = d[F].median()
print(d[["dia", "negra", "rho_m_ref", "rho_k_ref", "error_nir_max"]].round(3).to_string())
print("\nforma f(b) mediana:\n", med.round(3).to_string())
print("\ncoef. de variacion entre dias/bandejas (%):\n", (100 * d[F].std() / d[F].mean()).round(1).to_string())
out = pd.concat([d, pd.DataFrame([{"dia": "mediana", **med.to_dict()}])], ignore_index=True)
out.to_csv(ROOT / "data/interim/forma_borde_control.csv", index=False)
