"""Figuras didacticas: comportamiento de cada banda en el tiempo y firma espectral de cada contaminante.

Datos: data/processed/pixeles_metodo_A_10ms.csv.gz (metodo A, 10 ms), region 'centro' de cada bandeja
(zona donde se aplico el contaminante). Estadistico: mediana y rango intercuartil de los pixeles.
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed/pixeles_metodo_A_10ms.csv.gz"
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
TAB = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results/tables"; TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})

d = pd.read_csv(DATA); d = d[(~d.saturado) & (d.region == "centro")]
B = [c for c in d if c.startswith("R_")]; WL = np.array([float(c[2:]) for c in B])
COL = {"m": "#257de0", "g": "#f47230", "d": "#00b894", "a": "#d28e05"}
NOM = {"m": "Limpio (control)", "g": "Gasolina", "d": "Thinner", "a": "Aceite de motor"}
# sesion: 'antes' (dia 0 previo) o el dia
d["sesion"] = np.where(d.estado == "pre_contaminacion", "antes", d.dia.astype(str))
ORDEN = ["antes", "0", "1", "2", "4", "5", "6", "7"]; XPOS = {s: i for i, s in enumerate(ORDEN)}
REGIONES = [(545, 575, "verde"), (640, 695, "rojo\n(clorofila)"), (700, 755, "borde\nrojo"), (760, 915, "infrarrojo cercano")]

# ---------- Figura 1: cada banda en el tiempo (pequenos multiplos) ----------
med = d.groupby(["agente", "sesion"])[B].median()
q1 = d.groupby(["agente", "sesion"])[B].quantile(0.25); q3 = d.groupby(["agente", "sesion"])[B].quantile(0.75)
fig, axs = plt.subplots(3, 4, figsize=(14, 8.6), sharex=True)
for k, (ax, b) in enumerate(zip(axs.ravel(), B)):
    for ag in "mgda":
        ses = [s for s in ORDEN if (ag, s) in med.index]
        x = [XPOS[s] for s in ses]
        y = [med.loc[(ag, s), b] for s in ses]
        lo = [q1.loc[(ag, s), b] for s in ses]; hi = [q3.loc[(ag, s), b] for s in ses]
        ax.fill_between(x, lo, hi, color=COL[ag], alpha=0.12, lw=0)
        ax.plot(x, y, color=COL[ag], lw=2, marker="o", ms=3.5)
    ax.set_title(f"{WL[k]:.0f} nm", fontsize=10, color="#333")
    ax.grid(color="#eee"); ax.set_ylim(0, None)
    ax.axvspan(-0.4, 0.4, color="#f3f3f3", zorder=0)
for ax in axs[-1]: ax.set_xticks(range(len(ORDEN)), ["antes"] + [f"d{s}" for s in ORDEN[1:]], fontsize=8)
for ax in axs[:, 0]: ax.set_ylabel("reflectancia relativa")
fig.legend([Line2D([0], [0], color=COL[a], lw=2, marker="o") for a in "mgda"], [NOM[a] for a in "mgda"],
           loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=9.5)
fig.suptitle("¿Cómo cambia cada banda con el tiempo? Mediana (línea) y rango intercuartil (sombra) del centro de cada bandeja",
             y=1.035, fontsize=11.5)
fig.text(0.5, -0.01, "Eje x: sesión de captura ('antes' = misma bandeja antes de contaminar; d0…d7 = días desde la contaminación; no hay día 3). "
         "Método A, 10 ms.", ha="center", fontsize=8.5, color="#555")
fig.tight_layout(); fig.savefig(FIG / "fig_bandas_en_el_tiempo.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_bandas_en_el_tiempo.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Figura 1b: cambio de cada banda respecto a la MISMA bandeja antes de contaminar ----------
# Referencia: sesion 'antes' de cada bandeja contaminada; para el control, su dia 0 (deriva natural).
fig, axs = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
lim = 80
for ax, ag in zip(axs, "mgda"):
    ref = med.loc[(ag, "0")] if ag == "m" else med.loc[(ag, "antes")]
    ses = [s_ for s_ in ORDEN[1:] if (ag, s_) in med.index]
    M = np.array([(med.loc[(ag, s_)].values / ref.values - 1) * 100 for s_ in ses]).T   # bandas x dias
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(M[i, j]) > 50 else "#333")
    ax.set_xticks(range(len(ses)), [f"d{s_}" for s_ in ses])
    ax.set_title(NOM[ag] + ("\n(vs. su día 0: deriva natural)" if ag == "m" else "\n(vs. la misma bandeja antes)"), fontsize=10)
axs[0].set_yticks(range(len(WL)), [f"{w:.0f} nm" for w in WL]); axs[0].set_ylabel("banda")
cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01); cb.set_label("cambio de reflectancia (%)")
fig.suptitle("Cambio de cada banda respecto a la misma bandeja antes de contaminar (rojo = refleja más, azul = refleja menos)", fontsize=11.5, y=1.04)
fig.savefig(FIG / "fig_cambio_bandas_vs_limpio.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_cambio_bandas_vs_limpio.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Figura 2: firma espectral de cada contaminante por etapa ----------
ETAPAS = [("Temprana (días 0–1)", [0, 1]), ("Media (días 2–4)", [2, 4]), ("Tardía (días 5–7)", [5, 6, 7])]
RAMPA = {"g": ["#fbb68a", "#f47230", "#a8431a"], "d": ["#7fdcc6", "#00b894", "#006b55"], "a": ["#f5c96a", "#d28e05", "#7a5302"]}
filas = []
fig, axs = plt.subplots(2, 3, figsize=(14, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.35, 1]})
for c, ag in enumerate("gda"):
    a1, a2 = axs[0, c], axs[1, c]
    for a in (a1, a2):
        for x0, x1, nm in REGIONES:
            a.axvspan(x0, x1, color="#f6f6f6", zorder=0)
    for x0, x1, nm in REGIONES:
        a1.text((x0 + x1) / 2, 0.985, nm, transform=a1.get_xaxis_transform(), ha="center", va="top", fontsize=7, color="#888")
    limpio = d[(d.agente == ag) & (d.estado == "pre_contaminacion")][B]      # misma bandeja antes de contaminar
    L_med, L_q1, L_q3 = limpio.median(), limpio.quantile(0.25), limpio.quantile(0.75)
    filas.append(dict(agente=NOM[ag], etapa="Antes de contaminar", **{f"{w:.1f}": v for w, v in zip(WL, L_med.values)}))
    a1.fill_between(WL, L_q1, L_q3, color="#9c9c9c", alpha=0.2, lw=0)
    a1.plot(WL, L_med, color="#9c9c9c", lw=2, ls="--", label="misma bandeja, antes")
    a2.axhline(0, color="#9c9c9c", lw=1.2, ls="--")
    s = d[(d.agente == ag) & (d.estado == "contaminado")]
    for (et, dias), colr in zip(ETAPAS, RAMPA[ag]):
        e = s[s.dia.isin(dias)][B]
        m_, lo, hi = e.median(), e.quantile(0.25), e.quantile(0.75)
        a1.fill_between(WL, lo, hi, color=colr, alpha=0.15, lw=0)
        a1.plot(WL, m_, color=colr, lw=2.2, marker="o", ms=3.5, label=et)
        rel = (m_.values / L_med.values - 1) * 100
        a2.plot(WL, rel, color=colr, lw=2.2, marker="o", ms=3.5)
        filas.append(dict(agente=NOM[ag], etapa=et, **{f"{w:.1f}": v for w, v in zip(WL, m_.values)}))
    a1.set_title(NOM[ag], fontsize=11.5, color=COL[ag] if ag != "a" else "#7a5302")
    a1.set_ylim(0, 0.5); a1.grid(color="#eee"); a2.grid(color="#eee"); a2.set_ylim(-100, 180)
    a1.legend(frameon=False, fontsize=8, loc="center right" if ag == "a" else "lower right")
    a2.set_xlabel("longitud de onda (nm)")
axs[0, 0].set_ylabel("reflectancia relativa (mediana)")
axs[1, 0].set_ylabel("cambio vs. antes de contaminar (%)")
fig.suptitle("Firma espectral de cada contaminante sobre césped, por etapa (método A, 10 ms, centro de la bandeja)", fontsize=12, y=1.0)
fig.text(0.5, -0.015, "Arriba: firma absoluta (línea = mediana, sombra = rango intercuartil). Abajo: firma diferencial respecto a la misma "
         "bandeja antes de contaminar. Parte del cambio tardío es deriva natural del césped (ver el control en la figura de cambio por banda).", ha="center", fontsize=8.5, color="#555")
fig.tight_layout(); fig.savefig(FIG / "fig_firma_espectral_contaminantes.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_firma_espectral_contaminantes.pdf", bbox_inches="tight"); plt.close(fig)
pd.DataFrame(filas).round(4).to_csv(TAB / "firmas_espectrales_por_etapa.csv", index=False)
print("ok")
