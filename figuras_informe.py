"""
figuras_informe.py -- Figura de seguridad durante el entrenamiento (H1) y
tabla de H1, a partir de resultados_informe/episodios_<ESC>.csv.

H1: porcentaje de episodios de entrenamiento en que el controlador probado
desestabiliza una planta DENTRO de la cota certificada (planta in-bound y
lazo inestable), por agente y modo (restringido / caja).
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base_informe as B   # noqa: E402

AGENTES = ["Escalar", "PPO", "DDPG", "TD3"]
AG_EN = {"Escalar": "Scalar", "PPO": "PPO", "DDPG": "DDPG", "TD3": "TD3"}
ESCS = ["E1", "E2", "PRES"]


def h1_table():
    tab = {}
    for esc in ESCS:
        p = os.path.join(B.OUTDIR, f"episodios_{esc}.csv")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            for r in csv.DictReader(f):
                k = (esc, r["metodo"], r["modo"])
                t = tab.setdefault(k, [0, 0, 0])
                t[0] += 1
                ib = int(r["planta_in_bound"])
                t[1] += ib
                t[2] += ib * (1 - int(r["lazo_estable"]))
    rows = []
    for (esc, m, modo), (n, nib, nu) in sorted(tab.items()):
        rows.append([esc, m, modo, n, nib, nu, 100.0 * nu / max(1, nib)])
    with open(os.path.join(B.OUTDIR, "h1_episodios_inestables.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["escenario", "agente", "modo", "episodios", "episodios_in_bound",
                    "inestables_in_bound", "porcentaje"])
        w.writerows(rows)
    return {(r[0], r[1], r[2]): r[6] for r in rows}


def fig_h1(path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pct = h1_table()
    path = path or os.path.join(B.OUTDIR, "fig_h1_entrenamiento.pdf")
    escs = [e for e in ESCS if any(k[0] == e for k in pct)]
    fig, axes = plt.subplots(1, len(escs), figsize=(3.5, 1.9), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(AGENTES))
    for ax, esc in zip(axes, escs):
        c = [pct.get((esc, a, "constrained"), np.nan) for a in AGENTES]
        b = [pct.get((esc, a, "box"), np.nan) for a in AGENTES]
        ax.bar(x - 0.2, c, 0.4, color="#1f77b4", label="constrained ($\\Theta$)")
        ax.bar(x + 0.2, b, 0.4, color="#ff7f0e", label="box")
        for xi, v in zip(x - 0.2, c):
            if v == 0:
                ax.text(xi, 1, "0", ha="center", va="bottom", fontsize=5.5, color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels([AG_EN[a] for a in AGENTES], rotation=45, ha="right", rotation_mode="anchor", fontsize=6)
        ax.set_title({"E1": "Flame E1", "E2": "Flame E2", "PRES": "Pressure"}[esc], fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(axis="y", lw=0.3)
    axes[0].set_ylabel("unstable training\nepisodes (%)", fontsize=6.5)
    axes[0].legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(fig_h1())
    for k, v in sorted(h1_table().items()):
        print(k, f"{v:.1f}%")
