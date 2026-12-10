"""
estadistica_iia.py -- Analisis estadistico para el trabajo final de
Investigacion en IA: RL con exploracion restringida (conjunto admisible) vs
RL con exploracion en caja (sin restriccion). Solo lee CSV ya generados.

Pruebas (alpha = 0.05):
  T1  Seguridad en entrenamiento: proporcion de episodios con planta dentro
      de la cota y lazo inestable. H0: p_restr = p_caja. Test exacto de Fisher
      (bilateral; valido con conteos 0, donde chi-cuadrado no lo es) e IC 95 %
      de Clopper-Pearson para cada proporcion.
  T2  Estabilidad en evaluacion: proporcion de pares (corrida, planta) estables
      en los conjuntos fijos dentro de la cota. Fisher + Clopper-Pearson.
  T3  Desempeno (pareado por planta): ISE de cada planta = mediana sobre las
      10 semillas, inestable = +inf. H0: la mediana de las diferencias
      restringido - caja es 0. Wilcoxon de rangos con signo (no se asume
      normalidad: el ISE tiene colas pesadas). Correccion de Bonferroni por
      las 12 comparaciones (4 agentes x 3 escenarios).
Salidas: resultados_iia/*.csv y fig_h1_ic.pdf
  T4  RL restringido vs. MPC (pareado por planta, conjuntos dentro de la
      cota): Wilcoxon de rangos con signo sobre ISE_RL - ISE_MPC, con ISE_RL
      = mediana sobre las 10 semillas (usado en H2 del informe).
"""
import os
import csv
import numpy as np
from scipy.stats import fisher_exact, wilcoxon, beta

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "resultados_informe")
OUT = os.path.join(HERE, "resultados_informe", "estadistica")
ESC = ["E1", "E2", "PRES"]
IN_SET = {"E1": "E1_in", "E2": "E2_in", "PRES": "PRES_in"}
AG = ["Escalar", "PPO", "DDPG", "TD3"]
ALPHA = 0.05


def cp_ic(k, n, a=ALPHA):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def fisher(k1, n1, k2, n2):
    return fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]


def fmt_p(p):
    return "< 1e-300" if p == 0 else f"{p:.2e}"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def t1():
    cnt = {}
    for esc in ESC:
        for r in read(os.path.join(RES, f"episodios_{esc}.csv")):
            if r["planta_in_bound"] != "1":
                continue
            for key in ((esc, r["metodo"], r["modo"]), (esc, "TODOS", r["modo"])):
                c = cnt.setdefault(key, [0, 0])
                c[0] += 1 - int(r["lazo_estable"])
                c[1] += 1
    rows = []
    for esc in ESC:
        for ag in AG + ["TODOS"]:
            kr, nr = cnt[(esc, ag, "constrained")]
            kb, nb = cnt[(esc, ag, "box")]
            p = fisher(kr, nr, kb, nb)
            rows.append([esc, ag, kr, nr, *cp_ic(kr, nr), kb, nb, *cp_ic(kb, nb), p])
    kr = sum(cnt[(e, "TODOS", "constrained")][0] for e in ESC)
    nr = sum(cnt[(e, "TODOS", "constrained")][1] for e in ESC)
    kb = sum(cnt[(e, "TODOS", "box")][0] for e in ESC)
    nb = sum(cnt[(e, "TODOS", "box")][1] for e in ESC)
    rows.append(["TOTAL", "TODOS", kr, nr, *cp_ic(kr, nr), kb, nb, *cp_ic(kb, nb),
                 fisher(kr, nr, kb, nb)])
    hdr = ["escenario", "agente", "inest_restr", "n_restr", "ic_lo_restr", "ic_hi_restr",
           "inest_caja", "n_caja", "ic_lo_caja", "ic_hi_caja", "p_fisher"]
    _save("T1_seguridad_entrenamiento.csv", hdr, rows)
    print("\n== T1 Seguridad en entrenamiento (episodios in-bound con lazo inestable)")
    for r in rows:
        if r[1] == "TODOS":
            print(f"  {r[0]:5s} restr {r[2]}/{r[3]} (IC95 {100*r[4]:.3f}-{100*r[5]:.3f}%)  "
                  f"caja {r[6]}/{r[7]} = {100*r[6]/r[7]:.1f}% (IC95 {100*r[8]:.1f}-{100*r[9]:.1f}%)"
                  f"  p={fmt_p(r[10])}")
    return rows


def _eval(esc):
    """dict (metodo, modo) -> matriz [semilla x planta] de ISE (inf si inestable)."""
    d = {}
    for r in read(os.path.join(RES, f"eval_RL_{esc}.csv")):
        if r["conjunto"] != IN_SET[esc]:
            continue
        v = float(r["ISE"]) if r["estable"] == "1" else np.inf
        d.setdefault((r["metodo"], r["modo"]), {}).setdefault(int(r["semilla"]), {})[int(r["planta"])] = v
    out = {}
    for k, seeds in d.items():
        S = sorted(seeds)
        P = sorted(seeds[S[0]])
        out[k] = np.array([[seeds[s][p] for p in P] for s in S])
    return out


def t2_t3():
    rows2, rows3 = [], []
    m = 4 * len(ESC)
    for esc in ESC:
        E = _eval(esc)
        # T2: estabilidad en evaluacion, agregada sobre agentes
        Ar = np.concatenate([E[(a, "constrained")].ravel() for a in AG])
        Ab = np.concatenate([E[(a, "box")].ravel() for a in AG])
        kr, nr = int(np.sum(~np.isfinite(Ar))), Ar.size
        kb, nb = int(np.sum(~np.isfinite(Ab))), Ab.size
        rows2.append([esc, kr, nr, *cp_ic(kr, nr), kb, nb, *cp_ic(kb, nb), fisher(kr, nr, kb, nb)])
        # T3: Wilcoxon pareado por planta
        for a in AG:
            r = np.median(E[(a, "constrained")], axis=0)
            b = np.median(E[(a, "box")], axis=0)
            fin = np.isfinite(np.concatenate([r, b]))
            cap = 10 * np.max(np.concatenate([r, b])[fin]) if fin.any() else 1.0
            rc, bc = np.where(np.isfinite(r), r, cap), np.where(np.isfinite(b), b, cap)
            d = rc - bc
            if np.all(d == 0):
                p, stat = 1.0, 0.0
            else:
                stat, p = wilcoxon(rc, bc, zero_method="wilcox", alternative="two-sided")
            gana_r = int(np.sum(d < 0))
            gana_b = int(np.sum(d > 0))
            rows3.append([esc, a, float(np.median(r)), float(np.median(b)),
                          float(np.median(d)), gana_r, gana_b, int(np.sum(~np.isfinite(b))),
                          stat, p, min(1.0, p * m)])
    _save("T2_estabilidad_evaluacion.csv",
          ["escenario", "inest_restr", "n_restr", "ic_lo_restr", "ic_hi_restr",
           "inest_caja", "n_caja", "ic_lo_caja", "ic_hi_caja", "p_fisher"], rows2)
    _save("T3_wilcoxon_ISE.csv",
          ["escenario", "agente", "ISE_mediano_restr", "ISE_mediano_caja",
           "mediana_dif_restr_menos_caja", "plantas_mejor_restr", "plantas_mejor_caja",
           "plantas_caja_inestable", "W", "p", "p_bonferroni"], rows3)
    print("\n== T2 Estabilidad en evaluacion (pares corrida x planta, in-bound)")
    for r in rows2:
        print(f"  {r[0]:5s} restr inestables {r[1]}/{r[2]} (IC95 0-{100*r[4]:.3f}%)  "
              f"caja {r[5]}/{r[6]} = {100*r[5]/r[6]:.1f}% (IC95 {100*r[7]:.1f}-{100*r[8]:.1f}%)  p={fmt_p(r[9])}")
    print("\n== T3 Wilcoxon pareado por planta (ISE, mediana sobre semillas; inestable = inf)")
    for r in rows3:
        mb = "inf" if not np.isfinite(r[3]) else f"{r[3]:.2f}"
        print(f"  {r[0]:5s} {r[1]:8s} ISE restr {r[2]:7.2f}  caja {mb:>7s}  dif.med {r[4]:+8.3f}  "
              f"mejor restr/caja {r[5]:3d}/{r[6]:3d} (caja inest {r[7]:3d})  p={fmt_p(r[9])}  "
              f"p_bonf={fmt_p(r[10])}")
    return rows2, rows3


def fig(rows1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    tit = {"E1": "Llama E1 (sin cert. retardo)", "E2": "Llama E2 (retardo cert.)",
           "PRES": "Presión (inestable)"}
    lab = {"Escalar": "Escalar", "PPO": "PPO", "DDPG": "DDPG", "TD3": "TD3"}
    x = np.arange(4)
    for ax, esc in zip(axes, ESC):
        R = [r for r in rows1 if r[0] == esc and r[1] in AG]
        R.sort(key=lambda r: AG.index(r[1]))
        for off, col, i0, name in ((-0.2, "#1f77b4", 2, "restringido ($\\Theta$)"),
                                   (0.2, "#ff7f0e", 6, "caja")):
            p = np.array([100 * r[i0] / r[i0 + 1] for r in R])
            lo = np.array([100 * r[i0 + 2] for r in R])
            hi = np.array([100 * r[i0 + 3] for r in R])
            ax.bar(x + off, p, 0.4, color=col, label=name)
            ax.errorbar(x + off, p, yerr=[p - lo, hi - p], fmt="none", ecolor="k",
                        elinewidth=0.8, capsize=2)
            if off < 0:
                for xi in x + off:
                    ax.text(xi, 1.0, "0", ha="center", va="bottom", fontsize=6, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels([lab[a] for a in AG], fontsize=7)
        ax.set_title(tit[esc], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", lw=0.3)
    axes[0].set_ylabel("episodios inestables (%)\nplanta dentro de la cota", fontsize=7)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    path = os.path.join(OUT, "fig_h1_ic.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    return path


def _save(name, hdr, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)


def t4_vs_mpc():
    """T4: mejor agente restringido de cada escenario de llama vs. MPC."""
    bench = {}
    for r in read(os.path.join(RES, "eval_BENCH.csv")):
        if r["metodo"] == "MPC":
            bench[(r["conjunto"], int(r["planta"]))] = float(r["ISE"])
    rows = []
    for esc in ["E1", "E2"]:
        sid = IN_SET[esc]
        for ag in AG:
            per = {}
            for r in read(os.path.join(RES, f"eval_RL_{esc}.csv")):
                if r["conjunto"] == sid and r["metodo"] == ag and r["modo"] == "constrained":
                    per.setdefault(int(r["planta"]), []).append(float(r["ISE"]))
            pl = sorted(per)
            rl = np.array([np.median(per[i]) for i in pl])
            mpc = np.array([bench[(sid, i)] for i in pl])
            d = rl - mpc
            p = wilcoxon(d).pvalue
            rows.append([esc, ag, float(np.median(rl)), float(np.median(mpc)),
                         float(np.median(d / mpc)), int(np.sum(d < 0)), len(d), p])
            print(f"  T4 {esc} {ag:8s} ISE RL {np.median(rl):6.2f} MPC {np.median(mpc):6.2f} "
                  f"dif.rel.med {100 * np.median(d / mpc):+5.1f}%  RL mejor {np.sum(d < 0)}/{len(d)}  p={p:.2e}")
    _save("T4_RL_vs_MPC.csv", ["escenario", "agente", "ISE_RL", "ISE_MPC", "dif_rel_mediana",
                                "plantas_RL_mejor", "n", "p_wilcoxon"], rows)


if __name__ == "__main__":
    r1 = t1()
    t2_t3()
    t4_vs_mpc()
    print("\nFigura:", fig(r1))


def fig_compacta():
    """Figura de una columna: por escenario, agentes agregados, IC 95 %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = read(os.path.join(OUT, "T1_seguridad_entrenamiento.csv"))
    R = [r for r in rows if r["agente"] == "TODOS" and r["escenario"] in ESC]
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    x = np.arange(len(R))
    for off, col, k, n, lo, hi, name in (
            (-0.18, "#1f77b4", "inest_restr", "n_restr", "ic_lo_restr", "ic_hi_restr", "restringido ($\\Theta$)"),
            (0.18, "#ff7f0e", "inest_caja", "n_caja", "ic_lo_caja", "ic_hi_caja", "caja (sin restricción)")):
        p = np.array([100 * int(r[k]) / int(r[n]) for r in R])
        el = p - 100 * np.array([float(r[lo]) for r in R])
        eh = 100 * np.array([float(r[hi]) for r in R]) - p
        ax.bar(x + off, p, 0.36, color=col, label=name)
        ax.errorbar(x + off, p, yerr=[el, eh], fmt="none", ecolor="k", elinewidth=0.8, capsize=2)
        for xi, v, r in zip(x + off, p, R):
            ax.text(xi, v + 1.5, f"{int(r[k])}/{int(r[n])}", ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Llama E1", "Llama E2", "Presión"], fontsize=7)
    ax.set_ylabel("episodios inestables (%)", fontsize=7)
    ax.set_ylim(0, 50)
    ax.tick_params(labelsize=6.5)
    ax.grid(axis="y", lw=0.3)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.2)
    path = os.path.join(OUT, "fig_h1_compacta.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=220)
    plt.close(fig)
    return path
