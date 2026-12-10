"""
dinamica_informe.py -- Simulacion dinamica del informe (estilo Fig. 5 de
Garces et al.). Ver BITACORA.md 2026-12-08 ("Escenario dinamico").

Misma secuencia de eventos para todos los controladores (400 muestras):
  k = 0    escalon de referencia 0 -> 1
  k = 100  perturbacion de carga en la entrada (escalon)
  k = 200  cambio de parametros de la planta DENTRO de la cota certificada
           (K y rho a +2 sigma; en E2 ademas +1 muestra de retardo, que E2
           certifica)
  k = 300  segundo cambio de referencia 1 -> 0.5
  ruido de medicion gaussiano pequeno en toda la corrida (misma secuencia
  para todos).
Paneles: llama E1, llama E2, presion. Controladores: mejor RL restringido y
mejor RL de caja (criterio: estabilidad -> ISE -> CE en el conjunto
in-bound, ver resumen_tabla.csv; se usa la semilla de ISE mediano), PI,
MPC, adaptativo y VRFT (VRFT ajustado con un experimento sobre la planta
inicial).
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_gppi_corrected as G       # noqa: E402
import base_informe as B             # noqa: E402
import benchmarks_informe as BM      # noqa: E402

T = 400
SIGMA_NOISE = 0.01
D_IN = {"LLAMA": -0.15, "PRES": -0.02}     # perturbacion de carga (entrada)
AGENTE_SEL = {}
IN_SET = {"E1": "E1_in", "E2": "E2_in", "PRES": "PRES_in"}


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def select_rl(esc, modo):
    """Mejor metodo RL del modo dado segun estabilidad -> ISE -> CE en el
    conjunto in-bound; devuelve (metodo, theta de la semilla de ISE mediano)."""
    res = [r for r in _read(os.path.join(B.OUTDIR, "resumen_tabla.csv"))
           if r["escenario"] == esc and r["conjunto"] == IN_SET[esc]
           and r["modo"] == modo and r["metodo"].startswith("RL-")]
    key = lambda r: (-float(r["estab_mediana"]), float(r["ISE_med"]), float(r["CE_med"]))  # noqa: E731
    best = sorted(res, key=key)[0]
    metodo = best["metodo"][3:]
    ev = [r for r in _read(os.path.join(B.OUTDIR, f"eval_RL_{esc}.csv"))
          if r["conjunto"] == IN_SET[esc] and r["metodo"] == metodo and r["modo"] == modo]
    per_seed = {}
    for r in ev:
        v = float(r["ISE"]) if r["estable"] == "1" else np.inf
        per_seed.setdefault(r["semilla"], []).append(v)
    med = {s: np.median(v) for s, v in per_seed.items()}
    order = sorted(med, key=lambda s: med[s])
    seed = order[len(order) // 2]
    th = [r for r in _read(os.path.join(B.OUTDIR, f"thetas_{esc}.csv"))
          if r["metodo"] == metodo and r["modo"] == modo and r["semilla"] == seed][0]
    theta = (float(th["wp"]), float(th["w0"]), float(th["w1"])) if esc == "PRES" else float(th["theta"])
    return metodo, seed, theta


def scenario_signals(esc):
    loop = "PRES" if esc == "PRES" else "LLAMA"
    cfg, scen = B.scenario_cfg(esc)
    Ko, rho, No = B.nominal_plant(esc)
    r = np.where(np.arange(T) < 300, 1.0, 0.5)
    d = np.where(np.arange(T) >= 100, D_IN[loop], 0.0)
    rng = np.random.default_rng(20261209)
    n = rng.standard_normal(T) * SIGMA_NOISE
    K2, R2 = Ko + 2 * cfg.sigma.K, rho + 2 * cfg.sigma.rho
    N2 = No + 1 if esc == "E2" else No
    params = lambda k: (Ko, rho, No) if k < 200 else (K2, R2, N2)  # noqa: E731
    return loop, cfg, scen, (Ko, rho, No), r, d, n, params


def simulate_tv(ctrl, T, r, d_in, n_meas, params):
    """Como BM.simulate, con retardo variable en el tiempo (params -> K,rho,N)."""
    Nmax = max(params(0)[2], params(T - 1)[2])
    y = np.zeros(T + 1)
    u = np.zeros(T)
    ctrl.reset()
    ubuf = np.zeros(Nmax + 1)
    for k in range(T):
        u[k] = ctrl.step(r[k], y[k] + n_meas[k])
        ubuf = np.roll(ubuf, 1)
        ubuf[0] = u[k] + d_in[k]
        Kk, rk, Nk = params(k)
        y[k + 1] = rk * y[k] + Kk * ubuf[Nk]
        if not np.isfinite(y[k + 1]) or abs(y[k + 1]) > 1e6:
            y[k + 1:] = np.nan
            u[k + 1:] = np.nan
            break
    return y[:T], u


def run_panel(esc):
    loop, cfg, scen, (Ko, rho, No), r, d, n, params = scenario_signals(esc)
    nb = BM.build_nominal(loop)
    ctrls = {}
    for modo, lab in (("constrained", "RL restringido"), ("box", "RL caja")):
        metodo, seed, th = select_rl(esc, modo)
        Cn, Cd, info = G.design_controller(scen, th, cfg)
        ctrls[lab] = BM.LTIController(Cn, Cd, info.gamma)
        AGENTE_SEL[(esc, modo)] = (metodo, seed)
    Cn, Cd, _ = nb["PI"]
    ctrls["PI"] = BM.LTIController(Cn, Cd)
    ctrls["MPC"] = nb["MPC"][0]
    ctrls["Adaptativo"] = nb["ADAPT"]
    vr = BM.vrft_pi(Ko, rho, No, No, stabilizing=None if loop == "LLAMA" else (Cn, Cd))
    if vr is not None:
        ctrls["VRFT"] = BM.LTIController(*vr)
    out = {}
    for name, c in ctrls.items():
        y, u = simulate_tv(c, T, r, d, n, params)
        out[name] = (y, u)
    return r, out


def figure(path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = path or os.path.join(B.OUTDIR, "fig_dinamica.pdf")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), sharex=True)
    titles = {"E1": "(a) Flame loop, E1", "E2": "(b) Flame loop, E2", "PRES": "(c) Pressure loop"}
    styles = ["-", "-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    summary = []
    for ax, esc in zip(axes, ("E1", "E2", "PRES")):
        r, out = run_panel(esc)
        k = np.arange(T)
        ax.plot(k, r, "k--", lw=0.8, label="reference")
        for i, (name, (y, u)) in enumerate(out.items()):
            lab = (name.replace("RL restringido", "RL constrained").replace("RL caja", "RL box")
                   .replace("Adaptativo", "Adaptive"))
            ax.plot(k, y, linestyle=styles[i % len(styles)], color=colors[i % len(colors)],
                    lw=1.0, label=lab)
            e = r - y
            fin = np.all(np.isfinite(y))
            summary.append((esc, name, fin, float(np.nansum(e ** 2)) if fin else np.inf))
        for kk in (100, 200, 300):
            ax.axvline(kk, color="0.75", lw=0.6, zorder=0)
        ax.set_title(titles[esc], fontsize=8)
        ax.set_xlabel("sample $k$", fontsize=8)
        ax.tick_params(labelsize=7)
        lo, hi = -0.1, 2.0
        ax.set_ylim(lo, hi)
    axes[0].set_ylabel("$y_k$", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    print("Agentes RL seleccionados (metodo, semilla):", AGENTE_SEL)
    plt.close(fig)
    with open(os.path.join(B.OUTDIR, "dinamica_resumen.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["escenario", "controlador", "acotado", "ISE_escenario"])
        w.writerows(summary)
    for s in summary:
        print(f"{s[0]:4s} {s[1]:28s} acotado={s[2]}  ISE={s[3]:.2f}")
    return path


if __name__ == "__main__":
    print(figure())
