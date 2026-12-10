"""
evaluar_informe.py -- Evaluacion de TODOS los metodos sobre los conjuntos
fijos de plantas (protocolo del informe, BITACORA.md 2026-12-08/09).

Uso:
  python evaluar_informe.py RL E1|E2|PRES   -> agentes RL (10 semillas)
  python evaluar_informe.py BENCH           -> PI, MPC, adaptativo, VRFT
  python evaluar_informe.py RESUMEN         -> tabla resumen (CSV)

Por planta se guarda: estable (criterio por trayectoria, horizonte 4000) y
ISE, IAE, CE en las primeras 400 muestras (nan si es inestable).

Resumen (agregacion sin sesgo de supervivencia): para cada metodo y
semilla, la mediana de cada KPI sobre TODAS las plantas del conjunto,
contando las realizaciones inestables como costo infinito (si el metodo es
inestable en >= 50 % de las plantas, la mediana es infinita y se reporta
"--"). Ademas, P90 del ISE (percentil 90 sobre las plantas, inestables =
inf). Para los agentes RL se reporta la mediana sobre las 10 semillas (y el
rango min-max de la tasa de estabilidad).
"""
import os
import sys
import csv
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_gppi_corrected as G       # noqa: E402
import base_informe as B             # noqa: E402
import benchmarks_informe as BM      # noqa: E402

SETS = {"E1": ["E1_in", "LLAMA_stress"], "E2": ["E2_in", "LLAMA_stress"],
        "PRES": ["PRES_in", "PRES_stress"]}
BENCH_SETS = {"LLAMA": ["E1_in", "E2_in", "LLAMA_stress"],
              "PRES": ["PRES_in", "PRES_stress"]}
HEADER = ["escenario", "conjunto", "metodo", "modo", "semilla", "planta",
          "estable", "ISE", "IAE", "CE"]


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


def eval_rl(esc):
    cfg, scen = B.scenario_cfg(esc)
    path = os.path.join(B.OUTDIR, f"thetas_{esc}.csv")
    rows = []
    with open(path) as f:
        rd = csv.DictReader(f)
        runs = list(rd)
    t0 = time.time()
    for sid in SETS[esc]:
        ps = B.load_plant_set(sid)
        for run in runs:
            th = (float(run["wp"]), float(run["w0"]), float(run["w1"])) if esc == "PRES" \
                else float(run["theta"])
            st, ise, iae, ce = B.evaluate_theta(scen, th, cfg, ps)
            for i in range(len(st)):
                rows.append([esc, sid, run["metodo"], run["modo"], run["semilla"], i,
                             int(st[i]), ise[i], iae[i], ce[i]])
        print(f"[{time.time() - t0:6.0f}s] RL {esc} {sid} listo", flush=True)
    _write(os.path.join(B.OUTDIR, f"eval_RL_{esc}.csv"), rows)


def _eval_sim(ctrl, ps):
    M = len(ps["K"])
    st = np.zeros(M, bool)
    out = np.full((M, 3), np.nan)
    for i in range(M):
        y, u, e = BM.simulate(ctrl, ps["K"][i], ps["rho"][i], int(ps["N"][i]), B.T_STAB)
        st[i] = B.trajectory_stable(y)
        if st[i]:
            out[i] = B.kpis(e, u)
    return st, out


def eval_bench():
    rows = []
    t0 = time.time()
    for loop, sids in BENCH_SETS.items():
        nb = BM.build_nominal(loop)
        Ko, rho, No = nb["Ko"], nb["rho"], nb["No"]
        Cn, Cd, _ = nb["PI"]
        for sid in sids:
            ps = B.load_plant_set(sid)
            M = len(ps["K"])
            res = {}
            # PI (LTI)
            st, ise, iae, ce = B.evaluate_lti(Cn, Cd, ps)
            res["PI"] = (st, np.column_stack([ise, iae, ce]))
            # VRFT: un experimento por planta real
            st = np.zeros(M, bool)
            out = np.full((M, 3), np.nan)
            for i in range(M):
                K, R, N = ps["K"][i], ps["rho"][i], int(ps["N"][i])
                c = BM.vrft_pi(K, R, N, No, stabilizing=None if loop == "LLAMA" else (Cn, Cd))
                if c is None:
                    continue
                y, u, e = B.sim_lti(c[0], c[1], K, R, N, B.T_STAB)
                st[i] = B.trajectory_stable(y)
                if st[i]:
                    out[i] = B.kpis(e, u)
            res["VRFT"] = (st, out)
            # MPC y adaptativo (simulacion paso a paso)
            res["MPC"] = _eval_sim(nb["MPC"][0], ps)
            res["Adaptativo"] = _eval_sim(nb["ADAPT"], ps)
            for name, (st, out) in res.items():
                for i in range(M):
                    rows.append([loop, sid, name, "-", 0, i, int(st[i]),
                                 out[i, 0], out[i, 1], out[i, 2]])
                print(f"[{time.time() - t0:6.0f}s] BENCH {loop} {sid} {name}: "
                      f"estable {100 * st.mean():.1f}%", flush=True)
    _write(os.path.join(B.OUTDIR, "eval_BENCH.csv"), rows)


def _load(path):
    data = []
    with open(path) as f:
        for r in csv.DictReader(f):
            data.append(r)
    return data


def resumen():
    """Tabla resumen por escenario x conjunto x metodo."""
    rl = {}
    for esc in SETS:
        p = os.path.join(B.OUTDIR, f"eval_RL_{esc}.csv")
        if os.path.exists(p):
            rl[esc] = _load(p)
    bench = _load(os.path.join(B.OUTDIR, "eval_BENCH.csv"))
    out = []

    def agg(rows):
        """rows de UNA corrida (una semilla) sobre un conjunto."""
        st = np.array([int(r["estable"]) for r in rows], bool)
        K = np.array([[float(r[k]) for k in ("ISE", "IAE", "CE")] for r in rows])
        K[~st] = np.inf
        # P90 del ISE: percentil por orden (inf si > 10 % inestables)
        p90 = np.sort(K[:, 0])[int(np.ceil(0.9 * len(K))) - 1]
        return st.mean(), np.concatenate([np.median(K, axis=0), [p90]])

    for esc, sids in SETS.items():
        loop = "PRES" if esc == "PRES" else "LLAMA"
        for sid in sids:
            if esc in rl:
                groups = {}
                for r in rl[esc]:
                    if r["conjunto"] != sid:
                        continue
                    groups.setdefault((r["metodo"], r["modo"], r["semilla"]), []).append(r)
                for metodo in ("Escalar", "PPO", "DDPG", "TD3"):
                    for modo in ("constrained", "box"):
                        seeds = [groups[k] for k in groups if k[0] == metodo and k[1] == modo]
                        if not seeds:
                            continue
                        A = [agg(s) for s in seeds]
                        rates = np.array([a[0] for a in A])
                        kp = np.median(np.array([a[1] for a in A]), axis=0)
                        out.append([esc, sid, f"RL-{metodo}", modo, np.median(rates),
                                    rates.min(), rates.max(), *kp])
            for name in ("PI", "MPC", "Adaptativo", "VRFT"):
                rows = [r for r in bench if r["escenario"] == loop and r["conjunto"] == sid
                        and r["metodo"] == name]
                if rows:
                    rate, kp = agg(rows)
                    out.append([esc, sid, name, "-", rate, rate, rate, *kp])
    path = os.path.join(B.OUTDIR, "resumen_tabla.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["escenario", "conjunto", "metodo", "modo", "estab_mediana",
                    "estab_min", "estab_max", "ISE_med", "IAE_med", "CE_med", "ISE_P90"])
        w.writerows(out)
    for r in out:
        kp = ["--" if not np.isfinite(x) else f"{x:9.2f}" for x in r[7:]]
        print(f"{r[0]:4s} {r[1]:13s} {r[2]:13s} {r[3]:11s} estab {100 * r[4]:5.1f}% "
              f"[{100 * r[5]:5.1f},{100 * r[6]:5.1f}]  ISE {kp[0]:>9s} IAE {kp[1]:>9s} CE {kp[2]:>9s}"
              f" ISE_P90 {kp[3]:>9s}")
    return out


if __name__ == "__main__":
    mode = sys.argv[1].upper()
    if mode == "RL":
        eval_rl(sys.argv[2].upper())
    elif mode == "BENCH":
        eval_bench()
    else:
        resumen()
