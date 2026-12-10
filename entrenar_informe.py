"""
entrenar_informe.py -- Reentrenamiento de los agentes RL para el informe final
(sin saturacion, To de presion corregido). Ver BITACORA.md 2026-12-08.

Uso:  python entrenar_informe.py E1|E2|PRES

Metodos: escalar (rl_train, Robbins-Monro), PPO, DDPG, TD3; modos
'constrained' (proyeccion a Theta) y 'box' (caja sin garantia); 10 semillas.
Presupuestos (los mismos del estudio previo):
  E1, E2 : 120 episodios por corrida, una corrida por semilla.
  PRES   : mejor de 3 reinicios; escalar 60 ep/reinicio, PPO/DDPG/TD3 300.
           La seleccion del mejor reinicio usa 20 episodios extra con la
           misma distribucion de entrenamiento (cuentan como episodios de
           entrenamiento en el registro: son interacciones con la planta).

Registro por episodio (para H1 y curvas de aprendizaje):
  recompensa, si la planta sorteada esta dentro de la cota certificada
  (in-bound), y si el lazo (controlador probado + planta sorteada) es
  internamente estable (criterio exacto para lazo LTI sin saturacion;
  equivalente al criterio por trayectoria, ver base_informe.selftest_base).

Salidas (resultados_informe/):
  thetas_<ESC>.csv        theta final por metodo/modo/semilla
  episodios_<ESC>.csv     una fila por episodio de entrenamiento
"""
import os
import sys
import csv
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_gppi_corrected as G       # noqa: E402
import rl_deep_agents as D           # noqa: E402
import base_informe as B             # noqa: E402

SEEDS = list(range(1, 11))
DIST = "gaussian"

# --------------------------------------------------------------------------
# Registro de episodios: se reemplaza episode_return por una version que
# hace EXACTAMENTE lo mismo (mismas llamadas al generador aleatorio, mismo
# simulador sim_loop) y ademas anota el episodio.
# --------------------------------------------------------------------------
_LOG = []
_COUNT = {}
_CTX = {"run": None, "phase": "train"}


def _in_bound(scenario_name, cfg, d):
    ok = abs(d.dK) <= 3 * cfg.sigma.K + 1e-15 and abs(d.drho) <= 3 * cfg.sigma.rho + 1e-15
    if scenario_name == "PRES":
        ok = ok and d.dN == 0           # el certificado de presion excluye el retardo
    return bool(ok)                      # E1: dN=0 siempre; E2: retardo certificado


def episode_return_logged(scenario, theta, cfg, dist):
    Cn, Cd, info = G.design_controller(scenario, theta, cfg)
    p = info.plant
    d = G.delta_struct(dist, cfg, cfg.dNmax)
    Np = max(0, p.No + d.dN)
    o = G.sim_loop(Cn, Cd, p.Ko + d.dK, p.rho + d.drho, Np, cfg, info.gamma)
    kp = G.compute_kpi(o)
    r = -np.log10(1 + kp.ISE)
    st = B.lti_internally_stable(Cn, Cd, p.Ko + d.dK, p.rho + d.drho, Np)
    run = _CTX["run"]
    key = (run["esc"], run["metodo"], run["modo"], run["semilla"])
    _COUNT[key] = _COUNT.get(key, 0) + 1
    _LOG.append(key + (_CTX["phase"], _COUNT[key], r,
                       int(_in_bound(run["esc"], cfg, d)), int(st)))
    return r


G.episode_return = episode_return_logged
D.episode_return = episode_return_logged


def _best_of_restarts_logged(train_fn, scenario, cfg, mode, seed, n_ep):
    """Igual que D.train_best_of_restarts, marcando la fase de seleccion."""
    best_res, best_score = None, -np.inf
    for k in range(3):
        _CTX["phase"] = "train"
        res = train_fn(scenario, cfg, mode, DIST, seed=seed * 1000 + k, hp=None, n_ep=n_ep)
        _CTX["phase"] = "seleccion"
        score = float(np.mean([episode_return_logged(scenario, res.theta, cfg, DIST)
                               for _ in range(20)]))
        if score > best_score:
            best_score, best_res = score, res
    _CTX["phase"] = "train"
    return best_res


def train_all(esc):
    cfg, scen = B.scenario_cfg(esc)
    methods = [("Escalar", D._rl_train_as_method), ("PPO", D.ppo_train),
               ("DDPG", D.ddpg_train), ("TD3", D.td3_train)]
    thetas = []
    t0 = time.time()
    for metodo, fn in methods:
        for modo in ("constrained", "box"):
            for seed in SEEDS:
                c = G.copy_cfg(cfg)
                _CTX["run"] = dict(esc=esc, metodo=metodo, modo=modo, semilla=seed)
                _CTX["phase"] = "train"
                if esc == "PRES":
                    n_ep = 60 if metodo == "Escalar" else 300
                    c.n_ep = n_ep
                    res = _best_of_restarts_logged(fn, scen, c, modo, seed, n_ep)
                else:
                    if metodo == "Escalar":
                        res = G.rl_train(scen, c, modo, DIST, seed)
                    else:
                        res = fn(scen, c, modo, DIST, seed, hp=None)
                th = np.atleast_1d(np.asarray(res.theta, float))
                thetas.append([esc, metodo, modo, seed] + list(th))
                print(f"[{time.time() - t0:7.1f}s] {esc} {metodo:8s} {modo:11s} s={seed:2d} "
                      f"theta={np.round(th, 4)}", flush=True)
    os.makedirs(B.OUTDIR, exist_ok=True)
    with open(os.path.join(B.OUTDIR, f"thetas_{esc}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["escenario", "metodo", "modo", "semilla"] +
                   (["wp", "w0", "w1"] if esc == "PRES" else ["theta"]))
        w.writerows(thetas)
    with open(os.path.join(B.OUTDIR, f"episodios_{esc}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["escenario", "metodo", "modo", "semilla", "fase", "episodio",
                    "recompensa", "planta_in_bound", "lazo_estable"])
        w.writerows(_LOG)
    print(f"Listo {esc}: {len(thetas)} corridas, {len(_LOG)} episodios, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    train_all(sys.argv[1].upper())
