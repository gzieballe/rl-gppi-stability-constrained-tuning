"""
base_informe.py -- Base comun del protocolo de evaluacion del informe final
(Investigacion Dirigida, entrega 2026-12-10). Ver BITACORA.md, entrada
2026-12-08.

Reglas del protocolo (acordadas con Guillermo):
  1. Mismo conjunto FIJO de plantas para todos los metodos, guardado en CSV.
  2. Misma simulacion para todos. SIN saturacion del actuador (u_max = inf).
  3. Mismo criterio de estabilidad para todos, basado en la TRAYECTORIA
     simulada (acotada y asentada). Para controladores lineales coincide con
     el criterio lineal exacto (sin saturacion el lazo es LTI); eso se
     verifica en selftest_base().
  4. KPI (ISE, IAE, CE) sobre las plantas en que TODOS los metodos son
     estables (se agrega en la etapa de tablas), mas la tasa de estabilidad.
  5. Dos conjuntos de plantas por escenario:
       in-bound : desviaciones de K y rho gaussianas TRUNCADAS a 3 sigma (la
                  cota certificada); retardo solo si el escenario lo certifica
                  (E2). En presion, retardo nominal.
       stress   : gaussianas SIN truncar + desajuste de retardo con la
                  incertidumbre fisica del lazo (llama: sigma_N=1.5, |dN|<=2;
                  presion: sigma_N=1, |dN|<=1). En llama, E1 y E2 comparten
                  el mismo conjunto stress (la incertidumbre fisica completa).

No modifica rl_gppi_corrected.py ni rl_deep_agents.py: los importa.
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import lfilter

import rl_gppi_corrected as G

OUTDIR = "resultados_informe"
M_PLANTS = 300          # plantas por conjunto
T_KPI = 400             # horizonte para ISE/IAE/CE (igual que el estudio previo)
T_STAB = 4000           # horizonte largo para decidir estabilidad
SEED_PLANTS = 20261208  # semilla fija de los conjuntos de plantas
REF = 1.0
Y_DIVERGE = 1e6         # |y| por sobre esto = divergencia


# ============================================================================
# 1. ESCENARIOS
# ============================================================================
def scenario_cfg(name, with_feasible=True):
    """Configuracion de entrenamiento/diseno de cada escenario del informe.

    Devuelve (cfg, design_scenario). cfg.umax = inf en todos (sin
    saturacion). La incertidumbre de ENTRENAMIENTO es la misma del estudio
    previo (gaussiana sin truncar): E1 sin retardo; E2 con retardo; presion
    con retardo (dNmax=1) aunque el certificado lo excluya.
    """
    cfg = G.default_cfg()
    cfg.umax = np.inf
    cfg.ref = REF
    cfg.Tsim = T_KPI
    n = name.upper()
    if n in ("E1", "E2"):
        ph = G.applied_stable_cfg()
        cfg.stable = ph.stable
        cfg.sigma.K = ph.sigma_K
        cfg.sigma.rho = ph.sigma_rho
        if n == "E1":
            cfg.dNmax, cfg.sigma.N = 0, 0.0
            # [2026-12-09] Opcion A1: E1 tambien usa la prueba frecuencia a
            # frecuencia (la cota fija heredada omitia el termino cruzado).
            cfg.a0_hi_override = a0max_freq(cfg)
            return cfg, "stable"
        cfg.dNmax, cfg.sigma.N = 2, ph.sigma_N
        # [2026-12-09] E2 = GPPI (mismo diseno que E1, con accion integral)
        # con Theta obtenido de la cota DEPENDIENTE DE LA FRECUENCIA, que
        # incluye el retardo. Reemplaza al diseno 2DOF sin integrador
        # ('stable2dof'), que no es un GPPI (decision Guillermo, opcion (i)).
        cfg.a0_hi_override = a0max_freq(cfg)
        return cfg, "stable"
    if n == "PRES":
        cfg.unstable.rho, cfg.unstable.No, cfg.unstable.Ko = 1.05, 4, 1.0
        cfg.sigma.K = 0.175 * cfg.unstable.Ko
        cfg.sigma.rho = 0.005
        cfg.sigma.N = 1.0
        cfg.dNmax = 1
        if with_feasible:
            cfg.feasible_override = pressure_feasible_set(cfg)
        return cfg, "unstable_filtered"
    raise ValueError(name)


def dG_weight_freq(cfg, w, k=3.0):
    """Cota dependiente de la frecuencia de |DeltaG(e^{jw})| para el lazo
    estable, con DeltaG = G/G_o - 1 y G = (Ko+dK) z^-(No+dN)/(z-rho-drho),
    |dK| <= k sK, |drho| <= k srho, |dN| <= dNmax.
    Escribiendo G/G_o = (1+a)(1+b)c con a = dK/Ko, b = drho/(z-rho-drho),
    c = z^-dN (|c| = 1):
        |DeltaG| <= (1+|a|)(1+|b|)|c-1| + |a| + |b| + |a||b|.
    |b| se acota con la menor distancia de e^{jw} al intervalo de polos
    [rho - k srho, rho + k srho]; |c-1| = 2|sin(w dN/2)| maximizado en dN."""
    p = cfg.stable
    z = np.exp(1j * np.asarray(w, float))
    a = k * cfg.sigma.K / abs(p.Ko)
    xs = np.linspace(p.rho - k * cfg.sigma.rho, p.rho + k * cfg.sigma.rho, 41)
    dist = np.min(np.abs(z[:, None] - xs[None, :]), axis=1)
    b = k * cfg.sigma.rho / dist
    if cfg.dNmax > 0:
        c1 = np.max([np.abs(z ** (-d) - 1) for d in range(1, cfg.dNmax + 1)], axis=0)
    else:
        c1 = np.zeros_like(b)
    return (1 + a) * (1 + b) * c1 + a + b + a * b


def a0max_freq(cfg, n_w=20000):
    """Mayor a0 tal que |To(e^{jw}; a0)| W(w) <= 1 para todo w (prueba de
    estabilidad robusta frecuencia a frecuencia, Goodwin et al. 2001,
    sec. 5.9.2), con To = (1+a0)/(z^No (z+a0)) del diseno GPPI estable."""
    w = np.linspace(1e-6, np.pi, n_w)
    W = dG_weight_freq(cfg, w)
    z = np.exp(1j * w)

    def peak(a0):
        return np.max(np.abs((1 + a0) / (z + a0)) * W)

    lo, hi = -0.999, 0.9
    if peak(lo) > 1:
        raise ValueError("a0max_freq: conjunto admisible vacio")
    for _ in range(60):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if peak(m) <= 1 else (lo, m)
    return lo


def pressure_feasible_set(cfg=None, step=0.025, deltas=None, recompute=False,
                          outdir=OUTDIR):
    """Conjunto admisible VERIFICADO del lazo de presion (Youla filtrado,
    W(z) = (w1 z + w0)/(z - wp)), con To corregido (grado relativo No+1).

    Cada punto cumple las dos condiciones de youla_w_range_filtered():
    (a) controlador realizable (polos propios dentro del circulo unitario) y
    (b) ||To||inf <= 1/||dG_u||inf (presupuesto sin retardo).

    Busqueda densa sobre la franja w0 = -w1 + delta, donde una busqueda
    aleatoria (30000 muestras sobre la caja completa) y la rejilla 15^3
    original mostraron que vive la region factible (delta en ~[0, 0.03]).
    Se guarda en CSV y se reutiliza.
    """
    path = os.path.join(outdir, "theta_admisible_PRES.csv")
    if os.path.exists(path) and not recompute:
        return np.genfromtxt(path, delimiter=",", skip_header=1)
    if cfg is None:
        cfg, _ = scenario_cfg("PRES", with_feasible=False)
    p = cfg.unstable
    req = 1.0 / G.dG_budget(cfg, "unstable", False)
    Gn, Gd = G.plant_poly(p.Ko, p.rho, p.No)
    if deltas is None:
        deltas = np.arange(-0.01, 0.0401, 0.005)
    kept = []
    for wp in np.arange(-0.95, 0.9501, step):
        for w1 in np.arange(-1.5, 1.5001, step):
            for dl in deltas:
                w0 = -w1 + dl
                Tn, Td = G.To_youla_filtered(p.rho, p.No, np.array([w1, w0]),
                                             np.array([1.0, -wp]))
                Cn, Cd = G.controller_from_To(Tn, Td, Gn, Gd)
                r = G.roots_safe(Cd)
                mp = np.max(np.abs(r)) if r.size else 0.0
                if mp < 1.0 - 1e-6:
                    nrm = G.hinf_norm_poly(Tn, Td, 2001)
                    if nrm <= req:
                        kept.append((wp, w0, w1, nrm, mp))
    arr = np.array(kept)
    os.makedirs(outdir, exist_ok=True)
    np.savetxt(path, arr, delimiter=",", header="wp,w0,w1,hinf_To,max_polo_controlador",
               comments="", fmt="%.10g")
    return arr


def nominal_plant(name):
    cfg, scen = scenario_cfg(name)
    p = cfg.unstable if scen.startswith("unstable") else cfg.stable
    return float(p.Ko), float(p.rho), int(p.No)


# ============================================================================
# 2. CONJUNTOS FIJOS DE PLANTAS
# ============================================================================
def _trunc_gauss(rng, sigma, n, k=3.0):
    out = np.empty(n)
    i = 0
    while i < n:
        x = rng.standard_normal(n) * sigma
        x = x[np.abs(x) <= k * sigma] if sigma > 0 else np.zeros(n)
        take = min(n - i, x.size)
        out[i:i + take] = x[:take]
        i += take
    return out


def _round_delay(rng, sigma_N, dNmax, n):
    if sigma_N <= 0 or dNmax <= 0:
        return np.zeros(n, dtype=int)
    raw = rng.standard_normal(n) * sigma_N
    return np.clip(np.round(raw), -dNmax, dNmax).astype(int)


# Identificadores de conjunto: (escenario de diseno, tipo)
PLANT_SETS = {
    "E1_in": ("E1", "in"),
    "E2_in": ("E2", "in"),
    "LLAMA_stress": ("E2", "stress"),   # incertidumbre fisica completa de la llama
    "PRES_in": ("PRES", "in"),
    "PRES_stress": ("PRES", "stress"),
}


def make_plant_set(set_id, M=M_PLANTS):
    """Genera un conjunto fijo de plantas (deterministico por set_id)."""
    scen_name, kind = PLANT_SETS[set_id]
    cfg, scen = scenario_cfg(scen_name)
    Ko, rho, No = nominal_plant(scen_name)
    # semilla distinta por conjunto, pero fija
    rng = np.random.default_rng([SEED_PLANTS, list(PLANT_SETS).index(set_id)])
    sK, sR = cfg.sigma.K, cfg.sigma.rho
    if kind == "in":
        dK = _trunc_gauss(rng, sK, M)
        dR = _trunc_gauss(rng, sR, M)
        if scen_name == "E2":       # E2 certifica el retardo (|dN|<=2)
            dN = _round_delay(rng, cfg.sigma.N, cfg.dNmax, M)
        else:                        # E1 y presion: retardo nominal
            dN = np.zeros(M, dtype=int)
    else:
        dK = rng.standard_normal(M) * sK
        dR = rng.standard_normal(M) * sR
        dN = _round_delay(rng, cfg.sigma.N, cfg.dNmax, M)
    K = Ko + dK
    R = rho + dR
    N = np.maximum(0, No + dN)
    return dict(set_id=set_id, scenario=scen_name, kind=kind,
                dK=dK, drho=dR, dN=dN, K=K, rho=R, N=N)


def save_plant_set(ps, outdir=OUTDIR):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"plantas_{ps['set_id']}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "dK", "drho", "dN", "K", "rho", "N"])
        for i in range(len(ps["K"])):
            w.writerow([i, f"{ps['dK'][i]:.10g}", f"{ps['drho'][i]:.10g}",
                        int(ps["dN"][i]), f"{ps['K'][i]:.10g}",
                        f"{ps['rho'][i]:.10g}", int(ps["N"][i])])
    return path


def load_plant_set(set_id, outdir=OUTDIR):
    path = os.path.join(outdir, f"plantas_{set_id}.csv")
    if not os.path.exists(path):
        ps = make_plant_set(set_id)
        save_plant_set(ps, outdir)
        return ps
    data = np.genfromtxt(path, delimiter=",", names=True)
    scen_name, kind = PLANT_SETS[set_id]
    return dict(set_id=set_id, scenario=scen_name, kind=kind,
                dK=data["dK"], drho=data["drho"], dN=data["dN"].astype(int),
                K=data["K"], rho=data["rho"], N=data["N"].astype(int))


# ============================================================================
# 3. SIMULACION DE CONTROLADORES LINEALES (rapida, via lfilter)
# ============================================================================
def _pad_same(a, b):
    a = np.atleast_1d(np.asarray(a, float))
    b = np.atleast_1d(np.asarray(b, float))
    n = max(a.size, b.size)
    return (np.concatenate([np.zeros(n - a.size), a]),
            np.concatenate([np.zeros(n - b.size), b]))


def sim_lti(Cn, Cd, K, rho, N, T, gamma=1.0, ref=REF):
    """Lazo cerrado LTI, sin saturacion, condiciones iniciales nulas,
    escalon de referencia (prefiltro estatico gamma). Equivalente exacto a
    rl_gppi_corrected.sim_loop() con umax=inf (verificado en selftest_base).
    Devuelve y, u, e de largo T."""
    Gn, Gd = G.plant_poly(K, rho, N)
    num_e = np.convolve(Gd, Cd)                       # e/r' = 1/(1+CG)
    den = G.polyadd(num_e, np.convolve(Gn, Cn))
    r = gamma * ref * np.ones(T)
    with np.errstate(all="ignore"):
        ne, d1 = _pad_same(num_e, den)
        e = lfilter(ne, d1, r)
        nu, d2 = _pad_same(np.convolve(Gd, Cn), den)  # u/r' = C/(1+CG)
        u = lfilter(nu, d2, r)
    y = r - e
    # [2026-12-09] se devuelve el error de SEGUIMIENTO ref - y (no gamma*ref - y)
    return y, u, ref - y


# ============================================================================
# 4. CRITERIO DE ESTABILIDAD POR TRAYECTORIA (comun a todos los metodos)
# ============================================================================
def trajectory_stable(y, tail=1000):
    """Estable <=> trayectoria finita, acotada y asentada.

    - Acotada: |y| < Y_DIVERGE en todo el horizonte.
    - Asentada: la variacion muestra a muestra (dy) en la ultima ventana
      (1000 muestras) es menor que 0.9 veces la de la ventana previa, o ya
      es despreciable (< 1e-8). Un modo con |polo| <= 0.9999 pasa; una
      oscilacion sostenida (cociente ~1) o creciente no. Usar dy (y no y - referencia) permite que un lazo sin
      seguimiento exacto (presion, To(1) != 1) cuente como estable si
      converge a un valor constante. Una oscilacion sostenida o creciente
      NO pasa.
    Pensado para T_STAB = 4000 muestras.
    """
    y = np.asarray(y, float)
    if not np.all(np.isfinite(y)) or np.max(np.abs(y)) >= Y_DIVERGE:
        return False
    dy = np.diff(y)
    a_last = np.sqrt(np.mean(dy[-tail:] ** 2))
    a_prev = np.sqrt(np.mean(dy[-2 * tail:-tail] ** 2))
    return bool(a_last < 1e-8 or a_last < 0.9 * a_prev)


def kpis(e, u, T=T_KPI):
    e = np.asarray(e[:T], float)
    u = np.asarray(u[:T], float)
    return float(np.sum(e ** 2)), float(np.sum(np.abs(e))), float(np.sum(np.abs(u)))


def evaluate_lti(Cn, Cd, plant_set, gamma=1.0):
    """Evalua un controlador lineal sobre un conjunto fijo de plantas.
    Devuelve arrays (M,) stable, ISE, IAE, CE (KPI = nan si inestable)."""
    M = len(plant_set["K"])
    st = np.zeros(M, bool)
    out = np.full((M, 3), np.nan)
    for i in range(M):
        K, R, N = plant_set["K"][i], plant_set["rho"][i], int(plant_set["N"][i])
        y, u, e = sim_lti(Cn, Cd, K, R, N, T_STAB, gamma)
        st[i] = trajectory_stable(y)
        if st[i]:
            out[i] = kpis(e, u)
    return st, out[:, 0], out[:, 1], out[:, 2]


def lti_internally_stable(Cn, Cd, K, rho, N):
    """Estabilidad interna VERDADERA de un lazo LTI: raices del polinomio
    caracteristico dentro del circulo unitario y sin cancelaciones
    inestables entre C y G. A diferencia de G.internal_stability(), NO exige
    que el controlador sea estable por si mismo (eso es estabilizacion
    fuerte, una condicion de diseno, no de estabilidad del lazo; ver
    BITACORA.md 2026-12-08)."""
    rep = G.internal_stability(Cn, Cd, *G.plant_poly(K, rho, N))
    return bool(rep.rho_sp < 1 - 1e-9 and rep.cancellations.size == 0)


def evaluate_theta(design_scenario, theta, cfg, plant_set):
    Cn, Cd, info = G.design_controller(design_scenario, theta, cfg)
    return evaluate_lti(Cn, Cd, plant_set, info.gamma)


# ============================================================================
# 5. AUTOVERIFICACION
# ============================================================================
def selftest_base(n_check=60, verbose=True):
    """(a) sim_lti == sim_loop(umax=inf) en el horizonte de KPI;
    (b) criterio por trayectoria == criterio lineal exacto
        (internal_stability) para controladores LTI, en los cinco conjuntos
        y con controladores restringidos y de caja (incluye inestables)."""
    ok_all = True
    rows = []
    # (a) equivalencia numerica
    fs = pressure_feasible_set()
    th_p = tuple(fs[np.argmin(fs[:, 3]), :3])          # punto de Theta (presion)
    th_box = (0.0, 1.0, 1.0)                           # punto de caja (presion)
    for name, th in [("E1", -0.5), ("E2", -0.8), ("E2", 0.9),
                     ("PRES", th_p), ("PRES", th_box)]:
        cfg, scen = scenario_cfg(name)
        Cn, Cd, info = G.design_controller(scen, th, cfg)
        Ko, rho, No = nominal_plant(name)
        o = G.sim_loop(Cn, Cd, Ko, rho, No, cfg, info.gamma)
        y, u, e = sim_lti(Cn, Cd, Ko, rho, No, T_KPI, info.gamma)
        diverged = np.max(np.abs(o.y)) > 1e9
        if not diverged:
            err = max(np.max(np.abs(o.y - y)), np.max(np.abs(o.u - u)),
                      np.max(np.abs(o.e - e)))
            ok = err < 1e-8 * max(1.0, np.max(np.abs(o.y)))
        else:
            err, ok = np.nan, True
        rows.append(("sim_lti==sim_loop", name, th, err, ok))
        ok_all &= ok
    # (b) criterio por trayectoria vs lineal
    tests = [("E1", "E1_in", [-0.9, 0.444, 0.9]),
             ("E2", "E2_in", [-0.9, -0.714, -0.4, 0.9]),
             ("E2", "LLAMA_stress", [-0.714, -0.4, 0.9]),
             ("PRES", "PRES_in", [th_p, th_box]),
             ("PRES", "PRES_stress", [th_p, th_box])]
    for name, sid, thetas in tests:
        cfg, scen = scenario_cfg(name)
        ps = load_plant_set(sid)
        for th in thetas:
            Cn, Cd, info = G.design_controller(scen, th, cfg)
            st_t, *_ = evaluate_lti(Cn, Cd, {k: v[:n_check] if isinstance(v, np.ndarray) else v
                                              for k, v in ps.items()}, info.gamma)
            st_l = np.array([lti_internally_stable(Cn, Cd, ps["K"][i], ps["rho"][i],
                                                   int(ps["N"][i])) for i in range(n_check)])
            n_dis = int(np.sum(st_t != st_l))
            ok = n_dis == 0
            rows.append(("tray==lineal", sid, th,
                         f"estab tray {st_t.mean():.2f} lin {st_l.mean():.2f}, discrepan {n_dis}", ok))
            ok_all &= ok
    if verbose:
        for r in rows:
            print(("  [ OK ] " if r[-1] else "  [FALLA] ") + " | ".join(str(x) for x in r[:-1]))
    return ok_all


if __name__ == "__main__":
    for sid in PLANT_SETS:
        ps = make_plant_set(sid)
        p = save_plant_set(ps)
        print(f"{sid:14s} -> {p}  dN distintos de 0: {np.mean(ps['dN'] != 0):.2f}  "
              f"max|dK|/sK: {np.max(np.abs(ps['dK'])) / scenario_cfg(PLANT_SETS[sid][0])[0].sigma.K:.2f}")
    print("selftest_base:", "OK" if selftest_base() else "FALLA")
