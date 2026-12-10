"""
benchmarks_informe.py -- Metodos de comparacion del informe final.
Ver BITACORA.md 2026-12-08 ("Sintonia de los metodos de comparacion").

Todos se disenan con el modelo NOMINAL del lazo (Ko, rho, No, en muestras):
    y[k+1] = rho*y[k] + Ko*u[k-No]
y una agresividad comun: tau_c = theta = No + 0.5 muestras cuando el metodo
tiene velocidad objetivo; si no, el ajuste mas rapido con Ms <= 1.7.

  PI-SIMC  (llama)   Skogestad (2003): Kc = tau/(K(tau_c+theta)),
                     tau_I = min(tau, 4(tau_c+theta)).
  PI-Ms    (presion) max ganancia integral s.a. Ms <= 1.7 (tipo MIGO,
                     Astrom & Hagglund 2006).
  MPC                sin restricciones (no hay saturacion en el protocolo),
                     modelo nominal con retardo, perturbacion de salida
                     constante estimada con filtro de Kalman (offset-free),
                     costo sum (y-r)^2 + lambda sum du^2; lambda = el menor
                     de una rejilla con Ms <= 1.7.
  Adaptativo         autosintonizante indirecto (Astrom & Wittenmark): RLS
                     sobre (a, b) con retardo conocido + asignacion de polos
                     RST con accion integral; polo dominante e^(-1/tau_c).
  VRFT               Campi, Lecchini & Savaresi (2002): PI ajustado por
                     minimos cuadrados con datos de UN experimento sobre la
                     planta real (llama: lazo abierto con PRBS; presion: lazo
                     cerrado con el PI-Ms nominal, referencia PRBS), modelo de
                     referencia M = (1-p) z^-(No+1)/(1 - p z^-1), p=e^(-1/tau_c).
"""
import os
import sys
import numpy as np
from scipy.linalg import solve_discrete_are

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_gppi_corrected as G   # noqa: E402
import base_informe as B         # noqa: E402

MS_MAX = 1.7
MS_TARGET = {"LLAMA": 1.7, "PRES": 2.0}   # objetivo de robustez por lazo (aprobado 2026-12-09)
W_GRID = np.linspace(1e-4, np.pi, 3000)


# ============================================================================
# 0. Utilidades
# ============================================================================
def fopdt_equiv(Ko, rho, No):
    """Equivalente continuo (en muestras) del modelo discreto ZOH."""
    if rho < 1:
        K = Ko / (1 - rho)
        tau = -1.0 / np.log(rho)
    else:   # inestable: K/(tau s - 1), polo e^(1/tau) = rho
        K = Ko / (rho - 1)
        tau = 1.0 / np.log(rho)
    theta = No + 0.5
    return K, tau, theta


def ms_lti(Cn, Cd, Ko, rho, No):
    """Pico de sensibilidad del lazo LTI nominal (inf si es inestable)."""
    Gn, Gd = G.plant_poly(Ko, rho, No)
    chi = G.polyadd(np.convolve(Gd, Cd), np.convolve(Gn, Cn))
    if np.max(np.abs(G.roots_safe(chi))) >= 1 - 1e-9:
        return np.inf
    z = np.exp(1j * W_GRID)
    S = np.polyval(np.convolve(Gd, Cd), z) / np.polyval(chi, z)
    return float(np.max(np.abs(S)))


def pi_poly(Kc, Ki):
    """PI discreto C(z) = Kc + Ki z/(z-1)."""
    return np.array([Kc + Ki, -Kc]), np.array([1.0, -1.0])


# ============================================================================
# 1. Simulador generico (controladores con estado; para MPC, adaptativo y
#    el escenario dinamico). Mismo orden que sim_loop: medir y[k], calcular
#    u[k], avanzar y[k+1] = rho*y[k] + K*(u[k-N] + d_in[k-N]).
# ============================================================================
def simulate(ctrl, K, rho, N, T, r=None, d_in=None, n_meas=None, params=None):
    """ctrl: objeto con reset() y step(r_k, ym_k) -> u_k.
    r: referencia (array T) o escalar. d_in: perturbacion de carga en la
    entrada (array T). n_meas: ruido de medicion (array T). params: funcion
    k -> (K, rho) para cambios de planta en el tiempo (N fijo)."""
    r = B.REF * np.ones(T) if r is None else (np.ones(T) * r if np.isscalar(r) else r)
    d_in = np.zeros(T) if d_in is None else d_in
    n_meas = np.zeros(T) if n_meas is None else n_meas
    y = np.zeros(T + 1)
    u = np.zeros(T)
    ctrl.reset()
    ubuf = np.zeros(N + 1)          # ubuf[-1] = u[k-N] efectivo (con d_in)
    for k in range(T):
        ym = y[k] + n_meas[k]
        u[k] = ctrl.step(r[k], ym)
        ubuf = np.roll(ubuf, 1)
        ubuf[0] = u[k] + d_in[k]
        Kk, rk = (K, rho) if params is None else params(k)
        y[k + 1] = rk * y[k] + Kk * ubuf[N]
        if not np.isfinite(y[k + 1]) or abs(y[k + 1]) > 1e12:
            y[k + 1:] = np.sign(y[k + 1]) * 1e12 if np.isfinite(y[k + 1]) else 1e12
            u[k + 1:] = 0.0
            break
    e = r - y[:T]
    return y[:T], u, e


class LTIController:
    """Controlador C = Cn/Cd sobre e = gamma*r - y (igual que sim_loop)."""
    def __init__(self, Cn, Cd, gamma=1.0):
        Cd = np.asarray(Cd, float)
        self.cn = np.asarray(Cn, float) / Cd[0]
        self.cd = Cd / Cd[0]
        n = max(len(self.cn), len(self.cd))
        self.cn = np.concatenate([self.cn, np.zeros(n - len(self.cn))])
        self.cd = np.concatenate([self.cd, np.zeros(n - len(self.cd))])
        self.gamma = gamma

    def reset(self):
        self.eh = np.zeros(len(self.cn))
        self.uh = np.zeros(len(self.cd))

    def step(self, r, ym):
        self.eh = np.roll(self.eh, 1)
        self.eh[0] = self.gamma * r - ym
        u = self.cn @ self.eh - self.cd[1:] @ self.uh[:-1]
        self.uh = np.roll(self.uh, 1)
        self.uh[0] = u
        return u


# ============================================================================
# 2. PI
# ============================================================================
def pi_simc(Ko, rho, No):
    K, tau, theta = fopdt_equiv(Ko, rho, No)
    tc = theta
    Kc = tau / (K * (tc + theta))
    tI = min(tau, 4 * (tc + theta))
    return pi_poly(Kc, Kc / tI), dict(Kc=Kc, tauI=tI)


def pi_ms(Ko, rho, No, ms_max=MS_MAX):
    """Max Ki s.a. Ms <= ms_max (rejilla log en Kc, busqueda en Ki)."""
    best = None
    for Kc in np.logspace(-3, 1, 120):
        lo, hi = 0.0, None
        for Ki in np.logspace(-6, 0, 80):
            ms = ms_lti(*pi_poly(Kc, Ki), Ko, rho, No)
            if ms <= ms_max:
                lo = Ki
            elif lo > 0:
                break
        if lo > 0 and (best is None or lo > best[1]):
            best = (Kc, lo)
    if best is None:
        raise ValueError("pi_ms: ningun PI cumple Ms <= %.2f" % ms_max)
    Kc, Ki = best
    return pi_poly(Kc, Ki), dict(Kc=Kc, Ki=Ki, Ms=ms_lti(*pi_poly(Kc, Ki), Ko, rho, No))


# ============================================================================
# 3. MPC (sin restricciones, offset-free con perturbacion de salida)
# ============================================================================
def _ss_delay(Ko, rho, No):
    """x = [y_k, u_{k-1}, ..., u_{k-No}] ; y_{k+1} = rho y + Ko u_{k-No}."""
    n = No + 1
    A = np.zeros((n, n))
    Bm = np.zeros(n)
    A[0, 0] = rho
    if No == 0:
        Bm[0] = Ko
    else:
        A[0, n - 1] = Ko
        Bm[1] = 1.0
        for i in range(2, n):
            A[i, i - 1] = 1.0
    Cm = np.zeros(n)
    Cm[0] = 1.0
    return A, Bm, Cm


class MPC:
    def __init__(self, Ko, rho, No, lam, Np=40, Nu=5, qy=0.1, qd=1.0, rv=1.0):
        A, Bm, Cm = _ss_delay(Ko, rho, No)
        n = A.shape[0]
        self.A = np.block([[A, np.zeros((n, 1))], [np.zeros((1, n)), np.ones((1, 1))]])
        self.B = np.concatenate([Bm, [0.0]])
        self.C = np.concatenate([Cm, [1.0]])
        self.n = n + 1
        Q = np.zeros((self.n, self.n))
        Q[0, 0] = qy
        Q[-1, -1] = qd
        P = solve_discrete_are(self.A.T, self.C[:, None], Q, np.array([[rv]]))
        self.L = P @ self.C / (self.C @ P @ self.C + rv)
        # Prediccion lineal: Y = F x_hat + Phi dU, con u_{k+j} = u_{k-1} + sum dU
        self.Np, self.Nu = Np, Nu
        def pred(x, uprev, dU):
            out = np.zeros(Np)
            u = uprev
            for i in range(Np):
                if i < Nu:
                    u = u + dU[i]
                x = self.A @ x + self.B * u
                out[i] = self.C @ x
            return out
        F = np.column_stack([pred(np.eye(self.n)[j], 0.0, np.zeros(Nu)) for j in range(self.n)])
        Fu = pred(np.zeros(self.n), 1.0, np.zeros(Nu))
        Phi = np.column_stack([pred(np.zeros(self.n), 0.0, np.eye(Nu)[j]) for j in range(Nu)])
        H = np.linalg.solve(Phi.T @ Phi + lam * np.eye(Nu), Phi.T)
        self.Kr = H[0].sum()
        self.Kx = H[0] @ F
        self.Ku = H[0] @ Fu

    def reset(self):
        self.xp = np.zeros(self.n)     # x_hat(k|k-1)
        self.up = 0.0

    def step(self, r, ym):
        x = self.xp + self.L * (ym - self.C @ self.xp)
        du = self.Kr * r - self.Kx @ x - self.Ku * self.up
        u = self.up + du
        self.xp = self.A @ x + self.B * u
        self.up = u
        return u


def ms_sim(ctrl, Ko, rho, No, T=3000):
    """Ms numerico: S = transferencia de perturbacion aditiva de medicion
    (impulso) a y medida, por DTFT de la respuesta al impulso."""
    w = np.zeros(T)
    w[0] = 1.0
    y, u, e = simulate(ctrl, Ko, rho, No, T, r=0.0, n_meas=w)
    ym = y + w
    if not np.all(np.isfinite(ym)) or np.max(np.abs(ym)) > 1e6 or np.max(np.abs(ym[-500:])) > 1e-6:
        return np.inf
    return float(np.max(np.abs(np.fft.rfft(ym, n=16384))))


def mpc_tuned(Ko, rho, No, ms_max=MS_MAX):
    """Menor lambda (mas agresivo) de una rejilla log con Ms <= ms_max.
    Si ningun lambda lo logra (planta inestable: el MPC no baja de Ms~2.0),
    se usa el ajuste MAS ROBUSTO alcanzable: minimo Ms sobre lambda y la
    ponderacion del observador qy (se reporta; ver BITACORA.md)."""
    cands = []
    for qy in (0.1, 1.0, 10.0):
        for lam in np.logspace(-3, 5, 60):
            c = MPC(Ko, rho, No, lam, qy=qy)
            ms = ms_sim(c, Ko, rho, No)
            if ms <= ms_max:
                cands.append((lam, qy, ms, c))
                break
    if cands:   # el mas agresivo (menor lambda) que cumple el objetivo
        lam, qy, ms, c = min(cands, key=lambda t: t[0])
        return c, dict(lam=lam, qy=qy, Ms=ms, objetivo_cumplido=1.0)
    best = (np.inf, None, None)
    for qy in (0.1, 1.0, 10.0):
        for lam in np.logspace(-1, 6, 36):
            ms = ms_sim(MPC(Ko, rho, No, lam, qy=qy), Ko, rho, No)
            if ms < best[0]:
                best = (ms, lam, qy)
    ms, lam, qy = best
    return MPC(Ko, rho, No, lam, qy=qy), dict(lam=lam, qy=qy, Ms=ms, objetivo_cumplido=0.0)


# ============================================================================
# 4. Adaptativo indirecto (RLS + asignacion de polos RST con integrador)
# ============================================================================
class AdaptiveSTR:
    def __init__(self, Ko, rho, No, lam_f=0.995, p0=1e-2, po=0.5, trace_max=10.0):
        self.No, self.d = No, No + 1
        self.th0 = np.array([rho, Ko])
        self.lam_f, self.p0, self.trace_max = lam_f, p0, trace_max
        theta = No + 0.5
        pm = np.exp(-1.0 / theta)
        # Am*Ao, grado No+2: (1 - pm q^-1)(1 - po q^-1)^(No+1)
        poly = np.array([1.0, -pm])
        for _ in range(No + 1):
            poly = np.convolve(poly, [1.0, -po])
        self.AmAo = poly

    def reset(self):
        self.th = self.th0.copy()
        self.P = self.p0 * np.eye(2)
        self.yh = np.zeros(2)                 # y[k], y[k-1]
        self.uh = np.zeros(self.d + 2)        # u[k-1], u[k-2], ...
        self.du_h = np.zeros(self.d + 1)      # du[k-1], ...
        self._design()

    def _design(self):
        a, b = self.th
        if abs(b) < 1e-6:
            b = 1e-6 * np.sign(b) if b != 0 else 1e-6
        No, d = self.No, self.d
        # A'(q^-1) = (1 - a q^-1)(1 - q^-1) = 1 + a1 q^-1 + a2 q^-2
        Ap = np.convolve([1.0, -a], [1.0, -1.0])
        # Incognitas: R = 1 + r1 q^-1 + ... + r_{d-1} q^-(d-1) (No coef.), S = s0 + s1 q^-1
        # A' R + b q^-d S = AmAo  (grado d+1 = No+2)
        nR = d - 1
        nunk = nR + 2
        M = np.zeros((d + 2, nunk))
        rhs = self.AmAo.copy()
        rhs[:3] -= Ap   # termino de R con r0 = 1
        for j in range(nR):            # r_{j+1} multiplica A' desplazado j+1
            M[j + 1:j + 4, j] += Ap
        M[d, nR] += b                  # s0 q^-d
        M[d + 1, nR + 1] += b          # s1 q^-(d+1)
        sol = np.linalg.lstsq(M[1:], rhs[1:], rcond=None)[0]
        self.R = np.concatenate([[1.0], sol[:nR]])
        self.S = sol[nR:]
        self.T = self.S.sum()

    def step(self, r, ym):
        # RLS: y[k] = a y[k-1] + b u[k-d]
        phi = np.array([self.yh[0], self.uh[self.d - 1]])
        err = ym - phi @ self.th
        Pphi = self.P @ phi
        g = Pphi / (self.lam_f + phi @ Pphi)
        self.th = self.th + g * err
        self.P = (self.P - np.outer(g, Pphi)) / self.lam_f
        if np.trace(self.P) > self.trace_max:
            self.P *= self.trace_max / np.trace(self.P)
        self.yh = np.array([ym, self.yh[0]])
        self._design()
        # Ley: R(q^-1) du[k] = T r[k] - S(q^-1) y[k]
        du = self.T * r - self.S[0] * ym - self.S[1] * self.yprev_for_S() \
            - self.R[1:] @ self.du_h[:len(self.R) - 1]
        u = self.uh[0] + du
        self.du_h = np.roll(self.du_h, 1)
        self.du_h[0] = du
        self.uh = np.roll(self.uh, 1)
        self.uh[0] = u
        return u

    def yprev_for_S(self):
        return self.yh[1]


# ============================================================================
# 5. VRFT (PI)
# ============================================================================
def _prbs(T, period=10, seed=7):
    rng = np.random.default_rng(seed)
    n = int(np.ceil(T / period))
    return np.repeat(rng.choice([-1.0, 1.0], n), period)[:T]


def vrft_pi(K, rho, N, No_nom, stabilizing=None, T=600):
    """PI por VRFT con datos de un experimento sobre la planta (K, rho, N).
    No_nom: retardo NOMINAL (el modelo de referencia lo usa; el disenador no
    conoce el retardo real). stabilizing: (Cn, Cd) para experimento en lazo
    cerrado (planta inestable); None = lazo abierto.
    Devuelve (Cn, Cd) o None si el experimento diverge."""
    sig = _prbs(T)
    if stabilizing is None:
        u = sig.copy()
        y = np.zeros(T)
        for k in range(T - 1):
            y[k + 1] = rho * y[k] + (K * u[k - N] if k - N >= 0 else 0.0)
    else:
        c = LTIController(*stabilizing)
        y, u, _ = simulate(c, K, rho, N, T, r=sig)
    if not np.all(np.isfinite(y)) or np.max(np.abs(y)) > 1e6:
        return None
    theta = No_nom + 0.5
    p = np.exp(-1.0 / theta)
    d = No_nom + 1
    # r_v[k] = (y[k+d] - p y[k+d-1]) / (1-p)
    n = T - d
    rv = (y[d:d + n] - p * y[d - 1:d - 1 + n]) / (1 - p)
    ev = rv - y[:n]
    uu = u[:n]
    # Filtro L = M(1-M): M = (1-p) q^-d/(1 - p q^-1)
    from scipy.signal import lfilter
    Mb = np.concatenate([np.zeros(d), [1 - p]])
    Ma = np.array([1.0, -p])
    def L(x):                      # L x = M x - M(M x)
        m = lfilter(Mb, Ma, x)
        return m - lfilter(Mb, Ma, m)
    phi1 = L(ev)
    phi2 = L(np.cumsum(ev))       # z/(z-1) e = suma acumulada
    uL = L(uu)
    Phi = np.column_stack([phi1, phi2])
    Kc, Ki = np.linalg.lstsq(Phi, uL, rcond=None)[0]
    return pi_poly(Kc, Ki)


# ============================================================================
# 6. Construccion por lazo
# ============================================================================
def build_nominal(loop):
    """Devuelve dict con los controladores nominales y su sintonia.
    loop: 'LLAMA' (E1/E2 comparten planta nominal) o 'PRES'."""
    esc = "E1" if loop == "LLAMA" else "PRES"
    Ko, rho, No = B.nominal_plant(esc)
    out = dict(Ko=Ko, rho=rho, No=No)
    ms_t = MS_TARGET[loop]
    if loop == "LLAMA":
        (Cn, Cd), info = pi_simc(Ko, rho, No)
        out["PI"] = (Cn, Cd, dict(info, regla="SIMC", Ms=ms_lti(Cn, Cd, Ko, rho, No)))
    else:
        (Cn, Cd), info = pi_ms(Ko, rho, No, ms_max=ms_t)
        out["PI"] = (Cn, Cd, dict(info, regla=f"max Ki s.a. Ms<={ms_t}"))
    mpc, info = mpc_tuned(Ko, rho, No, ms_max=ms_t)
    out["MPC"] = (mpc, info)
    out["ADAPT"] = AdaptiveSTR(Ko, rho, No)
    return out


if __name__ == "__main__":
    for loop in ("LLAMA", "PRES"):
        nb = build_nominal(loop)
        Ko, rho, No = nb["Ko"], nb["rho"], nb["No"]
        print(f"== {loop}: Ko={Ko:.4f} rho={rho:.4f} No={No}")
        Cn, Cd, info = nb["PI"]
        print("  PI   :", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in info.items()})
        print("  MPC  :", {k: round(v, 5) for k, v in nb["MPC"][1].items()})
        stab = None if loop == "LLAMA" else (Cn, Cd)
        vr = vrft_pi(Ko, rho, No, No, stabilizing=stab)
        print("  VRFT (planta nominal): Kc=%.5f Ki=%.5f Ms=%.3f" % (-vr[0][1], vr[0][0] + vr[0][1],
                                                                     ms_lti(*vr, Ko, rho, No)))
        for name, c in [("PI", LTIController(Cn, Cd)), ("MPC", nb["MPC"][0]),
                        ("ADAPT", nb["ADAPT"]), ("VRFT", LTIController(*vr))]:
            y, u, e = simulate(c, Ko, rho, No, 4000)
            st = B.trajectory_stable(y)
            print(f"  {name:6s} nominal: estable={st}  ISE={np.sum(e[:400]**2):8.3f} "
                  f"IAE={np.sum(np.abs(e[:400])):8.3f} CE={np.sum(np.abs(u[:400])):8.3f} "
                  f"y(400)={y[399]:.4f} max|u|={np.max(np.abs(u[:400])):.3f}")
