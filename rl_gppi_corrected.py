"""
rl_gppi_corrected.py
Port a Python del nucleo de control de RL_GPPI_Controller_rev4.m.txt
(funcion MATLAB RL_GPPI_corrected), que es la implementacion de referencia
del manuscrito main_RL_GPPI_MDPI_rev4.tex.

Traduccion 1:1, funcion por funcion, del script MATLAB/Octave original.
No incluye todavia agentes de RL profundo (PPO/DDPG/TD3): eso se decide en
una fase posterior. El unico agente presente es el mismo gradiente escalar
proyectado (Robbins-Monro) que hay en el original (rl_train).

Convenciones de traduccion:
  - Los "struct" de MATLAB (cfg, info, rep, res, out, kpi) se representan con
    types.SimpleNamespace, para poder escribir cfg.stable.Ko tal como en el
    original.
  - Los polinomios se representan como arrays 1-D de coeficientes de mayor a
    menor grado, exactamente como en MATLAB (conv -> np.convolve,
    polyval -> np.polyval, misma convencion).
  - sim_loop() preserva la indexacion 1-basada del original asignando un
    elemento extra (indice 0) que no se usa, para minimizar el riesgo de un
    error de traduccion por desfase de indices.
  - La aleatoriedad usa el estado global de numpy.random (via set_seed), como
    el original usa rng()/randn() globales de MATLAB. Los numeros exactos de
    las secciones que dependen de muestreo aleatorio (Monte Carlo, RL) no
    coincidiran bit a bit con Octave/MATLAB porque los generadores son
    distintos; lo que se verifica por igual es el comportamiento
    (tasas de estabilidad, ordenes de magnitud, que las pruebas pasen).
    Las secciones deterministas (design_report, selftest T1-T9, T11) sí deben
    coincidir con Octave hasta el redondeo de impresion.

Referencia cruzada: el archivo original se ejecuto bajo GNU Octave 11.3.0
(instalado solo para esta verificacion) y su salida de 'selftest' y 'design'
se guardo en la carpeta padre para comparar contra este port.
"""

from __future__ import annotations

import copy
import os
import sys
import time
import warnings
from types import SimpleNamespace as NS

import numpy as np

EPS = np.finfo(float).eps


# ============================================================================
# CONFIGURACION
# ============================================================================
def default_cfg() -> NS:
    cfg = NS()
    # Planta estable de referencia (ecuacion (74) del manuscrito).
    cfg.stable = NS(Ko=2.0, rho=0.5, No=5)
    # Planta inestable de referencia (ecuacion (77)).
    cfg.unstable = NS(Ko=3.0, rho=2.0, No=5)

    cfg.a0_nominal = -0.5   # parametro de diseno del caso estable
    cfg.a0_box = 0.9        # caja historica (no restringida) |a0| <= 0.9

    # Desviaciones tipicas ABSOLUTAS de (dK, drho, dN). dN se redondea a entero.
    cfg.sigma = NS(K=0.03, rho=0.01, N=1.0)
    cfg.dNmax = 2           # excursion maxima del retardo (entero)
    cfg.umax = 30.0         # saturacion del actuador
    cfg.Tsim = 400          # horizonte de simulacion (muestras)
    cfg.Tshort = 140        # horizonte corto usado en la version anterior
    cfg.ref = 1.0

    cfg.M = 300              # realizaciones Monte Carlo
    cfg.seeds = list(range(1, 11))  # semillas independientes (M8)
    cfg.n_ep = 120            # episodios de RL por semilla
    cfg.alpha0 = 0.05         # paso inicial Robbins-Monro
    cfg.beta = 0.7            # exponente del paso, en (1/2, 1]
    cfg.expl = 0.15           # desviacion de exploracion

    cfg.Ngrid = 20001         # malla de frecuencias para normas Hinf

    cfg.outdir = "resultados_RL_GPPI_py"
    cfg.make_plots = False
    return cfg


def applied_stable_cfg() -> NS:
    """Caso aplicado del lazo estable (temperatura de llama/hogar de una
    caldera), para reemplazar el benchmark abstracto (Ko=2,rho=0.5,No=5) en
    el experimento de ablacion E1/E2. Receta de discretizacion ZOH y valores
    fisicos en TRABAJO_ACTUAL/valorescasofisico.txt (Ts=1s, tau=20s, L=6s,
    Kc=3 C/%).

    sigma_K/sigma_rho/sigma_N se derivan de los RANGOS fisicos que da ese
    archivo (10-15% de K; 10% de tau, propagado a traves de
    rho=exp(-Ts/tau); 1-2 muestras) tomando el PUNTO MEDIO de cada rango.

    [2026-10-18] El punto medio se verifico con un barrido exploratorio
    (sigma_K en {10,12.5,15}% x sigma_N en {1,1.5,2} muestras, ver
    BITACORA.md seccion 9): la conclusion cualitativa del experimento
    E1/E2 (restriccion casi gratis en E1, decisiva en E2) es identica en
    las 9 combinaciones; el punto medio cae cerca del centro del rango de
    resultados observado (no sesga el resultado). Punto cerrado, ver
    BITACORA.md seccion 7.1.

    No devuelve un cfg completo: se usa como `cfg.stable` + `cfg.sigma.rho`
    sobre un `default_cfg()` ya construido (ver
    `rl_deep_agents.compare_stable_e1_applied/compare_stable2dof_e2_applied`),
    igual que `compare_stable_e1/compare_stable2dof_e2` hacen con el
    benchmark abstracto.
    """
    Ts, tau, L, Kc = 1.0, 20.0, 6.0, 3.0
    rho = np.exp(-Ts / tau)
    Ko = Kc * (1.0 - rho)
    No = round(L / Ts)
    sigma_K = 0.125 * Ko                              # punto medio de 10-15%
    sigma_rho = (Ts / tau ** 2) * rho * (0.10 * tau)   # 10% de tau, propagado
    sigma_N = 1.5                                      # punto medio de 1-2
    return NS(stable=NS(Ko=Ko, rho=rho, No=No),
              sigma_K=sigma_K, sigma_rho=sigma_rho, sigma_N=sigma_N)


def copy_cfg(cfg: NS) -> NS:
    """Copia por valor de cfg, para imitar la semantica de struct de MATLAB."""
    return copy.deepcopy(cfg)


# ============================================================================
# 1. NUCLEO DE TEORIA DE CONTROL
# ============================================================================
def plant_poly(Ko, rho, No):
    """Go(z) = Ko/(z-rho) * z^-No como cociente de polinomios."""
    Gn = np.array([float(Ko)])
    Gd = np.convolve([1.0, -rho], [1.0] + [0.0] * No)
    return Gn, Gd


def To_stable(a0, No):
    """To(z) = (1+a0) / (z^No (z+a0)), Teorema 1."""
    Tn = np.array([1.0 + a0])
    Td = np.convolve([1.0] + [0.0] * No, [1.0, a0])
    return Tn, Td


def hinf_To_stable(a0):
    """Expresion cerrada exacta (C2). Vale 1 si a0<=0 y >1 si a0>0."""
    return (1.0 + a0) / (1.0 - abs(a0))


def To_unstable_theorem2(rho, No):
    """Diseno del Teorema 2 (GPP de norma minima dentro de su clase):
    To(z) = (1-rho^2) rho^No / (1 - rho z) * z^-No."""
    Tn = np.array([(1.0 - rho ** 2) * rho ** No])
    Td = np.convolve([-rho, 1.0], [1.0] + [0.0] * No)
    return Tn, Td


def hinf_To_unstable(rho, No):
    """Norma Hinf corregida del diseno del Teorema 2 (C1).

    sup_w |To| = |1-rho^2| |rho|^No * max_w 1/|1 - rho e^{jw}|
    y min_w |1 - rho e^{jw}| = ||rho|-1|, alcanzado en w*=0 si rho>0 y
    en w*=pi si rho<0. La expresion publicada |(rho+1) rho^No| corresponde a
    evaluar el minimo en w=0 siempre, y solo coincide cuando rho>1.
    """
    if abs(rho) <= 1:
        raise ValueError(
            "hinf_To_unstable: el Teorema 2 exige |rho|>1. "
            "Para plantas estables use hinf_To_stable (hallazgo C2)."
        )
    nrm = abs(1.0 - rho ** 2) * abs(rho) ** No / (abs(rho) - 1.0)
    nrm_wrong = abs((1.0 + rho) * rho ** No)  # formula publicada, solo rho>1
    w_star = 0.0 if rho > 0 else np.pi
    return nrm, nrm_wrong, w_star


def np_lower_bound(rho, No):
    """Cota fundamental de Nevanlinna-Pick (C6): min ||To||inf = |rho|^No."""
    return abs(rho) ** No


def admissible_a0(dGinf):
    """Conjunto admisible cerrado del caso estable (C3):
    (1+a0)/(1-|a0|) <= 1/||dG||inf  <=>  a0 <= (1-||dG||inf)/(1+||dG||inf)."""
    return (1.0 - dGinf) / (1.0 + dGinf)


def admissible_KT(a0, Ko, dK):
    """Cota correcta de la ganancia del diseno 2DOF (E23)."""
    return (1.0 - abs(a0)) * abs(Ko) / abs(dK)


def To_youla(rho, No, w):
    """Parametrizacion de Youla con interpolacion incorporada (C4).

    To(z) = z^-No Q(z), Q(z) = rho^No + B(z) W(z),
    B(z) = (z-rho)/(1-rho z) pasa-todo, cero en rho y polo en 1/rho.
    Toda eleccion de W estable produce un lazo internamente estable.
    Aqui W(z) = w (constante); w = 0 recupera el optimo de Nevanlinna-Pick.
    """
    Qn = np.array([w - rho ** (No + 1), rho ** No - w * rho])
    Qd = np.array([-rho, 1.0])
    Tn = Qn
    Td = np.convolve(Qd, [1.0] + [0.0] * No)
    return Tn, Td


def To_youla_filtered(rho, No, Wn, Wd):
    """Parametrizacion de Youla con W(z) = Wn(z)/Wd(z) GENERAL (filtro, no
    necesariamente constante), generalizando To_youla(). Misma formula:

    To(z) = z^-No Q(z),   Q(z) = rho^No + B(z) W(z),
    B(z) = (z-rho)/(1-rho z).

    Con W racional, Q se combina sobre un denominador comun Bd*Wd:
    Q(z) = [rho^No * Bd(z) * Wd(z) + Bn(z) * Wn(z)] / [Bd(z) * Wd(z)].

    Wn, Wd: coeficientes de mayor a menor grado (misma convencion del
    resto del modulo). Wd debe tener todas sus raices DENTRO del circulo
    unitario para que W sea estable -condicion que exige el Teorema de
    parametrizacion-; esta funcion no lo verifica, queda a cargo de quien
    la llama (ver controller_poles_stable() / selftest).

    Motivacion (ver DECISION.txt en python_port_OLD y BITACORA.md seccion
    7.1): con W(z)=w CONSTANTE, el controlador
    resultante tiene un polo de magnitud |rho| -es decir, es el mismo
    inestable que la planta, por construccion (Remark rem:deadbeat del
    manuscrito)-, lo que lo hace no realizable en la practica (diverge
    numericamente desde cualquier condicion inicial de arranque, aunque el
    LAZO sea internamente estable en el sentido lineal/ideal). Un W(z)
    filtrado (con su propio polo y cero) puede evitar eso -ver
    controller_poles_stable().

    [CORRECCION 2026-12-08, informe final -- ver BITACORA.md] La planta
    Ko z^-No/(z-rho) tiene grado relativo No+1, no No. Con To = z^-No Q y Q
    bipropio, To tenia grado relativo No y el controlador C=To/((1-To)G)
    resultaba IMPROPIO (no causal); sim_loop lo implementaba en silencio
    como C*z^-1 (otro controlador), y el certificado se calculaba sobre el
    disenado, irrealizable. Correccion: usar d = No+1 en lugar de No:
        To(z) = z^-(No+1) Q(z),  Q(z) = rho^(No+1) + B(z) W(z),
    que conserva To(rho)=1 (interpolacion del polo inestable) y da un C
    bipropio. La cota fundamental pasa a min||To||inf = |rho|^(No+1).
    """
    d = No + 1
    Bn = np.array([1.0, -rho])
    Bd = np.array([-rho, 1.0])
    Qd = np.convolve(Bd, Wd)
    Qn = polyadd(rho ** d * Qd, np.convolve(Bn, Wn))
    Tn = Qn
    Td = np.convolve(Qd, [1.0] + [0.0] * d)
    return Tn, Td


def controller_from_To(Tn, Td, Gn, Gd):
    """C = To / ((1-To) Go) = Tn*Gd / ((Td-Tn)*Gn)."""
    Cn = np.convolve(Tn, Gd)
    Cd = np.convolve(polyadd(Td, -np.asarray(Tn, dtype=float)), Gn)
    Cn, Cd = poly_coprime(Cn, Cd)
    return Cn, Cd


def gppi_alphas(rho, a0, No):
    """Coeficientes predictivos del Teorema 1, ecuacion (12)."""
    alphas = np.zeros(No + 1)
    alphas[No] = -(rho + a0) / (1.0 - rho)
    alphas[0] = (1.0 + a0) / (1.0 - rho)
    return alphas


def internal_stability(Cn, Cd, Gn, Gd, tol=1e-6):
    """Verificacion sin minreal (C11).

    El lazo es internamente estable si y solo si el polinomio caracteristico
    de la representacion coprima tiene todas sus raices dentro del circulo
    unitario Y no hay cancelaciones inestables entre C y G.

    [ENREVISION, agregado en TRABAJO_ACTUAL 2026-10-15] Se agrega una
    tercera condicion: que el controlador MISMO (Cd, ya reducido a su forma
    coprima) no tenga polos fuera del circulo unitario. Esta condicion NO
    es redundante con las dos anteriores: se confirmo empiricamente (caso
    unstable, rho_o=2, No=5, W=0 -el benchmark del manuscrito-) que chi
    puede tener rho_sp << 1 (practicamente "deadbeat", polos cerca del
    origen) mientras el controlador tiene un polo propio de magnitud 2,
    SIN que ese polo aparezca como raiz de chi (verificado: chi evaluado en
    ese polo es distinto de cero) -- el polo del controlador no se cancela
    con nada porque Gn (sin ceros, para esta familia de plantas) nunca
    puede cancelarlo. El criterio anterior (sin esta tercera condicion)
    marcaba ese diseno como "internamente estable" para la planta NOMINAL
    sin perturbar, mientras la simulacion real (sim_loop) diverge
    deterministicamente a partir de la muestra 6 (ISE~1e23): la cancelacion
    algebraica de chi es exacta solo bajo historia infinita/ideal, no bajo
    la recursion causal simulada desde historia cero, que excita el modo
    inestable propio del controlador de inmediato. Ver BITACORA.md y
    Remark rem:deadbeat / rem:deadbeat-confirmed en MANUSCRITOACTUAL.tex.

    [ENREVISION, 2026-10-15, continuacion] Esta tercera condicion se
    ACOTA a plantas de lazo abierto inestables (Gd tiene al menos un polo
    de modulo > 1). Se probo primero sin acotar (para CUALQUIER escenario)
    y dio falsos positivos en los escenarios 'stable'/'stable2dof' (E1/E2):
    sus controladores tambien pueden tener un polo propio fuera del
    circulo unitario (p.ej. a0>0 en el caso estable), pero ese polo no
    esta ligado al polo de la planta -que ahi es estable- y, verificado
    simulando la trayectoria COMPLETA (no solo el valor final), nunca se
    excita: no hay divergencia en ningun punto. El mecanismo diagnosticado
    (polo del controlador atado al polo inestable de la planta, via la
    construccion de Blaschke/Youla) solo aplica cuando la planta misma es
    inestable -es ahi donde Remark rem:deadbeat ya advertia del problema-,
    asi que la condicion nueva solo se evalua en ese caso.
    """
    Cn, Cd = poly_coprime(Cn, Cd, tol)
    Gn, Gd = poly_coprime(Gn, Gd, tol)

    chi = polyadd(np.convolve(Cd, Gd), np.convolve(Cn, Gn))
    r = roots_safe(chi)
    rep = NS()
    rep.char_roots = r
    rep.rho_sp = float(np.max(np.abs(r))) if r.size else 0.0

    canc1 = common_unstable_roots(Cn, Gd, tol)
    canc2 = common_unstable_roots(Cd, Gn, tol)
    rep.cancellations = np.concatenate([canc1, canc2])

    pg = roots_safe(Gd)
    pu = pg[np.abs(pg) > 1 + tol]
    rep.S_at_unstable = np.zeros(len(pu), dtype=complex)
    CdGd = np.convolve(Cd, Gd)
    for i, p in enumerate(pu):
        zp = p * (1 + 1e-6)  # evaluacion desplazada: en el polo es 0/0
        num = np.polyval(CdGd, zp)
        den = np.polyval(chi, zp)
        rep.S_at_unstable[i] = np.inf if abs(den) < EPS else num / den
    rep.unstable_poles = pu

    rep.controller_poles = roots_safe(Cd)
    rep.plant_open_loop_unstable = bool(pu.size > 0)
    # Solo se marca inestable un polo ESTRICTAMENTE fuera del circulo unitario
    # (magnitud > 1+tol): un polo integrador exacto en z=1 (accion integral
    # de un PI/GPPI, legitima y esperada) NO cuenta como inestable. Y solo se
    # exige esto cuando la planta misma es inestable en lazo abierto (ver
    # docstring): para plantas estables un polo propio "suelto" del
    # controlador no esta ligado a nada de la planta y puede no excitarse
    # nunca -exigirlo ahi da falsos positivos, confirmado empiricamente.
    if rep.plant_open_loop_unstable:
        rep.controller_stable = bool(np.all(np.abs(rep.controller_poles) <= 1 + tol)) \
            if rep.controller_poles.size else True
    else:
        rep.controller_stable = True

    rep.internally_stable = bool(
        rep.rho_sp < 1 - 1e-9
        and rep.cancellations.size == 0
        and rep.controller_stable
    )
    return rep


def common_unstable_roots(p1, p2, tol=1e-6):
    """Raices comunes de modulo >= 1 (cancelaciones ilicitas)."""
    r1 = roots_safe(p1)
    r2 = roots_safe(p2)
    c = []
    for i in range(len(r1)):
        if abs(r1[i]) > 1 - tol:
            d = np.min(np.abs(r2 - r1[i])) if r2.size else np.inf
            if d < 1e-4:
                c.append(r1[i])
    return np.array(c, dtype=complex)


def hinf_norm_poly(num, den, Ngrid=20001):
    """Norma Hinf por malla de frecuencias sobre el circulo unitario."""
    w = np.linspace(0, np.pi, Ngrid)
    z = np.exp(1j * w)
    nv = np.polyval(num, z)
    dv = np.polyval(den, z)
    mag = np.abs(nv / dv)
    return float(np.max(mag[np.isfinite(mag)]))


# ============================================================================
# 2. INCERTIDUMBRE CON VARIANZA CALIBRADA
# ============================================================================
def sample_uncertainty(dist, sigma, n):
    """Muestreo de media cero y varianza sigma^2 para las tres familias.

    La calibracion es explicita (C7): muestrear la uniforme con soporte
    +-sigma tendria varianza sigma^2/3, que es incorrecto.
    """
    d = dist.lower()
    if d == "gaussian":
        return sigma * np.random.randn(n)
    if d == "uniform":
        b = np.sqrt(3.0) * sigma
        return b * (2.0 * np.random.rand(n) - 1.0)
    if d == "chi2":
        nu = 4
        c = sigma / np.sqrt(2.0 * nu)
        Z = np.sum(np.random.randn(n, nu) ** 2, axis=1)
        return c * (Z - nu)
    raise ValueError(f"Distribucion no soportada: {dist}")


def delta_struct(dist, cfg, dNmax):
    """Una realizacion de (dK, drho, dN) con dN entero acotado."""
    s = NS()
    s.dK = float(sample_uncertainty(dist, cfg.sigma.K, 1)[0])
    s.drho = float(sample_uncertainty(dist, cfg.sigma.rho, 1)[0])
    raw = float(sample_uncertainty(dist, cfg.sigma.N, 1)[0])
    s.dN = int(max(-dNmax, min(dNmax, round(raw))))
    return s


# ============================================================================
# 3. LAZO CERRADO: MATRIZ COMPANERA DE DIMENSION FIJA (M3)
# ============================================================================
def Acl_companion(Cn, Cd, Gn, Gd, nmax):
    """Realizacion companera del polinomio caracteristico, embebida en
    dimension fija nmax, para que un cambio entero del retardo reindexe
    coeficientes dentro de la MISMA matriz (hallazgo M3)."""
    chi = polyadd(np.convolve(Cd, Gd), np.convolve(Cn, Gn))
    chi = chi / chi[0]
    a = chi[1:]
    n = len(a)
    if n > nmax:
        raise ValueError(f"Acl_companion: grado {n} supera nmax={nmax}")
    A = np.zeros((nmax, nmax))
    A[0, :n] = -a
    if n > 1:
        A[1:n, 0:n - 1] = np.eye(n - 1)
    return A


def dG_budget(cfg, scen, include_delay):
    """Presupuesto de incertidumbre multiplicativa a 3 sigma, sumado por
    desigualdad triangular sobre las tres fuentes. Define el conjunto
    admisible (C3): sin el, la restriccion no depende de la incertidumbre."""
    p = getattr(cfg, scen)
    dK = 3 * cfg.sigma.K
    dR = 3 * cfg.sigma.rho
    dG = abs(dK) / abs(p.Ko) + abs(dR) / abs(1 - p.rho - dR)
    if include_delay:
        dG += 2  # ||z^-dN - 1||inf = 2, independientemente de dN
    return dG


def design_controller(scenario, theta, cfg):
    """Devuelve el controlador nominal de cada escenario.
    scenario = 'stable'   -> theta = a0, diseno del Teorema 1
    scenario = 'unstable' -> theta = w (escalar) O (wp,w0,w1) (filtro), ver
                             abajo -- parametrizacion de Youla (C4)
    """
    info = NS()
    s = scenario.lower()
    if s == "stable":
        p = cfg.stable
        Gn, Gd = plant_poly(p.Ko, p.rho, p.No)
        Tn, Td = To_stable(theta, p.No)
        info.hinf = hinf_To_stable(theta)
        info.alphas = gppi_alphas(p.rho, theta, p.No)
    elif s == "stable2dof":
        # Diseno 2DOF del Corolario 2: To = KT/(z^No (z+a0)) con a0 fijo.
        p = cfg.stable
        Gn, Gd = plant_poly(p.Ko, p.rho, p.No)
        a0 = cfg.a0_nominal
        KT = theta
        Tn = np.array([float(KT)])
        Td = np.convolve([1.0] + [0.0] * p.No, [1.0, a0])
        info.hinf = KT / (1 - abs(a0))
        info.gamma = (1 + a0) / KT  # gamma = 1/To(1)
        info.alphas = np.array([])
    elif s == "unstable":
        # Modo original: W(z) = w constante. ADVERTENCIA (ver DECISION.txt en
        # python_port_OLD y BITACORA.md seccion 7.1): el controlador
        # resultante tiene un polo de magnitud |rho| -inestable, por
        # construccion- para practicamente todo el conjunto admisible. Se
        # conserva sin cambios (design_report, selftest T4/T4b/T5 lo usan
        # para describir el benchmark del manuscrito tal como esta publicado)
        # pero NO es el modo recomendado para disenar un controlador
        # realizable -usar 'unstable_filtered' para eso.
        p = cfg.unstable
        Gn, Gd = plant_poly(p.Ko, p.rho, p.No)
        Tn, Td = To_youla(p.rho, p.No, theta)
        info.hinf = hinf_norm_poly(Tn, Td, cfg.Ngrid)
        info.alphas = np.array([])
    elif s == "unstable_filtered":
        # Modo filtrado (nuevo): theta = (wp, w0, w1),
        # W(z) = (w1*z + w0)/(z - wp). wp debe quedar dentro del circulo
        # unitario para que W sea estable. Ver To_youla_filtered() y
        # youla_w_range_filtered().
        p = cfg.unstable
        Gn, Gd = plant_poly(p.Ko, p.rho, p.No)
        wp, w0, w1 = theta
        Wn, Wd = np.array([w1, w0]), np.array([1.0, -wp])
        Tn, Td = To_youla_filtered(p.rho, p.No, Wn, Wd)
        info.hinf = hinf_norm_poly(Tn, Td, cfg.Ngrid)
        info.alphas = np.array([])
    else:
        raise ValueError("Escenario desconocido")
    Cn, Cd = controller_from_To(Tn, Td, Gn, Gd)
    info.Tn, info.Td, info.Gn, info.Gd = Tn, Td, Gn, Gd
    info.plant = p
    if not hasattr(info, "gamma"):
        info.gamma = 1.0
    return Cn, Cd, info


# ============================================================================
# 4. SIMULACION CON SATURACION Y ANTI-WINDUP (M4)
# ============================================================================
def sim_loop(Cn, Cd, Ko, rho, No, cfg, gamma_pf=1.0, beta_f=None):
    """Simulacion temporal del lazo con el controlador como ecuacion en
    diferencias, saturacion del actuador y anti-windup por realimentacion de
    la senal saturada. El prefiltro (si se usa) actua solo sobre la
    referencia: no altera el lazo ni su robustez (C5).

    Nota de traduccion: se preserva la indexacion 1-basada del original
    MATLAB asignando arrays de tamano L+1 y dejando el indice 0 sin usar,
    para que las formulas con k, k-i+1, etc. sean copia literal del .m.
    """
    Cn = np.atleast_1d(np.asarray(Cn, dtype=float))
    Cd = np.atleast_1d(np.asarray(Cd, dtype=float))
    T = cfg.Tsim
    nb, na = len(Cn), len(Cd)
    cn = Cn / Cd[0]
    cd = Cd / Cd[0]

    idx0 = max(na, nb) + No + 2
    L = T + idx0 + No + 4
    e = np.zeros(L + 1)
    u = np.zeros(L + 1)
    y = np.zeros(L + 1)
    rr = np.zeros(L + 1)
    rf = 0.0

    for k in range(idx0, T + idx0):
        r = cfg.ref
        if beta_f is not None:
            rf = beta_f * rf + (1 - beta_f) * r
            rk = gamma_pf * rf
        else:
            rk = gamma_pf * r
        rr[k] = rk
        e[k] = rk - y[k]
        acc = 0.0
        for i in range(1, nb + 1):
            acc += cn[i - 1] * e[k - i + 1]
        for j in range(2, na + 1):
            acc -= cd[j - 1] * u[k - j + 1]
        u[k] = max(-cfg.umax, min(cfg.umax, acc))
        y[k + 1] = rho * y[k] + Ko * u[k - No]
        if not np.isfinite(y[k + 1]) or abs(y[k + 1]) > 1e12:
            y[k + 1:] = np.sign(y[k + 1]) * 1e12
            break

    sl = slice(idx0, T + idx0)
    out = NS()
    out.y, out.u, out.r = y[sl], u[sl], rr[sl]
    # [2026-12-09 CORRECCION] out.e es el error de SEGUIMIENTO r - y, no el
    # error interno del lazo (gamma*r - y). Con prefiltro (2DOF, gamma != 1)
    # el error interno no converge a 0 aunque y siga a r, y el ISE/recompensa
    # median ~(gamma-1)^2 en vez del seguimiento. Ver BITACORA.md 2026-12-09.
    out.e_int = e[sl]
    out.e = cfg.ref - out.y
    return out


def compute_kpi(out):
    """ISE, IAE y esfuerzo de control (CE). Se reportan siempre junto con la
    marca de estabilidad, nunca promediados entre realizaciones divergentes.

    [2026-10-20, a pedido de Guillermo] ITAE, TV y overshoot se calculaban
    aqui pero no se usaban en ninguna tabla del manuscrito: solo alimentaban
    la matriz de LOF (lof_kpi, ya retirada), y resultaron redundantes con IAE
    (correlacion de rango ~0.99 en una verificacion empirica, ver
    BITACORA.md seccion 9). Se eliminaron para no mantener codigo muerto.

    [2026-10-20, a pedido de Hugo Garces via Guillermo] Se agrega CE
    (esfuerzo de control, $\\sum_k|u(k)|$): verificado empiricamente que NO
    es redundante con ISE/IAE (correlacion de rango ~0.2-0.3, muy por debajo
    del ~0.9 que tenian TV/ITAE) -- mide la ACCION del controlador, no el
    error resultante, asi que es un eje de informacion genuinamente distinto.
    Se descarta la variante cuadratica ($\\sum u(k)^2$) porque esta
    correlacionada ~0.98 con la lineal: alcanza con una."""
    e, u = out.e, out.u
    kpi = NS()
    kpi.ISE = float(np.sum(e ** 2))
    kpi.IAE = float(np.sum(np.abs(e)))
    kpi.CE = float(np.sum(np.abs(u)))
    return kpi


# ============================================================================
# 5. RADIO UUB-E EVALUADO NUMERICAMENTE (M14)
# ============================================================================
def dlyap_solve(A, Q):
    """Resuelve A'PA - P = -Q sin toolbox, via producto de Kronecker."""
    n = A.shape[0]
    M = np.eye(n * n) - np.kron(A.T, A.T)
    P = np.linalg.solve(M, Q.flatten(order="F")).reshape((n, n), order="F")
    return (P + P.T) / 2


def acl_of_delta(scenario, theta, cfg, dK, drho, dN, nmax):
    """A_cl del lazo con controlador nominal y planta perturbada."""
    Cn, Cd, info = design_controller(scenario, theta, cfg)
    p = info.plant
    Np = max(0, p.No + int(round(dN)))
    Gn, Gd = plant_poly(p.Ko + dK, p.rho + drho, Np)
    return Acl_companion(Cn, Cd, Gn, Gd, nmax)


def nmax_needed(scenario, theta, cfg):
    """Grado maximo del polinomio caracteristico sobre todo el rango de dN,
    para fijar de una vez la dimension de A_cl (M3)."""
    Cn, Cd, info = design_controller(scenario, theta, cfg)
    p = info.plant
    nmax = 0
    for dN in range(-cfg.dNmax, cfg.dNmax + 1):
        Gn, Gd = plant_poly(p.Ko, p.rho, max(0, p.No + dN))
        chi = polyadd(np.convolve(Cd, Gd), np.convolve(Cn, Gn))
        nmax = max(nmax, len(trim_poly(chi)) - 1)
    return nmax


def acl_jacobians(scenario, theta, cfg, nmax, seed=20260921):
    """Jacobianos de A_cl respecto de (dK, drho, dN) por diferencias
    centradas sobre la matriz companera de dimension fija. Para dN la
    diferencia es de conmutacion (entero), no una derivada.

    [ENREVISION, 2026-10-15] La estimacion de CR (200 muestras aleatorias)
    no fijaba semilla -- segunda fuente (ademas de fourth_moment()) de la
    no-reproducibilidad de eps2/uub_radius() encontrada al auditar
    Tablas tab:gap/tab:uub_emp. Mismo arreglo: semilla local, sin afectar
    el estado aleatorio de quien llama.
    """
    hK = hR = 1e-4
    A0 = acl_of_delta(scenario, theta, cfg, 0, 0, 0, nmax)
    J = [
        (acl_of_delta(scenario, theta, cfg, hK, 0, 0, nmax)
         - acl_of_delta(scenario, theta, cfg, -hK, 0, 0, nmax)) / (2 * hK),
        (acl_of_delta(scenario, theta, cfg, 0, hR, 0, nmax)
         - acl_of_delta(scenario, theta, cfg, 0, -hR, 0, nmax)) / (2 * hR),
        (acl_of_delta(scenario, theta, cfg, 0, 0, 1, nmax)
         - acl_of_delta(scenario, theta, cfg, 0, 0, -1, nmax)) / 2,
    ]

    # Constante del resto de segundo orden, estimada numericamente.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        CR = 0.0
        ns = 200
        for _ in range(ns):
            d = np.array([cfg.sigma.K, cfg.sigma.rho, cfg.sigma.N]) * np.random.randn(3)
            d[2] = max(-cfg.dNmax, min(cfg.dNmax, round(d[2])))
            Ad = acl_of_delta(scenario, theta, cfg, d[0], d[1], d[2], nmax)
            R = Ad - A0 - (d[0] * J[0] + d[1] * J[1] + d[2] * J[2])
            nd = float(np.dot(d, d))
            if nd > 1e-12:
                CR = max(CR, np.linalg.norm(R, "fro") / nd)
    finally:
        np.random.set_state(state)
    return J, CR


def uub_radius(scenario, theta, cfg, dist):
    """Evaluacion numerica de Gamma y del radio residual eps_inf^2."""
    nmax = nmax_needed(scenario, theta, cfg)
    J, CR = acl_jacobians(scenario, theta, cfg, nmax)
    A = acl_of_delta(scenario, theta, cfg, 0, 0, 0, nmax)
    res = NS()
    res.rho_sp = float(np.max(np.abs(np.linalg.eigvals(A))))
    if res.rho_sp >= 1:
        return fill_invalid(res, "lazo nominal inestable: el analisis no aplica")

    Q = np.eye(nmax)
    P = dlyap_solve(A, Q)
    sig2 = [cfg.sigma.K ** 2, cfg.sigma.rho ** 2, cfg.sigma.N ** 2]
    M = np.zeros((nmax, nmax))
    for i in range(3):
        M += sig2[i] * (J[i].T @ P @ J[i])
    res.lam_min_Q = float(np.min(np.linalg.eigvals(Q)).real)
    res.lam_max_M = float(np.max(np.linalg.eigvals(M).real))
    res.Gamma = res.lam_min_Q - res.lam_max_M
    eigP = np.linalg.eigvals(P).real
    res.kappaP = float(np.max(eigP) / np.min(eigP))
    res.mu4 = 3 * CR ** 2 * fourth_moment(dist, cfg) * float(np.max(eigP))
    res.eps2 = res.kappaP * res.mu4 / res.Gamma if res.Gamma > 0 else np.inf
    res.valid = res.Gamma > 0
    res.note = ""
    return res


def fourth_moment(dist, cfg, seed=20260921):
    """E||delta||^4 estimado por Monte Carlo con la misma calibracion.

    [ENREVISION, 2026-10-15] Antes esta funcion no fijaba semilla: el
    estimador (n=20000 muestras) dependia de en que punto del flujo global
    de numeros aleatorios se llamara, dando resultados distintos cada
    corrida (~5% de variacion observada para eps2 en uub_radius()) sin que
    ningun llamador lo supiera. Se fija una semilla local, guardando y
    restaurando el estado global de numpy, para que fourth_moment() (y por
    lo tanto uub_radius(), Tablas tab:gap/tab:uub_emp) sea reproducible sin
    afectar el flujo aleatorio de quien la llama.
    """
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        n = 20000
        dK = sample_uncertainty(dist, cfg.sigma.K, n)
        dR = sample_uncertainty(dist, cfg.sigma.rho, n)
        dN = sample_uncertainty(dist, cfg.sigma.N, n)
        s = (dK ** 2 + dR ** 2 + dN ** 2) ** 2
        return float(np.mean(s))
    finally:
        np.random.set_state(state)


def fill_invalid(res, note):
    res.lam_min_Q = res.lam_max_M = res.Gamma = np.nan
    res.kappaP = res.mu4 = res.eps2 = np.nan
    res.valid = False
    res.note = note
    return res


# ============================================================================
# 6. MONTE CARLO CON CRITERIO DE ESTABILIDAD CORRECTO (C4)
# ============================================================================
def monte_carlo(scenario, theta, cfg, dist, M):
    """Para cada realizacion se decide la estabilidad por el radio espectral
    del lazo cerrado perturbado, no por el valor final del error en un
    horizonte corto. Se reporta ademas el veredicto del criterio antiguo."""
    Cn, Cd, info = design_controller(scenario, theta, cfg)
    p = info.plant
    K = np.zeros((M, 3))
    stab = np.zeros(M, dtype=bool)
    stab_old = np.zeros(M, dtype=bool)
    msq = np.zeros(M)
    for m in range(M):
        d = delta_struct(dist, cfg, cfg.dNmax)
        Np = max(0, p.No + d.dN)
        Gn, Gd = plant_poly(p.Ko + d.dK, p.rho + d.drho, Np)
        rep = internal_stability(Cn, Cd, Gn, Gd)
        stab[m] = rep.internally_stable

        o = sim_loop(Cn, Cd, p.Ko + d.dK, p.rho + d.drho, Np, cfg, info.gamma)
        kp = compute_kpi(o)
        K[m, :] = [kp.ISE, kp.IAE, kp.CE]
        msq[m] = float(np.mean(o.y[: min(len(o.y), cfg.Tsim)] ** 2))
        eshort = o.e[min(cfg.Tshort, len(o.e)) - 1]
        stab_old[m] = bool(np.isfinite(eshort) and abs(eshort) < 1e3)

    out = NS()
    out.KPI, out.stable, out.stable_old = K, stab, stab_old
    out.rate, out.rate_old = float(np.mean(stab)), float(np.mean(stab_old))
    out.msq_stable = msq[stab]
    if np.any(stab):
        out.kpi_median = np.median(K[stab, :], axis=0)
    else:
        out.kpi_median = np.full(3, np.nan)
    out.kpi_iqr = iqr_rows(K[stab, :])
    return out


def quantile_simple(X, p):
    """Cuantil por interpolacion lineal, sin toolbox (X: M x d, p escalar)."""
    X = np.sort(X, axis=0)
    n = X.shape[0]
    if n == 0:
        return np.full(X.shape[1] if X.ndim == 2 else 1, np.nan)
    if n == 1:
        return X[0]
    pos = 1 + p * (n - 1)  # posicion 1-basada, como en MATLAB
    lo, hi = int(np.floor(pos)), int(np.ceil(pos))
    f = pos - lo
    return (1 - f) * X[lo - 1] + f * X[hi - 1]


def iqr_rows(X):
    if X.shape[0] == 0:
        return np.full(X.shape[1] if X.ndim == 2 else 1, np.nan)
    return quantile_simple(X, 0.75) - quantile_simple(X, 0.25)


# ============================================================================
# 8. AGENTE RL: GRADIENTE ESTOCASTICO PROYECTADO (M5)
# ============================================================================
def rl_train(scenario, cfg, mode_proj, dist, seed):
    """Gradiente de politica escalar (o vectorial, ver abajo) con paso
    Robbins-Monro y proyeccion. Es exactamente la actualizacion que analiza
    la teoria del manuscrito.
    mode_proj = 'constrained' -> proyeccion sobre el conjunto admisible
    mode_proj = 'box'         -> caja historica, sin garantia (ablacion, M7)

    Funciona igual para theta escalar (a0, KT, w -- escenarios 'stable',
    'stable2dof', 'unstable') y para theta vectorial (wp,w0,w1 -- escenario
    'unstable_filtered'): project_theta() recorta a [lo,hi] en los casos
    donde eso es una proyeccion valida (nada cambia para los escenarios ya
    verificados), y hace "snap" al vecino mas cercano verificado cuando el
    conjunto admisible no es una caja (ver project_theta()).
    """
    set_seed(seed)
    lo, hi = action_bounds(scenario, cfg, mode_proj)
    theta = project_theta(scenario, mode_proj, cfg, lo, hi, 0.5 * (lo + hi))
    dim = np.shape(theta)
    J = np.zeros(cfg.n_ep)
    TH = np.zeros((cfg.n_ep,) + dim)
    base = np.nan
    for k in range(1, cfg.n_ep + 1):
        alpha = cfg.alpha0 / (1 + k ** cfg.beta)
        th_try = theta + cfg.expl * np.random.randn(*dim)
        th_try = project_theta(scenario, mode_proj, cfg, lo, hi, th_try)
        r1 = episode_return(scenario, th_try, cfg, dist)
        if np.isnan(base):
            base = r1
        grad = (r1 - base) * (th_try - theta) / max(cfg.expl ** 2, EPS)
        base = 0.9 * base + 0.1 * r1
        theta = theta + alpha * grad
        theta = project_theta(scenario, mode_proj, cfg, lo, hi, theta)  # Pi_Theta
        J[k - 1] = r1
        TH[k - 1] = theta
    res = NS()
    res.theta, res.J, res.TH = theta, J, TH
    res.bounds, res.mode, res.seed = (lo, hi), mode_proj, seed
    return res


def action_bounds(scenario, cfg, mode_proj):
    """Conjunto de acciones. En modo restringido se deriva de la condicion
    de pequena ganancia (C3/C4); en modo caja se reproduce el espacio
    historico, que no restringe nada."""
    s = scenario.lower()
    mp = mode_proj.lower()
    if s == "stable":
        if mp == "constrained":
            # [2026-12-09, informe final] E2 como GPPI: si cfg trae un
            # a0 maximo precalculado con la cota DEPENDIENTE DE LA FRECUENCIA
            # (base_informe.a0max_freq), se usa en vez de la cota fija.
            a0_over = getattr(cfg, "a0_hi_override", None)
            if a0_over is not None:
                lo, hi = -0.9, float(a0_over)
            else:
                dG = dG_budget(cfg, "stable", cfg.dNmax > 0)
                if dG >= 1:
                    raise ValueError(
                        f"action_bounds: con ||dG||inf={dG:.3f} >= 1 el conjunto "
                        "admisible del diseno 1DOF es vacio (To(1)=1 impone "
                        "||To||inf>=1). Use la cota dependiente de la frecuencia."
                    )
                lo, hi = -0.9, min(0.9, admissible_a0(dG))
        else:
            lo, hi = -cfg.a0_box, cfg.a0_box
    elif s == "stable2dof":
        dG = dG_budget(cfg, "stable", cfg.dNmax > 0)
        if mp == "constrained":
            lo, hi = 1e-3, (1 - abs(cfg.a0_nominal)) / dG
        else:
            lo, hi = 1e-3, 3.0
    elif s == "unstable":
        if mp == "constrained":
            lo, hi = youla_w_range(cfg)
        else:
            lo, hi = -2.0, 2.0
    elif s == "unstable_filtered":
        if mp == "constrained" and getattr(cfg, "feasible_override", None) is not None:
            # [2026-12-08, informe final] conjunto verificado precalculado
            # por una busqueda densa (base_informe.pressure_feasible_set):
            # tras corregir To_youla_filtered, la region factible es una
            # franja delgada que la rejilla por defecto casi no detecta.
            arr = np.asarray(cfg.feasible_override, dtype=float)[:, :3]
            cfg._filtered_feasible = arr.copy()
            lo, hi = arr.min(axis=0), arr.max(axis=0)
        elif mp == "constrained":
            lo, hi, kept = youla_w_range_filtered(cfg)
            # El conjunto real no es una caja (ver Remark sobre no-convexidad
            # en MANUSCRITOACTUAL.tex): se guarda la lista de puntos
            # verificados en cfg para que project_theta() pueda hacer "snap"
            # al mas cercano, en vez de recortar a los bordes de esta caja
            # (que puede caer en territorio invalido -confirmado
            # empiricamente, ~87% de la caja no sirve).
            cfg._filtered_feasible = np.array([[k[0], k[1], k[2]] for k in kept])
        else:
            # wp debe quedar dentro del circulo unitario para que W sea
            # estable -eso es un requisito de validez, no un grado de
            # libertad de robustez, asi que se respeta incluso en modo caja.
            lo = np.array([-0.98, -3.0, -3.0])
            hi = np.array([0.98, 3.0, 3.0])
            cfg._filtered_feasible = None
    else:
        raise ValueError("Escenario desconocido")
    return lo, hi


def project_theta(scenario, mode_proj, cfg, lo, hi, theta):
    """Proyecta theta al conjunto admisible, Pi_Theta.

    Para la mayoria de los escenarios (intervalo o caja real: 'stable',
    'stable2dof', 'unstable', y 'unstable_filtered' en modo 'box') es un
    simple recorte a [lo,hi] -eso SI es una proyeccion valida ahi, porque el
    conjunto es realmente un intervalo/caja.

    Para 'unstable_filtered' en modo 'constrained' el conjunto admisible NO
    es una caja (ver youla_w_range_filtered() y el Remark sobre
    no-convexidad en MANUSCRITOACTUAL.tex): recortar a los bordes puede
    aterrizar en un punto invalido. En su lugar se proyecta por VECINO MAS
    CERCANO sobre la lista de puntos individualmente verificados (shielding/
    scenario approach), guardada en cfg._filtered_feasible por
    action_bounds(). Esto garantiza que el punto usado siempre fue
    verificado -controlador realizable y norma dentro del presupuesto real
    de incertidumbre-, al costo de quedar limitado a la resolucion de la
    rejilla con la que se construyo ese conjunto.
    """
    if scenario.lower() == "unstable_filtered" and mode_proj.lower() == "constrained":
        feas = getattr(cfg, "_filtered_feasible", None)
        if feas is not None and feas.size:
            theta = np.atleast_1d(np.asarray(theta, dtype=float))
            d2 = np.sum((feas - theta) ** 2, axis=1)
            return feas[np.argmin(d2)].copy()
    return np.minimum(hi, np.maximum(lo, theta))


def youla_w_range(cfg):
    """Mayor intervalo de w tal que ||To||inf no exceda el minimo alcanzable
    mas un margen relativo. Se calcula por barrido, no se postula."""
    p = cfg.unstable
    wg = np.linspace(-2, 2, 401)
    nr = np.array([hinf_norm_poly(*To_youla(p.rho, p.No, w), 4001) for w in wg])
    lim = 1.10 * np.min(nr)
    ok = wg[nr <= lim]
    return float(np.min(ok)), float(np.max(ok))


def youla_w_range_filtered(cfg, p_range=(-0.98, 0.98), w0_range=(-2.0, 2.0),
                            w1_range=(-2.0, 2.0), n_grid=15, include_delay=False):
    """Conjunto admisible real para el modo filtrado: W(z) = (w1*z+w0)/(z-wp).

    Dos condiciones, ambas necesarias:
      (a) el CONTROLADOR resultante es realizable (polos propios dentro del
          circulo unitario) -el problema que motiva el modo filtrado, ver
          Theorem thm:youla-filtered en MANUSCRITOACTUAL.tex-;
      (b) ||To||inf <= 1/||dG||inf, la condicion de pequena ganancia REAL
          para el presupuesto de incertidumbre de esta configuracion (igual
          en espiritu a admissible_a0/admissible_KT del caso estable -antes
          esta funcion filtraba por un margen autoreferente sin atar al
          presupuesto real, lo cual dejaba pasar puntos sin margen de
          robustez genuino; corregido).

    include_delay: si True, dG_budget() incluye la incertidumbre de retardo
    en el presupuesto. Para una planta inestable esto suele dar un conjunto
    VACIO (Theorem thm:impossible: con retardo, ||dG||inf>=2 siempre, y para
    |rho|>1 el bound 1/|rho|^No es siempre menor a eso) -ver el hallazgo del
    lazo de presion en BITACORA.md seccion 7.1. Por defecto False: se excluye
    el retardo del PRESUPUESTO DE DISENO (igual que ya hace el experimento E1
    para el caso estable), sin alterar cfg.dNmax -el Monte Carlo sigue
    sorteando retardo como prueba de esfuerzo honesta mas alla de lo
    certificado, ver Remark en Section~\\ref{sec:applied} de
    MANUSCRITOACTUAL.tex.

    Metodo: barrido en rejilla sobre (wp, w0, w1); con la rejilla por defecto
    (n_grid=15) tarda unos segundos. Se recomienda llamarla una vez por
    configuracion y reutilizar el resultado, no dentro de un bucle de
    entrenamiento. Devuelve (lo, hi, kept): lo/hi son la caja envolvente
    -SOLO para inicializar/escalar la busqueda, NO es una proyeccion valida
    por si sola (ver project_theta(), la region real no es convexa)-, y
    kept es la lista completa de puntos individualmente verificados, que es
    lo que project_theta() necesita de verdad.
    """
    p = cfg.unstable
    dG = dG_budget(cfg, "unstable", include_delay)
    req = 1.0 / dG
    Gn, Gd = plant_poly(p.Ko, p.rho, p.No)
    kept = []
    for wp in np.linspace(*p_range, n_grid):
        for w0 in np.linspace(*w0_range, n_grid):
            for w1 in np.linspace(*w1_range, n_grid):
                Wn, Wd = np.array([w1, w0]), np.array([1.0, -wp])
                Tn, Td = To_youla_filtered(p.rho, p.No, Wn, Wd)
                Cn, Cd = controller_from_To(Tn, Td, Gn, Gd)
                r = roots_safe(Cd)
                maxpole = np.max(np.abs(r)) if r.size else 0.0
                if maxpole < 1.0 - 1e-6:
                    nrm = hinf_norm_poly(Tn, Td, 2001)
                    if nrm <= req:
                        kept.append((wp, w0, w1, nrm))
    if not kept:
        raise ValueError(
            f"youla_w_range_filtered: con ||dG||inf={dG:.4f} (include_delay="
            f"{include_delay}) el conjunto admisible filtrado es VACIO en la "
            "rejilla probada -ningun (wp,w0,w1) da a la vez controlador "
            "realizable y ||To||inf<=1/||dG||inf. Si include_delay=True, "
            "pruebe include_delay=False (ver Theorem thm:impossible: con "
            "retardo, puede ser imposible de antemano para planta inestable)."
        )
    arr = np.array([[k[0], k[1], k[2]] for k in kept])
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    return lo, hi, kept


def episode_return(scenario, theta, cfg, dist):
    """Retorno de un episodio: -ISE bajo una realizacion de la incertidumbre.
    Deliberadamente simple: la estabilidad no se compra con la recompensa
    sino con el espacio de acciones (M18)."""
    Cn, Cd, info = design_controller(scenario, theta, cfg)
    p = info.plant
    d = delta_struct(dist, cfg, cfg.dNmax)
    Np = max(0, p.No + d.dN)
    o = sim_loop(Cn, Cd, p.Ko + d.dK, p.rho + d.drho, Np, cfg, info.gamma)
    kp = compute_kpi(o)
    return -np.log10(1 + kp.ISE)


# ============================================================================
# 9. INFORMES
# ============================================================================
def design_report(cfg):
    banner("DISENO ROBUSTO CORREGIDO")
    p = cfg.stable
    print(f"Planta estable   Go = {p.Ko:g}/(z-{p.rho:g}) z^-{p.No}")
    for a0 in [-0.9, -0.5, 0, 0.5, 0.788, 0.899]:
        Tn, Td = To_stable(a0, p.No)
        print(f"  a0={a0:6.3f}  ||To||inf cerrada={hinf_To_stable(a0):8.4f}  "
              f"malla={hinf_norm_poly(Tn, Td, cfg.Ngrid):8.4f}")
    dK = 0.5
    dG = abs(dK) / p.Ko
    print(f"  Para |dK|={dK:.2f} -> ||dG||inf={dG:.4f}  =>  a0 admisible <= {admissible_a0(dG):.4f}")
    print(f"  Cota corregida de KT (2DOF, a0={cfg.a0_nominal:.2f}): "
          f"{admissible_KT(cfg.a0_nominal, p.Ko, dK):.4f}")

    print("\nPlantas inestables: norma del Teorema 2 vs cota fundamental")
    print(f"  {'rho':<8} {'publicada':<12} {'corregida':<12} {'malla':<12} {'NP |rho|^No':<10}")
    for rho in [2, -1.05, -1.2]:
        nr, nw, _ = hinf_To_unstable(rho, 5)
        Tn, Td = To_unstable_theorem2(rho, 5)
        print(f"  {rho:<8.3g} {nw:<12.4f} {nr:<12.4f} "
              f"{hinf_norm_poly(Tn, Td, cfg.Ngrid):<12.4f} {np_lower_bound(rho, 5):<10.4f}")

    q = cfg.unstable
    wlo, whi = youla_w_range(cfg)
    print(f"\n  Youla: rango de w con norma dentro del 10% del optimo = [{wlo:.3f}, {whi:.3f}]")
    Tn, Td = To_youla(q.rho, q.No, 0)
    print(f"  w=0 -> ||To||inf={hinf_norm_poly(Tn, Td, cfg.Ngrid):.4f}  "
          f"(optimo NP={np_lower_bound(q.rho, q.No):.4f})")
    print(f"\n  Imposibilidad para incertidumbre de retardo (planta inestable):\n"
          f"  ||dG||inf = 2 exige ||To||inf <= 0.5, pero ||To||inf >= |rho|^No = "
          f"{np_lower_bound(q.rho, q.No):.4f} > 1.\n"
          f"  Ningun controlador lineal puede satisfacerlo.")


def uub_report(cfg):
    banner("RADIO UUB-E EVALUADO NUMERICAMENTE (M14)")
    dists = ["uniform", "gaussian", "chi2"]
    rows = []
    sc, theta = "stable", cfg.a0_nominal

    print("  Barrido de la incertidumbre de retardo: sigma_N frente a Gamma")
    for sN in [0, 0.1, 0.25, 0.5, 1]:
        c2 = copy_cfg(cfg)
        c2.sigma.N = sN
        r = uub_radius(sc, theta, c2, "gaussian")
        estado = "condicion satisfecha" if r.Gamma > 0 else "condicion violada"
        print(f"    sigma_N={sN:.2f}  lambda_max(M_Sigma)={r.lam_max_M:8.4f}  "
              f"Gamma={r.Gamma:8.4f}  {estado}")
        rows.append([sc, "gaussian", sN, r.lam_max_M, r.Gamma, r.eps2, np.nan])

    print("\n  Radio teorico frente a dispersion empirica (sigma_N=0.25)")
    c3 = copy_cfg(cfg)
    c3.sigma.N = 0.25
    for dist in dists:
        r = uub_radius(sc, theta, c3, dist)
        set_seed(1)
        mc = monte_carlo(sc, theta, c3, dist, 60)
        emp = float(np.mean(mc.msq_stable)) if mc.msq_stable.size else np.nan
        cociente = r.eps2 / max(emp, EPS) if np.isfinite(emp) else np.nan
        print(f"    {dist:<9} Gamma={r.Gamma:8.4f}  eps2={r.eps2:10.4g}  "
              f"empirico={emp:10.4g}  cociente={cociente:8.2f}")
        rows.append([sc, dist, 0.25, r.lam_max_M, r.Gamma, r.eps2, emp])

    write_csv(cfg, "uub_vs_montecarlo.csv",
              ["escenario", "distribucion", "sigma_N", "lambda_max_MSigma",
               "Gamma", "eps2_teorico", "msq_empirico"], rows)


def mc_report(cfg):
    banner("MONTE CARLO: CRITERIO CORRECTO VS CRITERIO ANTIGUO (C4)")
    rows = []
    for sc in ["stable", "unstable"]:
        th = cfg.a0_nominal if sc == "stable" else 0.0
        for dist in ["uniform", "gaussian", "chi2"]:
            set_seed(7)
            mc = monte_carlo(sc, th, cfg, dist, cfg.M)
            print(f"  {sc:<9} {dist:<9}  estab(radio espectral)={100*mc.rate:5.1f}%  "
                  f"estab(criterio antiguo)={100*mc.rate_old:5.1f}%")
            rows.append([sc, dist, mc.rate, mc.rate_old,
                         med_or_nan(mc.kpi_median, 1), med_or_nan(mc.kpi_iqr, 1)])
    write_csv(cfg, "montecarlo.csv",
              ["escenario", "distribucion", "tasa_correcta", "tasa_criterio_antiguo",
               "ISE_mediana", "ISE_IQR"], rows)

    print("\n  Artefacto del horizonte: |rho|^T para rho=-1.05")
    for T in [80, 120, 140, 160, 200]:
        etiqueta = '"estable"' if 1.05 ** T < 1e3 else "inestable"
        print(f"    T={T:3d} -> {1.05 ** T:8.1f}  {etiqueta}")


def rl_study(cfg):
    banner("RL RESTRINGIDO VS NO RESTRINGIDO + LINEAS BASE (M7, M8)")
    rows = []

    # --- Experimento 1: 1DOF, incertidumbre de ganancia y polo -------------
    c1 = copy_cfg(cfg)
    c1.dNmax, c1.sigma.N, c1.sigma.K = 0, 0.0, 1 / 6  # 3 sigma = 0.5
    dG1 = dG_budget(c1, "stable", False)
    print(f"\nE1  1DOF, ||dG||inf={dG1:.4f}  =>  a0 admisible <= {admissible_a0(dG1):.4f}")
    rows = ablation_block("stable", c1, "gaussian", rows, "E1")

    # --- Experimento 2: 2DOF, se anade incertidumbre de retardo ------------
    c2 = copy_cfg(cfg)
    c2.dNmax, c2.sigma.N, c2.sigma.K = 2, 1.0, 1 / 6
    dG2 = dG_budget(c2, "stable", True)
    print(f"\nE2  Con retardo incierto ||dG||inf={dG2:.4f} > 1: el conjunto admisible "
          f"del\n    diseno 1DOF es VACIO (To(1)=1 obliga a ||To||inf>=1). Se pasa "
          f"a 2DOF,\n    con KT admisible <= {(1 - abs(cfg.a0_nominal)) / dG2:.4f}.")
    rows = ablation_block("stable2dof", c2, "gaussian", rows, "E2")

    write_csv(cfg, "rl_ablacion.csv",
              ["experimento", "metodo", "theta_mediana", "theta_min", "theta_max",
               "tasa_estabilidad", "ISE_mediana", "IAE_mediana", "CE_mediana"], rows)
    print("\n  Nota: Ziegler-Nichols exige ganancia y periodo ultimos; no es aplicable\n"
          "  a la planta inestable con retardo largo. Esa celda de la tabla comparativa\n"
          "  debe quedar vacia, no rellenarse (C8).")


def ablation_block(scen, cfg, dist, rows, tag):
    """RL restringido vs caja, mas lineas base, con varias semillas."""
    for mp in ["constrained", "box"]:
        th = np.zeros(len(cfg.seeds))
        rate = np.zeros(len(cfg.seeds))
        ise = np.zeros(len(cfg.seeds))
        iae = np.zeros(len(cfg.seeds))
        ce = np.zeros(len(cfg.seeds))
        for si, seed in enumerate(cfg.seeds):
            r = rl_train(scen, cfg, mp, dist, seed)
            th[si] = r.theta
            set_seed(1000 + seed)
            mc = monte_carlo(scen, r.theta, cfg, dist, 60)
            rate[si] = mc.rate
            ise[si] = med_or_nan(mc.kpi_median, 1)
            iae[si] = med_or_nan(mc.kpi_median, 2)
            ce[si] = med_or_nan(mc.kpi_median, 3)
        print(f"  {tag:<4} {mp:<12} theta med={np.median(th):8.4f} "
              f"[{np.min(th):7.4f},{np.max(th):7.4f}]  estab med={100*np.median(rate):5.1f}% "
              f"[{100*np.min(rate):5.1f},{100*np.max(rate):5.1f}]  ISE med={np.median(ise):.4g} "
              f"IAE med={np.median(iae):.4g}  CE med={np.median(ce):.4g}")
        rows.append([tag, f"RL_{mp}", np.median(th), np.min(th), np.max(th),
                     np.median(rate), np.median(ise), np.median(iae), np.median(ce)])

    # Linea base nominal
    thn = cfg.a0_nominal if scen.lower() == "stable" else 0.5 * (1 - abs(cfg.a0_nominal))
    set_seed(11)
    mc = monte_carlo(scen, thn, cfg, dist, 60)
    print(f"  {tag:<4} {'nominal':<12} theta   ={thn:8.4f}                       "
          f"estab    ={100*mc.rate:5.1f}%               ISE med={med_or_nan(mc.kpi_median,1):.4g} "
          f"IAE med={med_or_nan(mc.kpi_median,2):.4g}  CE med={med_or_nan(mc.kpi_median,3):.4g}")
    rows.append([tag, "nominal_fijo", thn, thn, thn, mc.rate,
                 med_or_nan(mc.kpi_median, 1), med_or_nan(mc.kpi_median, 2),
                 med_or_nan(mc.kpi_median, 3)])

    # Busqueda exhaustiva sobre el conjunto admisible (techo alcanzable)
    lo, hi = action_bounds(scen, cfg, "constrained")
    g = np.linspace(lo, hi, 13)
    best, thb = np.inf, lo
    for gi in g:
        set_seed(12)
        m = monte_carlo(scen, gi, cfg, dist, 25)
        v = med_or_nan(m.kpi_median, 1)
        if np.isfinite(v) and v < best and m.rate > 0.9:
            best, thb = v, gi
    set_seed(13)
    mc = monte_carlo(scen, thb, cfg, dist, 60)
    print(f"  {tag:<4} {'busqueda':<12} theta   ={thb:8.4f}                       "
          f"estab    ={100*mc.rate:5.1f}%               ISE med={med_or_nan(mc.kpi_median,1):.4g} "
          f"IAE med={med_or_nan(mc.kpi_median,2):.4g}  CE med={med_or_nan(mc.kpi_median,3):.4g}")
    rows.append([tag, "busqueda_admisible", thb, lo, hi, mc.rate,
                 med_or_nan(mc.kpi_median, 1), med_or_nan(mc.kpi_median, 2),
                 med_or_nan(mc.kpi_median, 3)])
    return rows


# ============================================================================
# 10. AUTOVERIFICACION
# ============================================================================
def selftest(cfg):
    banner("AUTOVERIFICACION (T1..T18)")
    npass = nfail = 0

    # T1 ----------------------------------------------------------------
    ok = True
    for a0 in [-0.9, -0.5, 0, 0.25, 0.5, 0.788, 0.899]:
        Tn, Td = To_stable(a0, 5)
        ok = ok and abs(hinf_To_stable(a0) - hinf_norm_poly(Tn, Td, cfg.Ngrid)) < 1e-3
    npass, nfail = check("T1  ||To||inf = (1+a0)/(1-|a0|) coincide con la malla", ok, npass, nfail)

    # T2 ----------------------------------------------------------------
    ok, wrong_fails = True, False
    for rho in [2, -1.05, -1.2, 1.5]:
        nr, nw, _ = hinf_To_unstable(rho, 5)
        Tn, Td = To_unstable_theorem2(rho, 5)
        g = hinf_norm_poly(Tn, Td, cfg.Ngrid)
        ok = ok and abs(nr - g) / g < 1e-3
        if rho < -1:
            wrong_fails = wrong_fails or abs(nw - g) / g > 0.5
    npass, nfail = check("T2  norma corregida coincide con la malla para todo rho", ok, npass, nfail)
    npass, nfail = check("T2b la formula publicada falla para rho<-1 (C1)", wrong_fails, npass, nfail)

    # T3 ----------------------------------------------------------------
    ok = True
    for rho in [2, -1.05, 3]:
        nr, _, _ = hinf_To_unstable(rho, 5)
        lb = np_lower_bound(rho, 5)
        gap = abs(1 - rho ** 2) / (abs(rho) - 1)
        ok = ok and (nr >= lb - 1e-9) and abs(nr / lb - gap) < 1e-6
    npass, nfail = check("T3  cota NP |rho|^No y brecha exacta |1-rho^2|/(|rho|-1) (C6)", ok, npass, nfail)

    # T4 ----------------------------------------------------------------
    # [ENREVISION 2026-10-15] Reescrito: la version anterior afirmaba
    # "estabilidad interna para todo w", lo cual la propia sesion demostro
    # falso (ver internal_stability() y BITACORA.md) -- para W constante el
    # controlador mismo tiene un polo de magnitud |rho_o|, no cancelable
    # porque Gn no tiene ceros. La interpolacion de Youla (To(rho)=1) SI se
    # cumple siempre; la estabilidad interna del controlador, ahora que se
    # revisa correctamente, NO se cumple para ninguno de estos w -- el test
    # verifica que el chequeo corregido detecta esto, en vez de asumirlo.
    p = cfg.unstable
    ok = True
    for w in [-1, -0.3, 0, 0.3, 1]:
        Tn, Td = To_youla(p.rho, p.No, w)
        ok = ok and abs(np.polyval(Tn, p.rho) / np.polyval(Td, p.rho) - 1) < 1e-8
        Gn, Gd = plant_poly(p.Ko, p.rho, p.No)
        Cn, Cd = controller_from_To(Tn, Td, Gn, Gd)
        rep = internal_stability(Cn, Cd, Gn, Gd)
        ok = ok and (not rep.controller_stable) and (not rep.internally_stable)
    msg = ("T4  Youla: To(rho)=1 se cumple para todo w probado, pero el controlador "
           "mismo es inestable para todos ellos (polo propio no cancelable, Gn sin "
           "ceros) -- confirma que W constante no es realizable, usar "
           "'unstable_filtered' (C4)")
    npass, nfail = check(msg, ok, npass, nfail)

    # T4b -----------------------------------------------------------------
    Ta, Tb = To_youla(p.rho, p.No, p.rho ** (p.No + 1))
    Tc, Tdd = To_unstable_theorem2(p.rho, p.No)
    na_, nb_ = hinf_norm_poly(Ta, Tb, 4001), hinf_norm_poly(Tc, Tdd, 4001)
    T0n, T0d = To_youla(p.rho, p.No, 0)
    n0_ = hinf_norm_poly(T0n, T0d, 4001)
    msg = (f"T4b el Teorema 2 es w=rho^(No+1) (norma {nb_:.3f}) y w=0 alcanza "
           f"el optimo NP ({n0_:.3f} vs {np_lower_bound(p.rho, p.No):.3f})")
    npass, nfail = check(msg, abs(na_ - nb_) / nb_ < 1e-6 and
                          abs(n0_ - np_lower_bound(p.rho, p.No)) < 1e-6, npass, nfail)

    # T5 ------------------------------------------------------------------
    Tn, Td = To_youla(p.rho, p.No, 0)
    KT = 0.5
    TnS = KT * Tn
    viol = abs(np.polyval(TnS, p.rho) / np.polyval(Td, p.rho) - 1)
    npass, nfail = check("T5  escalar To por KT!=1 rompe la interpolacion (C4)", viol > 0.1, npass, nfail)

    # T6 ------------------------------------------------------------------
    rho_bad, Ko_bad, No_bad, a0 = 1.5, 3, 8, -0.5
    Gn, Gd = plant_poly(Ko_bad, rho_bad, No_bad)
    Tn, Td = To_stable(a0, No_bad)
    Cn, Cd = controller_from_To(Tn, Td, Gn, Gd)
    rep = internal_stability(Cn, Cd, Gn, Gd)
    detected = (not rep.internally_stable) and rep.cancellations.size > 0
    To_at_rho = np.polyval(Tn, rho_bad) / np.polyval(Td, rho_bad)
    msg = (f"T6  example_stable.m con rho=1.5: cancelacion inestable detectada; "
           f"To(rho)={To_at_rho:.4f} en lugar de 1, S(rho)={1 - To_at_rho:.4f} en lugar de 0 (C11)")
    npass, nfail = check(msg, detected and abs(To_at_rho - 1) > 0.5, npass, nfail)

    # T7 ------------------------------------------------------------------
    dG = 0.25
    a0m = admissible_a0(dG)
    ok = abs(hinf_To_stable(a0m) * dG - 1) < 1e-9 and abs(a0m - 0.6) < 1e-9
    npass, nfail = check("T7  a0max=(1-dG)/(1+dG) satura la condicion de small-gain (C3)", ok, npass, nfail)

    # T8 ------------------------------------------------------------------
    set_seed(3)
    n = 200000
    ok = True
    for dist in ["gaussian", "uniform", "chi2"]:
        v = float(np.var(sample_uncertainty(dist, 0.03, n)))
        m = float(np.mean(sample_uncertainty(dist, 0.03, n)))
        ok = ok and abs(v - 0.03 ** 2) / 0.03 ** 2 < 0.05 and abs(m) < 5e-4
    npass, nfail = check("T8  las tres distribuciones tienen media 0 y varianza sigma^2 (C7)", ok, npass, nfail)

    # T9 ------------------------------------------------------------------
    ok = (1.05 ** 140 < 1e3) and (1.05 ** 160 > 1e3)
    npass, nfail = check("T9  el criterio |e(T)|<1e3 con T=140 clasifica como estable una divergencia", ok, npass, nfail)

    # T11 -----------------------------------------------------------------
    Cn, Cd, info = design_controller("stable", cfg.a0_nominal, cfg)
    r1 = internal_stability(Cn, Cd, info.Gn, info.Gd)
    o1 = sim_loop(Cn, Cd, cfg.stable.Ko, cfg.stable.rho, cfg.stable.No, cfg, 1, None)
    o2 = sim_loop(Cn, Cd, cfg.stable.Ko, cfg.stable.rho, cfg.stable.No, cfg, 1, 0.7)
    traj_difiere = np.sum(np.abs(o1.y - o2.y)) > 1e-6
    ok = r1.internally_stable and traj_difiere
    npass, nfail = check("T11 el prefiltro cambia el transitorio pero no el lazo (C5)", ok, npass, nfail)

    # T12 -----------------------------------------------------------------
    cfg2 = copy_cfg(cfg)
    cfg2.sigma.N = 0.25
    r2 = uub_radius("stable", cfg.a0_nominal, cfg2, "gaussian")
    msg = f"T12 radio UUB-E calculable con sigma_N=0.25: Gamma={r2.Gamma:.4f}, eps2={r2.eps2:.4g} (M14)"
    npass, nfail = check(msg, r2.valid and np.isfinite(r2.eps2), npass, nfail)

    # T12b ----------------------------------------------------------------
    r1u = uub_radius("stable", cfg.a0_nominal, cfg, "gaussian")
    msg = (f"T12b con sigma_N=1 la condicion suficiente falla (Gamma={r1u.Gamma:.3f}<0): "
           f"la incertidumbre de retardo de una muestra domina M_Sigma")
    npass, nfail = check(msg, not r1u.valid, npass, nfail)

    # ------------------------------------------------------------------
    # T13-T17: extension del Youla filtrado (agregadas en TRABAJO_ACTUAL,
    # ver Theorem thm:youla-filtered y Remark rem:nonconvex-filtered en
    # MANUSCRITOACTUAL.tex). No tocan T1-T12b ni los escenarios ya
    # verificados; prueban solo la maquinaria nueva.
    # ------------------------------------------------------------------

    # T13 ---------------------------------------------------------------
    ok = True
    for rho_t, No_t, w_t in [(1.05, 4, 0.0), (2.0, 5, 0.5), (1.05, 4, -0.3)]:
        Tn_a, Td_a = To_youla(rho_t, No_t, w_t)
        Tn_b, Td_b = To_youla_filtered(rho_t, No_t, np.array([w_t]), np.array([1.0]))
        na = hinf_norm_poly(Tn_a, Td_a, 2001)
        nb = hinf_norm_poly(Tn_b, Td_b, 2001)
        ok = ok and abs(na - nb) < 1e-8
    npass, nfail = check(
        "T13 To_youla_filtered coincide con To_youla para un filtro constante "
        "(Wn=[w], Wd=[1])", ok, npass, nfail)

    # T14 -----------------------------------------------------------------
    cfg_p = default_cfg()
    cfg_p.unstable.rho, cfg_p.unstable.No, cfg_p.unstable.Ko = 1.05, 4, 1.0
    Cn_f, Cd_f, info_f = design_controller("unstable_filtered", (0.0, 0.0, 1.2), cfg_p)
    polos_C = roots_safe(Cd_f)
    rep_f = internal_stability(Cn_f, Cd_f, info_f.Gn, info_f.Gd)
    To_at_rho = np.polyval(info_f.Tn, 1.05) / np.polyval(info_f.Td, 1.05)
    ok = (np.max(np.abs(polos_C)) < 1.0 - 1e-6) and rep_f.internally_stable \
        and abs(To_at_rho - 1.0) < 1e-6
    npass, nfail = check(
        f"T14 con W(z) filtrado el controlador es realizable (max|polo "
        f"controlador|={np.max(np.abs(polos_C)):.3f}<1) y el lazo sigue "
        f"internamente estable con To(rho)=1 (C4)", ok, npass, nfail)

    # T15 -----------------------------------------------------------------
    lo_f, hi_f, kept_f = youla_w_range_filtered(cfg_p, include_delay=False)
    ok = len(kept_f) > 0
    npass, nfail = check(
        f"T15 conjunto admisible filtrado no vacio sin retardo en el "
        f"presupuesto ({len(kept_f)} puntos verificados)", ok, npass, nfail)

    raised = False
    try:
        youla_w_range_filtered(cfg_p, include_delay=True)
    except ValueError:
        raised = True
    npass, nfail = check(
        "T15b con retardo incluido en el presupuesto, el conjunto queda "
        "VACIO y la funcion lo detecta (Theorem thm:impossible, C4)",
        raised, npass, nfail)

    # T16 -----------------------------------------------------------------
    lo_f, hi_f = action_bounds("unstable_filtered", cfg_p, "constrained")  # llena cfg_p._filtered_feasible
    bad_theta = np.array([-0.815, 0.197, 1.579])  # punto ya confirmado invalido
    projected = project_theta("unstable_filtered", "constrained", cfg_p, lo_f, hi_f, bad_theta)
    d2 = np.sum((cfg_p._filtered_feasible - projected) ** 2, axis=1)
    ok = np.min(d2) < 1e-12  # el proyectado debe ser EXACTAMENTE un punto verificado
    npass, nfail = check(
        "T16 project_theta hace 'snap' de un punto invalido a uno del "
        "conjunto verificado (shielding)", ok, npass, nfail)

    cfg_s = default_cfg()
    cfg_s.dNmax = 0  # solo para que el conjunto 1DOF no quede vacio, ver T7
    lo_s, hi_s = action_bounds("stable", cfg_s, "constrained")
    ok = np.allclose(
        project_theta("stable", "constrained", cfg_s, lo_s, hi_s, 5.0),
        np.minimum(hi_s, np.maximum(lo_s, 5.0)),
    )
    npass, nfail = check(
        "T16b project_theta sigue siendo el recorte simple de siempre para "
        "'stable' (sin cambios de comportamiento)", ok, npass, nfail)

    # T17 -----------------------------------------------------------------
    cfg_r = default_cfg()
    cfg_r.unstable.rho, cfg_r.unstable.No, cfg_r.unstable.Ko = 1.05, 4, 1.0
    cfg_r.Tsim, cfg_r.ref, cfg_r.n_ep = 400, 0.1, 30
    res_r = rl_train("unstable_filtered", cfg_r, "constrained", "gaussian", seed=0)
    Cn_r, Cd_r, info_r = design_controller("unstable_filtered", res_r.theta, cfg_r)
    rep_r = internal_stability(Cn_r, Cd_r, info_r.Gn, info_r.Gd)
    d2 = np.sum((cfg_r._filtered_feasible - res_r.theta) ** 2, axis=1)
    ok = rep_r.internally_stable and np.min(d2) < 1e-12
    npass, nfail = check(
        f"T17 rl_train sobre unstable_filtered converge a un punto "
        f"verificado e internamente estable (theta={np.round(res_r.theta,3)})",
        ok, npass, nfail)

    # T18 -----------------------------------------------------------------
    # Frontera de realizabilidad del filtro W(z)=(w1 z+w0)/(z-wp) en funcion
    # de |rho_o|: ver MANUSCRITOACTUAL.tex, Remark despues de
    # Theorem thm:youla-filtered, y BITACORA.md seccion 9 (2026-10-15,
    # "Grupo 2... unificar el lado inestable").
    def _n_realizable(rho, No, Ko, n_grid=11):
        Gn, Gd = plant_poly(Ko, rho, No)
        kept = 0
        for wp in np.linspace(-0.98, 0.98, n_grid):
            for w0 in np.linspace(-2.0, 2.0, n_grid):
                for w1 in np.linspace(-2.0, 2.0, n_grid):
                    Wn, Wd = np.array([w1, w0]), np.array([1.0, -wp])
                    Tn, Td = To_youla_filtered(rho, No, Wn, Wd)
                    Cn, Cd = controller_from_To(Tn, Td, Gn, Gd)
                    r = roots_safe(Cd)
                    maxpole = np.max(np.abs(r)) if r.size else 0.0
                    if maxpole < 1.0 - 1e-6:
                        kept += 1
        return kept
    ok = (_n_realizable(1.05, 5, 3.0) > 0) and (_n_realizable(1.2, 5, 3.0) > 0) \
        and (_n_realizable(1.3, 5, 3.0) == 0) and (_n_realizable(2.0, 5, 3.0) == 0)
    npass, nfail = check(
        "T18 la frontera de realizabilidad del filtro de orden 1 esta entre "
        "rho=1.2 (realizable) y rho=1.3 (no realizable), independiente de No",
        ok, npass, nfail)

    print(f"\n  Resultado: {npass} verificaciones superadas, {nfail} fallidas.")
    if nfail > 0:
        warnings.warn("Hay verificaciones fallidas.")
    return npass, nfail


# ============================================================================
# 11. UTILIDADES
# ============================================================================
def polyadd(a, b):
    a = np.atleast_1d(np.asarray(a, dtype=float))
    b = np.atleast_1d(np.asarray(b, dtype=float))
    n = max(len(a), len(b))
    ap = np.concatenate([np.zeros(n - len(a)), a])
    bp = np.concatenate([np.zeros(n - len(b)), b])
    return ap + bp


def poly_coprime(n, d, tol=1e-6):
    """Elimina raices comunes numericamente. A diferencia de minreal, se usa
    SOLO para obtener la representacion coprima del controlador, nunca antes
    de cerrar el lazo (C11)."""
    n = trim_poly(n)
    d = trim_poly(d)
    rn, rd = roots_safe(n), roots_safe(d)
    keep_n = np.ones(len(rn), dtype=bool)
    keep_d = np.ones(len(rd), dtype=bool)
    for i in range(len(rn)):
        for j in range(len(rd)):
            if keep_d[j] and keep_n[i] and abs(rn[i] - rd[j]) < 1e-8:
                keep_n[i] = False
                keep_d[j] = False
                break
    gn, gd = n[0], d[0]
    n2 = gn * np.real(np.poly(rn[keep_n]))
    d2 = gd * np.real(np.poly(rd[keep_d]))
    return n2, d2


def trim_poly(p):
    p = np.atleast_1d(np.asarray(p, dtype=float)).flatten()
    idx = np.nonzero(np.abs(p) > 1e-14)[0]
    return np.array([0.0]) if idx.size == 0 else p[idx[0]:]


def roots_safe(p):
    p = trim_poly(p)
    return np.array([], dtype=complex) if len(p) <= 1 else np.roots(p)


def set_seed(s):
    np.random.seed(int(s) % (2 ** 32))


def check(name, ok, npass, nfail):
    if ok:
        print(f"  [ OK ] {name}")
        return npass + 1, nfail
    print(f"  [FALLA] {name}")
    return npass, nfail + 1


def banner(txt):
    bar = "=" * 74
    print(f"\n{bar}\n{txt}\n{bar}")


def med_or_nan(x, i):
    x = np.atleast_1d(x)
    if x.size == 0 or len(x) < i or not np.isfinite(x[i - 1]):
        return np.nan
    return float(x[i - 1])


def ternario(c, a, b):
    return a if c else b


def cfg_checksum(cfg):
    vals = [cfg.stable.Ko, cfg.stable.rho, cfg.stable.No,
             cfg.unstable.Ko, cfg.unstable.rho, cfg.unstable.No, cfg.a0_nominal,
             cfg.sigma.K, cfg.sigma.rho, cfg.sigma.N, cfg.dNmax, cfg.umax,
             cfg.Tsim, cfg.M]
    s = "".join(f"{v:g}" for v in vals)
    return sum(ord(c) for c in s)


def write_csv(cfg, fname, header, rows):
    """Exportacion con procedencia (C8): marca de tiempo y checksum de la
    configuracion, para que toda cifra publicada sea trazable a su origen."""
    os.makedirs(cfg.outdir, exist_ok=True)
    path = os.path.join(cfg.outdir, fname)
    with open(path, "w", newline="") as f:
        f.write(f"# generado: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# checksum_config: {cfg_checksum(cfg)}\n")
        f.write(",".join(header) + "\n")
        for row in rows:
            cells = [v if isinstance(v, str) else f"{v:.10g}" for v in row]
            f.write(",".join(cells) + "\n")
    print(f"  -> {path}")


# ============================================================================
# 8. ACOTAMIENTO BAJO SATURACION, LAZO DE PRESION (respaldo pedido por Hugo
#    Garces, ver BITACORA.md secciones 7.1 y 9, 2026-10-19/20)
# ============================================================================
def pressure_saturation_demo(cfg, theta=(0.84, -1.143, 1.143), umax=0.15,
                              M=60, seed=0):
    """Respuesta saturada del lazo de presion (rho_o=1.05, No=4, Ko=1.0,
    Section sec:applied) bajo el presupuesto de incertidumbre fisico del
    Lazo 2 (valorescasofisico.txt), para responder si hay estabilidad
    (acotamiento) bajo saturacion del actuador aunque no haya seguimiento
    exacto (To(1)!=1, ver BITACORA.md seccion 7.1).

    `theta` es uno de los diez puntos ya certificados y reportados en
    Table~tab:filtered-restarts (baseline escalar, best-of-3): el seed cuyo
    ISE (0.368) es, junto con otro (3.27), uno de los dos valores que
    promediados dan exactamente la mediana ya publicada (1.82) -- se tomo
    el menor de los dos deliberadamente, para no ilustrar el mejor caso de
    los diez sino uno neutral que bracketea la mediana por abajo.

    `umax` se eligio por barrido (ver BITACORA.md seccion 9): es el menor
    valor redondo para el que, bajo el presupuesto de abajo, NINGUNA de
    M realizaciones diverge. Valores mas ajustados (p.ej. umax=0.10) SI
    producen divergencias (4/60) pese a que el criterio lineal
    (internal_stability) las marca como estables -- una ilustracion
    concreta del hueco metodologico que motiva el item de "future work"
    sobre una cota regional bajo saturacion vía condicion sectorial
    (Conclusions).

    No modifica monte_carlo()/compute_kpi(): calcula directamente max|y|
    (acotamiento) y el error final e(T) (seguimiento), que esas funciones
    no devuelven.
    """
    cfg = copy_cfg(cfg)
    cfg.unstable.rho, cfg.unstable.No, cfg.unstable.Ko = 1.05, 4, 1.0
    cfg.ref = 1.0
    cfg.umax = umax
    Cn, Cd, info = design_controller("unstable_filtered", theta, cfg)

    nominal = sim_loop(Cn, Cd, cfg.unstable.Ko, cfg.unstable.rho,
                        cfg.unstable.No, cfg, info.gamma)

    cfg_mc = copy_cfg(cfg)
    cfg_mc.sigma.K = 0.175 * cfg.unstable.Ko   # punto medio de 15-20%, Lazo 2
    cfg_mc.sigma.rho = 0.005                    # "pequena", <=0.01 recomendado
    cfg_mc.sigma.N = 1.0                        # ~1 muestra, Lazo 2
    cfg_mc.dNmax = 1

    set_seed(seed)
    max_y = np.full(M, np.nan)
    e_final = np.full(M, np.nan)
    stable_lin = np.zeros(M, dtype=bool)
    for mi in range(M):
        d = delta_struct("gaussian", cfg_mc, cfg_mc.dNmax)
        Np = max(0, cfg.unstable.No + d.dN)
        Gn, Gd = plant_poly(cfg.unstable.Ko + d.dK, cfg.unstable.rho + d.drho, Np)
        rep = internal_stability(Cn, Cd, Gn, Gd)
        stable_lin[mi] = rep.internally_stable
        o = sim_loop(Cn, Cd, cfg.unstable.Ko + d.dK, cfg.unstable.rho + d.drho,
                     Np, cfg, info.gamma)
        max_y[mi] = float(np.max(np.abs(o.y)))
        e_final[mi] = float(o.e[-1])

    out = NS()
    out.theta, out.umax, out.cfg, out.info = theta, umax, cfg, info
    out.nominal = nominal
    out.stable_lin, out.max_y, out.e_final = stable_lin, max_y, e_final
    out.diverged = max_y > 100.0
    return out


def pressure_sat_report(cfg):
    banner("ACOTAMIENTO BAJO SATURACION, LAZO DE PRESION (RESPALDO C7)")
    res = pressure_saturation_demo(cfg)
    n = res.nominal
    # Segunda fila de tab:pressure-sat (umax=0.10, umbral mas ajustado, donde
    # SI se observan divergencias): corregido 2026-10-20 -- esta fila se
    # habia calculado de forma ad-hoc en una sesion interactiva y nunca
    # quedaba guardada en el CSV citado por \verified{...}, pese a estar
    # impresa en el manuscrito. Ver BITACORA.md seccion 9.
    res_tight = pressure_saturation_demo(cfg, umax=0.10)
    print(f"  Corrida nominal: ref={res.cfg.ref}, umax={res.umax}, "
          f"theta={res.theta}")
    print(f"    max|u|={np.max(np.abs(n.u)):.4f}  "
          f"muestras saturadas={int(np.sum(np.isclose(np.abs(n.u), res.umax)))}")
    print(f"    y_ss={np.mean(n.y[-20:]):.4f}  e_final={n.e[-1]:.4f}  "
          f"max|y|={np.max(np.abs(n.y)):.4f}")

    bounded = ~res.diverged
    print(f"\n  Ensamble Monte Carlo (M={len(res.max_y)}, presupuesto fisico "
          f"Lazo 2, delay incluido):")
    print(f"    estables por criterio lineal: {res.stable_lin.sum()}/{len(res.stable_lin)}")
    print(f"    divergen bajo saturacion pese a pasar el criterio lineal: "
          f"{res.diverged.sum()}/{len(res.diverged)}")
    print(f"    max|y| (acotadas) mediana={np.median(res.max_y[bounded]):.4f}  "
          f"RIQ={np.percentile(res.max_y[bounded], 75) - np.percentile(res.max_y[bounded], 25):.4f}")
    print(f"    e(T) final (acotadas) mediana={np.median(res.e_final[bounded]):.4f}  "
          f"RIQ={np.percentile(res.e_final[bounded], 75) - np.percentile(res.e_final[bounded], 25):.4f}")

    # Figura (primera del paper): y(t), u(t), e(t) de la corrida nominal.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = np.arange(1, len(n.y) + 1)
    Tplot = 150
    fig, axes = plt.subplots(3, 1, figsize=(5.5, 6.0), sharex=True)
    axes[0].plot(k[:Tplot], n.y[:Tplot], "b-")
    axes[0].axhline(n.r[0], color="k", linestyle="--", linewidth=0.8, label="reference")
    axes[0].set_ylabel("$y_k$")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].plot(k[:Tplot], n.u[:Tplot], "r-")
    axes[1].axhline(res.umax, color="k", linestyle=":", linewidth=0.8)
    axes[1].axhline(-res.umax, color="k", linestyle=":", linewidth=0.8)
    axes[1].set_ylabel("$u_k$")
    axes[2].plot(k[:Tplot], n.e[:Tplot], "g-")
    axes[2].set_ylabel("$e_k$")
    axes[2].set_xlabel("sample $k$")
    fig.tight_layout()
    os.makedirs(cfg.outdir, exist_ok=True)
    path = os.path.join(cfg.outdir, "fig_pressure_saturation.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"\n  Figura guardada en {path}")

    bounded_t = ~res_tight.diverged
    print(f"\n  Ensamble Monte Carlo, umax={res_tight.umax} (umbral mas ajustado): "
          f"divergen {res_tight.diverged.sum()}/{len(res_tight.diverged)}  "
          f"max|y| (acotadas) mediana={np.median(res_tight.max_y[bounded_t]):.4f}")

    def _row(r, bnd):
        return [ti for ti in r.theta] + [
            r.umax, len(r.max_y), int(r.stable_lin.sum()), int(r.diverged.sum()),
            np.median(r.max_y[bnd]),
            np.percentile(r.max_y[bnd], 75) - np.percentile(r.max_y[bnd], 25),
            np.median(r.e_final[bnd]),
            np.percentile(r.e_final[bnd], 75) - np.percentile(r.e_final[bnd], 25)]

    rows = [_row(res, bounded), _row(res_tight, bounded_t)]
    write_csv(cfg, "pressure_saturation.csv",
              ["wp", "w0", "w1", "umax", "M", "estables_criterio_lineal",
               "divergen_bajo_saturacion", "maxY_mediana", "maxY_RIQ",
               "eFinal_mediana", "eFinal_RIQ"], rows)


# ============================================================================
# 9. BARRIDO |rho_o| x No CONTRA LA COTA FUNDAMENTAL (Theorem thm:np /
#    thm:impossible; pendiente del §8 de BITACORA.md, ver seccion 9)
# ============================================================================
def rho_No_sweep_report(cfg, rho_mark=1.05, No_mark=4):
    """Cuantifica, sobre una grilla de (|rho_o|,No), la frase ya escrita en
    la Discusion del manuscrito ('the tolerable uncertainty shrinks as
    |rho_o|^-No'): Theorem~thm:np da ||To||inf>=|rho_o|^No, y
    Theorem~thm:impossible convierte eso en un techo de incertidumbre
    estructurada tolerable, ||dG||inf<=|rho_o|^-No. Hasta ahora el paper
    solo evaluaba esta cota en 2-3 puntos sueltos (tab:norm_unstable,
    seccion sec:applied); esto la muestra como funcion continua de ambas
    variables.

    `rho_mark`/`No_mark` identifican el punto aplicado (lazo de presion) ya
    reportado en el texto (rho_o=1.05, No=4, umbral=0.823, contra
    ||dG||=2.465 con retardo incluido) para anclar la figura a un numero ya
    publicado.
    """
    rhos = np.linspace(1.01, 3.0, 300)
    Nos_curvas = [1, 2, 3, 4, 5, 6, 8, 10]
    thr_mark = np_lower_bound(rho_mark, No_mark) ** -1

    rows = [[rho, No, np_lower_bound(rho, No) ** -1]
            for No in Nos_curvas
            for rho in [1.02, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 2.5, 3.0]]
    write_csv(cfg, "rho_No_sweep.csv",
              ["rho_o", "No", "umbral_dG_tolerable"], rows)

    banner("BARRIDO |rho_o| x No CONTRA LA COTA FUNDAMENTAL (C9)")
    print(f"  Umbral tolerable en el punto aplicado (rho_o={rho_mark}, "
          f"No={No_mark}): |rho_o|^-No={thr_mark:.4f}")
    print(f"  (vs. ||dG||inf=2.465 con retardo incluido en sec:applied: "
          f"{thr_mark:.4f} < 2.465, infeasible por un factor "
          f"{2.465/thr_mark:.1f}x)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for No in Nos_curvas:
        thr = np_lower_bound(rhos, No) ** -1.0
        ax.plot(rhos, thr, label=f"$N_o={No}$", linewidth=1.2)
    ax.axhline(1.0, color="k", linewidth=0.8, linestyle="--")
    ax.scatter([rho_mark], [thr_mark], color="red", zorder=5)
    ax.annotate(
        f"applied pressure loop\n$(\\rho_o,N_o)=({rho_mark},{No_mark})$\n"
        f"threshold$={thr_mark:.3f}$",
        xy=(rho_mark, thr_mark), xytext=(1.5, thr_mark * 8), fontsize=7,
        arrowprops=dict(arrowstyle="->", lw=0.6))
    ax.set_yscale("log")
    ax.set_xlabel(r"$|\rho_o|$")
    ax.set_ylabel(r"tolerable $\|\Delta G\|_\infty\leq|\rho_o|^{-N_o}$")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    os.makedirs(cfg.outdir, exist_ok=True)
    path = os.path.join(cfg.outdir, "fig_rho_No_sweep.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"\n  Figura guardada en {path}")


# ============================================================================
# 10. FUNCIONES DE SENSIBILIDAD (S_o, margenes, rechazo a disturbios,
#     sensibilidad a ruido) PARA CADA FILA DE tab:ablation (pendiente del
#     §8 de BITACORA.md, sustituye el \TBD de la linea "report ||S_o||...")
# ============================================================================
def step_response_poly(num, den, T):
    """Respuesta a un escalon unitario (desde reposo) de num(z)/den(z), T
    muestras, forma directa. Mismo convenio de coeficientes (mayor a menor
    grado) que el resto del archivo. No hace falta la maquinaria de
    saturacion/anti-windup de sim_loop() porque aqui todo es lineal (S_o,
    GS, KS son funciones de transferencia nominales, sin incertidumbre)."""
    den = np.atleast_1d(np.asarray(den, dtype=float))
    num = np.atleast_1d(np.asarray(num, dtype=float))
    a = den / den[0]
    b = num / den[0]
    na, nb = len(a), len(b)
    n = max(na, nb)
    y = np.zeros(T + n)
    u = np.zeros(T + n)
    u[n:] = 1.0
    for k in range(n, T + n):
        acc = 0.0
        for i in range(nb):
            acc += b[i] * u[k - i]
        for i in range(1, na):
            acc -= a[i] * y[k - i]
        y[k] = acc
    return y[n:]


def gain_phase_margins(num, den, Ngrid=20001):
    """Margenes de ganancia y fase clasicos de L(z)=num(z)/den(z), por
    malla de frecuencias sobre el circulo unitario (mismo Ngrid/convenio que
    hinf_norm_poly). Devuelve (GM, PM_grados); np.nan si no hay cruce (la
    celda correspondiente debe quedar vacia en la tabla, no rellenarse, C8)."""
    w = np.linspace(1e-6, np.pi, Ngrid)
    z = np.exp(1j * w)
    L = np.polyval(num, z) / np.polyval(den, z)
    mag = np.abs(L)
    phase = np.unwrap(np.angle(L))

    GM = np.nan
    idx = np.where(np.diff(np.sign(phase - (-np.pi))))[0]
    if idx.size > 0:
        i = idx[0]
        f = (-np.pi - phase[i]) / (phase[i + 1] - phase[i])
        magc = mag[i] + f * (mag[i + 1] - mag[i])
        GM = 1.0 / magc if magc > 0 else np.nan

    PM = np.nan
    idx2 = np.where(np.diff(np.sign(mag - 1.0)))[0]
    if idx2.size > 0:
        i = idx2[0]
        f = (1.0 - mag[i]) / (mag[i + 1] - mag[i])
        ph = phase[i] + f * (phase[i + 1] - phase[i])
        PM = np.degrees(ph + np.pi)
    return GM, PM


def sensitivity_metrics(Cn, Cd, Gn, Gd, Tn, Td, cfg, T=400):
    """Las cinco cantidades que pedia el \\TBD de sec:tbd, para un (Cn,Cd,Gn,
    Gd,Tn,Td) ya disenado: ||S_o||inf, margen de modulo, GM, PM, IAE de
    rechazo de disturbio de carga (escalon unitario via GS=G S_o) y
    sensibilidad a ruido de medicion (||KS||inf=||C S_o||inf, el bloque
    estandar de Skogestad-Postlethwaite para el ruido en el actuador)."""
    Sn = polyadd(Td, -Tn)
    Sd = Td
    hinf_S = hinf_norm_poly(Sn, Sd, cfg.Ngrid)
    modulus_margin = 1.0 / hinf_S if hinf_S > 0 else np.nan

    Ln = np.convolve(Cn, Gn)
    Ld = np.convolve(Cd, Gd)
    GM, PM = gain_phase_margins(Ln, Ld, cfg.Ngrid)

    GSn = np.convolve(Gn, Sn)
    GSd = np.convolve(Gd, Sd)
    y_d = step_response_poly(GSn, GSd, T)
    iae_disturbance = float(np.sum(np.abs(y_d)))

    KSn = np.convolve(Cn, Sn)
    KSd = np.convolve(Cd, Sd)
    hinf_KS = hinf_norm_poly(KSn, KSd, cfg.Ngrid)

    out = NS()
    out.hinf_S, out.modulus_margin = hinf_S, modulus_margin
    out.GM, out.PM = GM, PM
    out.iae_disturbance, out.hinf_KS = iae_disturbance, hinf_KS
    return out


def sensitivity_report(cfg):
    banner("FUNCIONES DE SENSIBILIDAD POR CONFIGURACION (tab:ablation) (C10)")
    phys = applied_stable_cfg()
    cfg = copy_cfg(cfg)
    cfg.stable = phys.stable

    e1_rows = [
        ("RL projected on Theta", -0.355),
        ("RL on a fixed box", -0.002),
        ("nominal a0=-0.5", -0.500),
        ("exhaustive search on Theta", -0.136),
    ]
    e2_rows = [
        ("RL projected on Theta", 0.179),
        ("RL on a fixed box", 1.447),
        ("nominal KT=0.25", 0.250),
        ("exhaustive search on Theta", 0.179),
    ]

    rows = []
    print(f"  {'exp.':<4} {'method':<26} {'theta':>8} {'||S_o||':>9} "
          f"{'mod.marg':>9} {'GM':>8} {'PM(deg)':>9} {'IAE_d':>10} {'||KS||':>9}")
    for tag, scenario, cases in [("E1", "stable", e1_rows),
                                  ("E2", "stable2dof", e2_rows)]:
        for method, theta in cases:
            Cn, Cd, info = design_controller(scenario, theta, cfg)
            m = sensitivity_metrics(Cn, Cd, info.Gn, info.Gd, info.Tn, info.Td, cfg)
            gm_s = f"{m.GM:8.3f}" if np.isfinite(m.GM) else "   --   "
            pm_s = f"{m.PM:9.2f}" if np.isfinite(m.PM) else "   --    "
            print(f"  {tag:<4} {method:<26} {theta:8.3f} {m.hinf_S:9.4f} "
                  f"{m.modulus_margin:9.4f} {gm_s} {pm_s} "
                  f"{m.iae_disturbance:10.3f} {m.hinf_KS:9.4f}")
            rows.append([tag, method, theta, m.hinf_S, m.modulus_margin,
                         m.GM, m.PM, m.iae_disturbance, m.hinf_KS])

    write_csv(cfg, "sensitivity_ablation.csv",
              ["experimento", "metodo", "theta", "hinf_So", "margen_modulo",
               "GM", "PM_grados", "IAE_disturbio", "hinf_KS"], rows)


# ============================================================================
# PUNTO DE ENTRADA
# ============================================================================
def RL_GPPI_corrected(mode="all"):
    cfg = default_cfg()
    banner(f"RL-GPPI corregido (Python)  |  modo: {mode}")
    m = mode.lower()
    if m == "selftest":
        selftest(cfg)
    elif m == "design":
        design_report(cfg)
    elif m == "uub":
        uub_report(cfg)
    elif m == "rl":
        rl_study(cfg)
    elif m == "mc":
        mc_report(cfg)
    elif m == "pressure_sat":
        pressure_sat_report(cfg)
    elif m == "rho_no_sweep":
        rho_No_sweep_report(cfg)
    elif m == "sensitivity":
        sensitivity_report(cfg)
    elif m == "all":
        selftest(cfg)
        design_report(cfg)
        uub_report(cfg)
        mc_report(cfg)
        rl_study(cfg)
        pressure_sat_report(cfg)
        rho_No_sweep_report(cfg)
        sensitivity_report(cfg)
    else:
        raise ValueError(f"Modo desconocido: {mode}")


if __name__ == "__main__":
    RL_GPPI_corrected(sys.argv[1] if len(sys.argv) > 1 else "all")
