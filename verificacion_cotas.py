"""
verificacion_cotas.py -- Reproduce los numeros teoricos del informe
(Secciones II-B y III-A, Tabla I y Discusion).

1. Cota dependiente de la frecuencia W(w) en el lazo de llama (E1 sin retardo,
   E2 con |dN| <= 2): W(0), max W, borde a0_max del conjunto admisible
   Theta = {a0 : max_w |To(w; a0)| W(w) <= 1} y monotonia en a0 (que valida la
   busqueda por biseccion).
2. Validacion empirica de Theta: estabilidad del GPPI en el borde y fuera de el
   sobre los conjuntos fijos de plantas.
3. Comparacion con la cota constante heredada (gamma de dG_budget), que omite
   el termino cruzado a*b y, en la planta inestable, usa el extremo
   equivocado del polo.
4. Lazo de presion (inestable): minimo alcanzable de max_w |To W| impuesto por
   la interpolacion To(rho) = 1 (Nevanlinna-Pick ponderado, con el factor
   exterior de W) y verificacion de que ninguno de los 907 puntos de Theta
   cumple la condicion de ganancia pequena con la cota correcta.

Uso:  python verificacion_cotas.py      (requiere los conjuntos de plantas y
      theta_admisible_PRES.csv, que genera base_informe.py)
"""
import numpy as np

import base_informe as B
import rl_gppi_corrected as G


def flame():
    w = np.linspace(1e-6, np.pi, 20000)
    z = np.exp(1j * w)
    print("== 1-2. Lazo de llama: cota dependiente de la frecuencia")
    for esc, sid in [("E1", "E1_in"), ("E2", "E2_in")]:
        cfg, scen = B.scenario_cfg(esc)
        W = B.dG_weight_freq(cfg, w)
        a0max = cfg.a0_hi_override
        grid = np.linspace(-0.9, 0.9, 181)
        peaks = [np.max(np.abs((1 + a) / (z + a)) * W) for a in grid]
        mono = bool(np.all(np.diff(peaks) >= -1e-12))
        print(f"  {esc}: dNmax={cfg.dNmax}  W(0)={W[0]:.3f}  max W={W.max():.3f}  "
              f"a0_max={a0max:.4f}  max|To W| monotono en a0: {mono}")
        ps = B.load_plant_set(sid)
        for a0 in [-0.9, a0max, min(a0max + 0.3, 0.9)]:
            st, ise, _, _ = B.evaluate_theta(scen, a0, cfg, ps)
            print(f"     a0={a0:+.3f}  estables en {sid}: {100 * st.mean():5.1f}%  "
                  f"ISE mediano={np.nanmedian(ise):.2f}")


def legacy_gamma():
    print("== 3. Cota constante heredada (dG_budget) vs. supremo correcto de W")
    w = np.linspace(1e-6, np.pi, 20000)
    for esc in ["E1", "E2"]:
        cfg, _ = B.scenario_cfg(esc)
        g_old = G.dG_budget(cfg, "stable", cfg.dNmax > 0)
        print(f"  {esc}: gamma heredada={g_old:.3f}   max W correcto={B.dG_weight_freq(cfg, w).max():.3f}")
    cfg, _ = B.scenario_cfg("PRES", with_feasible=False)
    p = cfg.unstable
    a = 3 * cfg.sigma.K / p.Ko
    b1 = 3 * cfg.sigma.rho / abs(1 - (p.rho - 3 * cfg.sigma.rho))
    print(f"  PRES: gamma heredada={G.dG_budget(cfg, 'unstable', False):.3f}   "
          f"|DeltaG(1)| correcto={a + b1 + a * b1:.3f}")


def pressure():
    print("== 4. Lazo de presion: limite por interpolacion To(rho) = 1")
    cfg, scen = B.scenario_cfg("PRES")
    p = cfg.unstable
    K, rho, N = p.Ko, p.rho, p.No
    sK, sr = cfg.sigma.K, cfg.sigma.rho
    a = 3 * sK / K
    xs = np.linspace(rho - 3 * sr, rho + 3 * sr, 41)

    def W(z):
        b = 3 * sr / np.min(np.abs(z[:, None] - xs[None, :]), axis=1)
        return a + b + a * b

    # factor exterior de W evaluado en rho (|rho| > 1): formula de Poisson
    w = np.linspace(-np.pi, np.pi, 200001)
    z = np.exp(1j * w)
    P = (rho ** 2 - 1) / np.abs(rho - z) ** 2 / (2 * np.pi)
    Wo_rho = np.exp(np.trapezoid(P * np.log(W(z)), w))
    print(f"  sin peso: min ||To||inf = rho^(N+1) = {rho ** (N + 1):.3f}")
    print(f"  con peso: min max|To W| = rho^(N+1) |W_o(rho)| = {rho ** (N + 1) * Wo_rho:.3f} (> 1: sin garantia)")
    wg = np.linspace(1e-5, np.pi, 4000)
    zg = np.exp(1j * wg)
    Wg = W(zg)
    Gz = K * zg ** (-N) / (zg - rho)
    worst = []
    for th in np.asarray(cfg.feasible_override)[:, :3]:
        Cn, Cd, _ = G.design_controller(scen, th, cfg)
        C = np.polyval(Cn, zg) / np.polyval(Cd, zg)
        T = C * Gz / (1 + C * Gz)
        worst.append(np.max(np.abs(T) * Wg))
    worst = np.array(worst)
    print(f"  Theta de presion: {len(worst)} puntos, max|To W| entre {worst.min():.3f} y "
          f"{worst.max():.3f}; cumplen la condicion: {int(np.sum(worst <= 1))}")


if __name__ == "__main__":
    flame()
    legacy_gamma()
    pressure()
