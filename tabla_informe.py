"""
tabla_informe.py -- Genera la tabla principal del informe (LaTeX) a partir de
resultados_informe/resumen_tabla.csv (ver evaluar_informe.py RESUMEN).

Columnas por escenario: estabilidad in-bound (%), ISE mediano, P90 del ISE,
CE mediano (in-bound) y estabilidad en el conjunto de estres (%).
"""
import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base_informe as B   # noqa: E402

ESC = [("E1", "E1_in", "LLAMA_stress"), ("E2", "E2_in", "LLAMA_stress"),
       ("PRES", "PRES_in", "PRES_stress")]
ROWS = [("RL-Escalar", "constrained", "Scalar PG"), ("RL-PPO", "constrained", "PPO"),
        ("RL-DDPG", "constrained", "DDPG"), ("RL-TD3", "constrained", "TD3"),
        ("RL-Escalar", "box", "Scalar PG"), ("RL-PPO", "box", "PPO"),
        ("RL-DDPG", "box", "DDPG"), ("RL-TD3", "box", "TD3"),
        ("PI", "-", "PI"), ("MPC", "-", "MPC"), ("Adaptativo", "-", "Adaptive (STR)"),
        ("VRFT", "-", "VRFT")]
HEAD = r"""\begin{table*}[t]
\centering
\caption{Evaluation on fixed plant sets (300 plants each). Stab.: stable plants (\%); ISE, P90 and CE
on in-bound plants (medians, unstable = $\infty$); Str.: stability on stress plants (\%). RL: median over 10
seeds. Bold: lowest median ISE among methods stable on all in-bound plants.}
\label{tab:main}
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}l ccccc ccccc ccccc@{}}
\toprule
& \multicolumn{5}{c}{E1: flame, bound without delay} & \multicolumn{5}{c}{E2: flame, bound with delay}
& \multicolumn{5}{c}{Pressure (unstable)}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(l){12-16}
Method & Stab. & ISE & P90 & CE & Str. & Stab. & ISE & P90 & CE & Str. & Stab. & ISE & P90 & CE & Str.\\
\midrule
"""
TAIL = r"""
\bottomrule
\end{tabular}
\end{table*}"""
GROUP = {"constrained": "RL, constrained ($\\Theta$)", "box": "RL, box (ablation)",
         "-": "Benchmarks"}


def _f(x, kind):
    x = float(x)
    if not np.isfinite(x):
        return "--"
    if kind == "pct":
        return f"{100 * x:.0f}" if abs(100 * x - round(100 * x)) < 0.05 else f"{100 * x:.1f}"
    if x >= 1000:
        return f"{x:.0f}"
    if x >= 100:
        return f"{x:.0f}"
    return f"{x:.1f}"


def build(path=None):
    data = {}
    with open(os.path.join(B.OUTDIR, "resumen_tabla.csv")) as f:
        for r in csv.DictReader(f):
            data[(r["escenario"], r["conjunto"], r["metodo"], r["modo"])] = r
    # mejor ISE por escenario entre metodos 100 % estables in-bound
    best = {}
    for esc, sin, _ in ESC:
        cands = [(round(float(r["ISE_med"]), 2), float(r["CE_med"]), k) for k, r in data.items()
                 if k[0] == esc and k[1] == sin and float(r["estab_min"]) >= 0.9995]
        best[esc] = min(cands)[2][2:] if cands else None
    lines = []
    last = None
    for met, modo, lab in ROWS:
        if modo != last:
            if last is not None:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{16}}{{@{{}}l}}{{\\emph{{{GROUP[modo]}}}}}\\\\")
            last = modo
        cells = [lab]
        for esc, sin, sst in ESC:
            ri = data.get((esc, sin, met, modo))
            rs = data.get((esc, sst, met, modo))
            if ri is None:
                cells += ["n/a"] * 5
                continue
            ise = _f(ri["ISE_med"], "num")
            if best[esc] == (met, modo):
                ise = f"\\textbf{{{ise}}}"
            def st(r):
                v = _f(r["estab_mediana"], "pct")
                return v + "$^\\dagger$" if float(r["estab_min"]) < 0.9995 and float(r["estab_mediana"]) >= 0.9995 else v
            cells += [st(ri), ise, _f(ri["ISE_P90"], "num"),
                      _f(ri["CE_med"], "num"), st(rs)]
        lines.append(" & ".join(cells) + "\\\\")
    body = HEAD + "\n".join(lines) + TAIL
    path = path or os.path.join(B.OUTDIR, "tabla_resultados.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write(body + "\n")
    return path, best


if __name__ == "__main__":
    p, best = build()
    print(p, best)
    print(open(p, encoding="utf-8").read())
