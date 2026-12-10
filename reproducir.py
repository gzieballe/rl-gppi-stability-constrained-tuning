"""
reproducir.py -- Reproduce todos los resultados del informe, en orden.

    python reproducir.py            # todo: plantas, cotas, entrenamiento,
                                    # evaluacion, tabla, figuras, estadistica
                                    # (aprox. 1,5 h en un portatil)
    python reproducir.py --rapido   # solo lo que se calcula a partir de los CSV
                                    # ya incluidos (cotas, tabla, figuras y
                                    # estadistica; unos minutos)

Al final copia la tabla y las figuras a informe/, desde donde se compila
informe.tex (pdflatex + bibtex + pdflatex x2).
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

COMPLETO = [
    ["base_informe.py"],                    # conjuntos fijos de plantas + autoverificacion
    ["verificacion_cotas.py"],              # W(w), a0_max, limite de presion
    ["entrenar_informe.py", "E1"],          # 4 agentes x {restringido, caja} x 10 semillas
    ["entrenar_informe.py", "E2"],
    ["entrenar_informe.py", "PRES"],        # el mas lento (~30 min)
    ["evaluar_informe.py", "BENCH"],        # PI, MPC, adaptativo, VRFT (~30 min)
    ["evaluar_informe.py", "RL", "E1"],
    ["evaluar_informe.py", "RL", "E2"],
    ["evaluar_informe.py", "RL", "PRES"],
    ["evaluar_informe.py", "RESUMEN"],
]
POST = [
    ["tabla_informe.py"],                   # Tabla II del informe
    ["figuras_informe.py"],                 # Fig. 2 (H1)
    ["dinamica_informe.py"],                # Fig. 3 (simulacion dinamica)
    ["estadistica_informe.py"],             # Fisher, Clopper-Pearson, Wilcoxon
]


def run(cmd):
    t0 = time.time()
    print(f"\n>>> python {' '.join(cmd)}", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.run([PY] + cmd, cwd=HERE, check=True, env=env)
    print(f"    ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    rapido = "--rapido" in sys.argv
    pasos = ([["verificacion_cotas.py"]] if rapido else COMPLETO) + POST
    for c in pasos:
        run(c)
    res = os.path.join(HERE, "resultados_informe")
    inf = os.path.join(HERE, "informe")
    shutil.copy(os.path.join(res, "tabla_resultados.tex"), inf)
    for f in ["fig_h1_entrenamiento.pdf", "fig_dinamica.pdf"]:
        shutil.copy(os.path.join(res, f), os.path.join(inf, "figs"))
    print("\nListo. Compile informe/informe.tex para regenerar el PDF.")
