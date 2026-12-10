# Stability-Constrained Reinforcement Learning for Tuning Dead-Time Controllers

**Autor:** Guillermo Zieballe Jarpa. Doctorado en Inteligencia Artificial, Universidad de Concepción.
**Profesor guía:** Hugo O. Garcés.
**Curso:** Investigación Dirigida, 2026.

*English summary.* This repository contains the code, data and results needed to
reproduce every number, table and figure of the report *Stability-Constrained
Reinforcement Learning for Tuning Dead-Time Controllers: A Benchmark Against
Classical and Data-Driven Methods* (`informe/informe.pdf`). Four RL agents
(projected scalar policy gradient, PPO, DDPG, TD3) tune a generalized predictive
PI (GPPI) controller on two boiler loops. In the constrained mode, exploration is
restricted to an admissible set Θ derived from a frequency-wise small-gain
condition. The agents are compared with an unconstrained (box) ablation and with
PI, MPC, an adaptive self-tuning regulator and VRFT, all evaluated on the same
fixed sets of uncertain plants.

## Contenido

| Ruta | Qué es |
|---|---|
| `informe/` | Fuente LaTeX del informe (`informe.tex`, `referencias.bib`), tabla y figuras, y el PDF compilado |
| `reproducir.py` | Ejecuta todo el flujo en orden |
| `base_informe.py` | Escenarios (E1, E2, presión), cota dependiente de la frecuencia `W(ω)`, borde `a0_max` de Θ, conjuntos fijos de plantas, simulación lineal, KPIs y autoverificación |
| `verificacion_cotas.py` | Reproduce los números teóricos (W(0), máx W, a0_max, límite de 1,106 en presión, comparación con la cota constante heredada) |
| `entrenar_informe.py` | Entrena los 4 agentes en modo restringido y de caja con 10 semillas |
| `evaluar_informe.py` | Evalúa agentes y benchmarks sobre los conjuntos fijos y genera el resumen |
| `benchmarks_informe.py` | Diseño de PI (SIMC / máx. ganancia integral con Ms ≤ 2), MPC sin offset, regulador adaptativo (RLS + RST) y VRFT |
| `tabla_informe.py`, `figuras_informe.py`, `dinamica_informe.py` | Tabla II, Fig. 2 (H1) y Fig. 3 (simulación dinámica) |
| `estadistica_informe.py` | Fisher exacto, intervalos de Clopper-Pearson y Wilcoxon pareado (con Bonferroni), incluido RL vs. MPC |
| `rl_gppi_corrected.py`, `rl_deep_agents.py` | Bibliotecas base: diseño del controlador vía T_o, parametrización de Youla, proyección sobre Θ y agentes PPO/DDPG/TD3 implementados en NumPy. Contienen además funciones de experimentos anteriores que el informe no usa |
| `resultados_informe/` | Base de datos analizada (ver abajo) |
| `resultados_informe/historico/` | Resultados de versiones anteriores citadas en la Discusión: E2 con diseño 2DOF sin integrador (cota constante) y E1 con cota constante |
| `docs/` | Valores físicos del caso de la caldera y diseño de los agentes |

## Requisitos

Python ≥ 3.10 con `numpy`, `scipy` y `matplotlib` (probado con Python 3.14,
NumPy 2.4, SciPy 1.17, Matplotlib 3.10). No se usa PyTorch. Para el PDF hace
falta una distribución de LaTeX con `IEEEtran`.

```
pip install -r requirements.txt
```

## Reproducción

Todos los scripts se ejecutan desde la raíz del repositorio.

```
python reproducir.py --rapido   # minutos: cotas, tabla, figuras y estadística desde los CSV incluidos
python reproducir.py            # ~1,5 h: regenera también plantas, entrenamiento y evaluación
cd informe && pdflatex informe && bibtex informe && pdflatex informe && pdflatex informe
```

Las semillas son fijas: los conjuntos de plantas usan `SEED_PLANTS = 20261208`
y cada corrida de entrenamiento usa su número de semilla (1 a 10), de modo que
la ejecución completa reproduce los CSV incluidos.

| Resultado del informe | Script |
|---|---|
| Sec. II-B y III-A, Tabla I (W(ω), Θ de E1 y E2, límite de presión) | `verificacion_cotas.py` |
| Fig. 2 y H1 (episodios inestables en entrenamiento) | `entrenar_informe.py`, `figuras_informe.py`, `estadistica_informe.py` (T1) |
| Tabla II (estabilidad, ISE, P90, CE) y H2, H3 | `evaluar_informe.py`, `tabla_informe.py` |
| Comparación pareada RL vs. MPC | `estadistica_informe.py` (T4) |
| Fig. 3 (simulación dinámica) | `dinamica_informe.py` |

## Datos (`resultados_informe/`)

| Archivo | Columnas |
|---|---|
| `plantas_{E1_in,E2_in,LLAMA_stress,PRES_in,PRES_stress}.csv` | 300 plantas por conjunto: `idx, dK, drho, dN, K, rho, N` |
| `theta_admisible_PRES.csv` | 907 puntos de Θ en presión: `wp, w0, w1, hinf_To, max_polo_controlador` |
| `episodios_{E1,E2,PRES}.csv` | Un registro por episodio de entrenamiento: `escenario, metodo, modo, semilla, fase, episodio, recompensa, planta_in_bound, lazo_estable` |
| `thetas_{E1,E2,PRES}.csv` | Parámetro final aprendido por cada corrida |
| `eval_RL_*.csv`, `eval_BENCH.csv` | Evaluación por planta: `escenario, conjunto, metodo, modo, semilla, planta, estable, ISE, IAE, CE` |
| `resumen_tabla.csv` | Medianas, P90 y tasas de estabilidad por método (fuente de la Tabla II) |
| `h1_episodios_inestables.csv` | Conteos de H1 por escenario, agente y modo |
| `dinamica_resumen.csv` | ISE de la simulación dinámica de la Fig. 3 |
| `estadistica/` | Salidas de las pruebas T1 a T4 |

## Notas

- En el lazo de llama (E1 y E2) el controlador es un GPPI con acción integral y
  Θ garantiza estabilidad robusta para toda planta dentro de la cota.
- En el lazo de presión (planta inestable), Θ se construyó con la cota constante
  heredada. `verificacion_cotas.py` muestra que con la cota correcta ningún
  controlador lineal cumple la condición de ganancia pequeña (mínimo alcanzable
  1,106 > 1), por lo que allí los resultados de estabilidad son empíricos. Este
  punto se discute en el informe y queda como trabajo futuro.
- No se modela saturación del actuador, porque la garantía es lineal.
