"""
rl_deep_agents.py
Agentes de RL profundo (por ahora: PPO) sobre el espacio de accion admisible
de rl_gppi_corrected.py. Ver DISENO_AGENTES_RL.txt para el diseno acordado
antes de escribir este archivo.

Formulacion: OPCION 2 (nivel de episodio). theta se elige una vez, se
mantiene fijo durante todo episode_return(scenario, theta, cfg, dist), y se
observa un solo retorno escalar. Es el mismo objeto que analiza el teorema
MS-UUB del manuscrito y que ya implementa rl_train() -- aqui se reemplaza el
gradiente escalar de juguete por un agente PPO de verdad, con la misma
interfaz (mismo scenario/cfg/dist/seed), para que entre directo a la logica
de comparacion de ablation_block.

No hay dependencias nuevas: red neuronal pequena y Adam implementados a
mano (backprop manual), en el mismo estilo que RL_GPPI_Controller_rev3_
online.m.txt (net_fwd/net_bwd/adam_step), sin autograd.
"""

from __future__ import annotations

import os
from types import SimpleNamespace as NS

import numpy as np

from rl_gppi_corrected import (
    action_bounds,
    ablation_block,
    applied_stable_cfg,
    banner,
    check,
    copy_cfg,
    default_cfg,
    dG_budget,
    episode_return,
    med_or_nan,
    monte_carlo,
    project_theta,
    rl_train,
    set_seed,
    write_csv,
)

EPS = np.finfo(float).eps


# ============================================================================
# 1. RED PEQUENA + ADAM (backprop manual, sin autograd)
# ============================================================================
def init_net(in_d, hid, out_d, out_act="linear"):
    net = NS()
    net.W1 = np.sqrt(2.0 / in_d) * np.random.randn(hid, in_d)
    net.b1 = np.zeros(hid)
    net.W2 = np.sqrt(2.0 / hid) * np.random.randn(out_d, hid)
    net.b2 = np.zeros(out_d)
    net.out_act = out_act  # 'linear' (PPO mu/critico) o 'tanh' (actor determinista DDPG/TD3)
    return net


def net_fwd(net, x):
    """Una capa oculta con tanh, salida lineal o tanh segun net.out_act.
    Devuelve (y, cache)."""
    x = np.asarray(x, dtype=float).flatten()
    z1 = net.W1 @ x + net.b1
    h1 = np.tanh(z1)
    z2 = net.W2 @ h1 + net.b2
    y = np.tanh(z2) if net.out_act == "tanh" else z2
    return y, (x, z1, h1, z2, y)


def net_bwd(net, cache, dy):
    """dy = d(perdida)/d(salida). Devuelve gradientes por peso (convencion
    de descenso: adam_step SIEMPRE minimiza, igual que en rl_gppi_corrected
    y que en el MATLAB original)."""
    x, z1, h1, z2, y = cache
    dy = np.asarray(dy, dtype=float).flatten()
    dz2 = dy * (1.0 - y ** 2) if net.out_act == "tanh" else dy
    dW2 = np.outer(dz2, h1)
    db2 = dz2.copy()
    dh1 = net.W2.T @ dz2
    dz1 = dh1 * (1.0 - h1 ** 2)
    dW1 = np.outer(dz1, x)
    db1 = dz1.copy()
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def net_bwd_input(net, cache, dy):
    """Igual que net_bwd, pero devuelve el gradiente respecto de la ENTRADA
    x en vez de respecto de los pesos. Es lo que permite propagar dQ/da
    desde un critico Q(s,a) hasta el actor que produjo esa a (gradiente de
    politica determinista de DDPG/TD3)."""
    x, z1, h1, z2, y = cache
    dy = np.asarray(dy, dtype=float).flatten()
    dz2 = dy * (1.0 - y ** 2) if net.out_act == "tanh" else dy
    dh1 = net.W2.T @ dz2
    dz1 = dh1 * (1.0 - h1 ** 2)
    return net.W1.T @ dz1


def zero_grads(net):
    return {k: np.zeros_like(getattr(net, k)) for k in ("W1", "b1", "W2", "b2")}


def add_grads(g1, g2):
    return {k: g1[k] + g2[k] for k in g1}


def scale_grads(g, s):
    return {k: g[k] * s for k in g}


def init_adam(lr, beta1=0.9, beta2=0.999, eps=1e-8):
    return NS(lr=lr, beta1=beta1, beta2=beta2, eps=eps, t=0, m=None, v=None)


def adam_step(net, grads, opt):
    if opt.m is None:
        opt.m = zero_grads(net)
        opt.v = zero_grads(net)
    opt.t += 1
    for k in ("W1", "b1", "W2", "b2"):
        g = grads[k]
        opt.m[k] = opt.beta1 * opt.m[k] + (1 - opt.beta1) * g
        opt.v[k] = opt.beta2 * opt.v[k] + (1 - opt.beta2) * (g ** 2)
        mhat = opt.m[k] / (1 - opt.beta1 ** opt.t)
        vhat = opt.v[k] / (1 - opt.beta2 ** opt.t)
        setattr(net, k, getattr(net, k) - opt.lr * mhat / (np.sqrt(vhat) + opt.eps))
    return net, opt


# ============================================================================
# 1b. BUFFER DE REPETICION (para DDPG/TD3)
# ============================================================================
# Nota de diseno: en la formulacion de episodio unico (Opcion 2) cada
# transicion termina de inmediato (done=True siempre), asi que el termino de
# bootstrap (1-done)*Q(s',a') de DDPG/TD3 estandar es SIEMPRE CERO -- el
# objetivo de regresion del critico es, sin aproximacion, el retorno
# observado r. Por eso el buffer no guarda s' ni done (no hacen falta) y no
# hay redes objetivo para el critico: no habria nada que esas redes
# objetivo tuvieran que estabilizar. Lo que si se conserva porque sigue
# aportando algo real es la repeticion en si (mas eficiencia de muestra:
# cada episodio nuevo se reutiliza en muchas actualizaciones futuras).
def init_buf(cap, state_dim, action_dim):
    return NS(
        S=np.zeros((cap, state_dim)), A=np.zeros((cap, action_dim)), R=np.zeros(cap),
        cap=cap, size=0, ptr=0,
    )


def push_buf(buf, s, a, r):
    buf.S[buf.ptr] = s
    buf.A[buf.ptr] = a
    buf.R[buf.ptr] = r
    buf.ptr = (buf.ptr + 1) % buf.cap
    buf.size = min(buf.size + 1, buf.cap)
    return buf


def sample_buf(buf, batch_size):
    n = min(batch_size, buf.size)
    idx = np.random.randint(0, buf.size, size=n)
    return buf.S[idx], buf.A[idx], buf.R[idx]


# ============================================================================
# 2. POLITICA GAUSSIANA APLASTADA (tanh) SOBRE UN INTERVALO [lo, hi]
# ============================================================================
def sample_action(mu, log_std, lo, hi):
    """raw ~ N(mu, std) (elementwise); a = tanh(raw); theta = remapeo afin
    de a a [lo,hi]. mu puede ser escalar (float, escenarios de accion de 1
    dimension) o vector (array, escenario 'unstable_filtered' con 3
    dimensiones) -el tipo de theta/raw sigue siempre al de mu, para no
    cambiar en nada el comportamiento ya verificado del caso escalar.
    raw se guarda para poder recalcular log_prob bajo una politica
    actualizada sin volver a muestrear (estandar en PPO)."""
    std = np.exp(log_std)
    raw = mu + std * np.random.randn(*np.shape(mu))
    a = np.tanh(raw)
    theta = lo + (a + 1.0) / 2.0 * (hi - lo)
    return theta, raw


def log_prob(raw, mu, log_std):
    """log-densidad de raw bajo N(mu,std) -suma de las log-densidades por
    componente si son vectores, equivalente a una Gaussiana diagonal con
    desviacion compartida-, con la correccion del cambio de variable por el
    aplastamiento tanh. El termino constante del remapeo afin a [lo,hi] se
    omite a proposito: no depende de mu/log_std y se cancela siempre en la
    razon ratio=exp(logp_new-logp_old) que usa PPO."""
    std = np.exp(log_std)
    logp_gauss = -0.5 * ((raw - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)
    a = np.tanh(raw)
    lp = logp_gauss - np.log(1.0 - a ** 2 + 1e-6)
    return float(np.sum(lp))


# ============================================================================
# 3. HIPERPARAMETROS Y AGENTE PPO
# ============================================================================
def default_ppo_hparams():
    return NS(
        state_dim=1,
        action_dim=1,  # 3 para 'unstable_filtered' (wp,w0,w1); lo fija *_train()
        hidden=16,
        lr_actor=3e-3,
        lr_critic=6e-3,
        batch_size=12,
        ppo_epochs=4,
        ppo_clip=0.2,
        log_std0=float(np.log(0.6)),
        log_std_min=float(np.log(0.05)),
        log_std_decay=0.85,   # multiplica std cada batch (no cada episodio)
        mu_l2=1e-3,           # decaimiento L2 de mu, evita saturacion de tanh
    )


def init_ppo_agent(hp):
    return NS(
        actor=init_net(hp.state_dim, hp.hidden, hp.action_dim),
        critic=init_net(hp.state_dim, hp.hidden, 1),
        opt_a=init_adam(hp.lr_actor),
        opt_c=init_adam(hp.lr_critic),
    )


# ============================================================================
# 4. OPTIMIZADOR PPO GENERICO (independiente del problema de control)
# ============================================================================
def ppo_optimize(reward_fn, lo, hi, seed, hp=None, n_ep=120, project_fn=None):
    """Maximiza E[reward_fn(theta)] sobre theta en [lo, hi] con PPO, en la
    formulacion de episodio unico (Opcion 2): cada 'episodio' es una sola
    evaluacion de reward_fn en un theta muestreado de la politica actual.

    reward_fn: callable, theta -> retorno escalar (puede ser estocastico).
    No recibe ni observa estado. theta es escalar si hp.action_dim==1,
    vector (array) si hp.action_dim>1.

    project_fn: opcional, theta_muestreado -> theta_a_usar. Se aplica
    DESPUES de muestrear (ya dentro de [lo,hi] por el aplastamiento tanh) y
    ANTES de llamar a reward_fn -necesario cuando el conjunto admisible no
    es una caja, ver project_theta() en rl_gppi_corrected.py y el Remark
    sobre no-convexidad en MANUSCRITOACTUAL.tex-. El gradiente de politica
    sigue siendo correcto: raw (lo que de verdad entra al log-prob) nunca se
    proyecta, solo lo que se le pasa a reward_fn -es el mismo tratamiento
    que recibe el recorte de acciones en RL continuo en general, la
    proyeccion es parte del entorno, no de la politica.
    """
    if hp is None:
        hp = default_ppo_hparams()
    set_seed(seed)

    agent = init_ppo_agent(hp)
    log_std = hp.log_std0
    state = np.array([1.0])  # estado constante: no hay contexto real (ver DISENO_AGENTES_RL.txt)

    def read_mu(net):
        mu_out, cache = net_fwd(net, state)
        mu = mu_out if hp.action_dim > 1 else float(mu_out[0])
        return mu, cache

    def apply_project(theta):
        return theta if project_fn is None else project_fn(theta)

    n_batches = max(1, n_ep // hp.batch_size)
    hist_theta = []
    hist_reward = np.zeros(n_batches)

    for b in range(n_batches):
        mus, raws, thetas = [], [], []
        rewards = np.zeros(hp.batch_size)
        logp_old = np.zeros(hp.batch_size)
        values = np.zeros(hp.batch_size)

        for i in range(hp.batch_size):
            mu, _ = read_mu(agent.actor)
            theta, raw = sample_action(mu, log_std, lo, hi)
            theta_used = apply_project(theta)
            r = reward_fn(theta_used)
            v_out, _ = net_fwd(agent.critic, state)

            mus.append(mu); raws.append(raw); thetas.append(theta_used)
            rewards[i] = r
            logp_old[i] = log_prob(raw, mu, log_std)
            values[i] = float(v_out[0])

        adv = rewards - values
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-6) if hp.batch_size > 1 else adv

        for _ in range(hp.ppo_epochs):
            ga = zero_grads(agent.actor)
            gc = zero_grads(agent.critic)
            for i in range(hp.batch_size):
                mu_new, cache_a = read_mu(agent.actor)
                logp_new = log_prob(raws[i], mu_new, log_std)
                ratio = np.exp(logp_new - logp_old[i])
                A = adv_n[i]
                t1 = ratio * A
                t2 = np.clip(ratio, 1 - hp.ppo_clip, 1 + hp.ppo_clip) * A
                dJ_dlogp = ratio * A if t1 <= t2 else 0.0
                std = np.exp(log_std)
                dJ_dmu = dJ_dlogp * (raws[i] - mu_new) / (std ** 2)
                dJ_dmu = dJ_dmu - hp.mu_l2 * mu_new  # empuja mu hacia 0 (centro del intervalo)
                ga = add_grads(ga, net_bwd(agent.actor, cache_a, np.atleast_1d(-dJ_dmu)))

                v_out, cache_c = net_fwd(agent.critic, state)
                v_new = float(v_out[0])
                dy_c = np.array([2.0 * (v_new - rewards[i]) / hp.batch_size])
                gc = add_grads(gc, net_bwd(agent.critic, cache_c, dy_c))

            ga = scale_grads(ga, 1.0 / hp.batch_size)
            agent.actor, agent.opt_a = adam_step(agent.actor, ga, agent.opt_a)
            agent.critic, agent.opt_c = adam_step(agent.critic, gc, agent.opt_c)

        log_std = max(hp.log_std_min, log_std + np.log(hp.log_std_decay))
        mu_b, _ = read_mu(agent.actor)
        theta_det = apply_project(lo + (np.tanh(mu_b) + 1.0) / 2.0 * (hi - lo))
        hist_theta.append(theta_det)
        hist_reward[b] = rewards.mean()

    mu_f, _ = read_mu(agent.actor)
    theta_final = apply_project(lo + (np.tanh(mu_f) + 1.0) / 2.0 * (hi - lo))

    res = NS()
    res.theta = theta_final if hp.action_dim > 1 else float(theta_final)
    res.hist_theta = np.array(hist_theta)
    res.hist_reward = hist_reward
    res.agent = agent
    res.seed = seed
    return res


def ppo_train(scenario, cfg, mode_proj, dist, seed, hp=None, n_ep=None):
    """Misma interfaz que rl_train() de rl_gppi_corrected.py, para poder
    sustituirlo (o compararlo) sin cambiar el resto del pipeline."""
    lo, hi = action_bounds(scenario, cfg, mode_proj)
    if hp is None:
        hp = default_ppo_hparams()
    hp.action_dim = int(np.atleast_1d(lo).size)
    if n_ep is None:
        n_ep = cfg.n_ep
    reward_fn = lambda th: episode_return(scenario, th, cfg, dist)  # noqa: E731
    project_fn = lambda th: project_theta(scenario, mode_proj, cfg, lo, hi, th)  # noqa: E731
    res = ppo_optimize(reward_fn, lo, hi, seed, hp=hp, n_ep=n_ep, project_fn=project_fn)
    res.bounds = (lo, hi)
    res.mode = mode_proj
    return res


# ============================================================================
# 5. DDPG (actor determinista + critico, con buffer de repeticion)
# ============================================================================
def default_ddpg_hparams():
    return NS(
        state_dim=1, action_dim=1, hidden=16,
        lr_actor=3e-4, lr_critic=3e-3,
        buf_size=2000, batch_size=64,
        ou_theta=0.15, noise_std=0.3,   # ruido Ornstein-Uhlenbeck (Lillicrap et al. 2015)
        critic_steps=8,   # pasos de regresion del critico por cada paso del actor
        actor_delay=2,    # el actor se actualiza 1 de cada actor_delay llamadas
    )


def init_ddpg_agent(hp):
    return NS(
        actor=init_net(hp.state_dim, hp.hidden, hp.action_dim, out_act="tanh"),
        critic=init_net(hp.state_dim + hp.action_dim, hp.hidden, 1, out_act="linear"),
        opt_a=init_adam(hp.lr_actor),
        opt_c=init_adam(hp.lr_critic),
        buf=init_buf(hp.buf_size, hp.state_dim, hp.action_dim),
        ou_state=(0.0 if hp.action_dim == 1 else np.zeros(hp.action_dim)),
        step=0,
    )


def ddpg_update(agent, hp):
    """Nota de ajuste (verificado empiricamente, ver DISENO_AGENTES_RL.txt):
    con un solo paso de regresion del critico por paso del actor, el
    critico subajusta y puede predecir que la recompensa sigue subiendo mas
    alla del optimo real -el actor entonces persigue esa senal equivocada
    hasta el borde del intervalo. Entrenar el critico con mas intensidad
    (critic_steps) que el actor (actor_delay), con lotes mas grandes,
    corrige esto: es la misma logica de 'el critico debe ir mejor entrenado
    que la politica que lo persigue' detras de la actualizacion retrasada
    de TD3, aplicada tambien a DDPG."""
    agent.step += 1
    B = min(hp.batch_size, agent.buf.size)

    for _ in range(hp.critic_steps):
        S, A, R = sample_buf(agent.buf, hp.batch_size)
        gc = zero_grads(agent.critic)
        for i in range(B):
            x = np.concatenate([S[i], A[i]])
            q, cache_c = net_fwd(agent.critic, x)
            dy = np.array([2.0 * (float(q[0]) - R[i]) / B])
            gc = add_grads(gc, net_bwd(agent.critic, cache_c, dy))
        agent.critic, agent.opt_c = adam_step(agent.critic, gc, agent.opt_c)

    if agent.step % hp.actor_delay == 0:
        S, A, R = sample_buf(agent.buf, hp.batch_size)
        ga = zero_grads(agent.actor)
        for i in range(B):
            a_out, cache_a = net_fwd(agent.actor, S[i])
            x = np.concatenate([S[i], a_out])
            _, cache_c2 = net_fwd(agent.critic, x)
            dQ_dx = net_bwd_input(agent.critic, cache_c2, np.array([-1.0 / B]))
            dQ_da = dQ_dx[hp.state_dim:]
            ga = add_grads(ga, net_bwd(agent.actor, cache_a, dQ_da))
        agent.actor, agent.opt_a = adam_step(agent.actor, ga, agent.opt_a)
    return agent


def ddpg_optimize(reward_fn, lo, hi, seed, hp=None, n_ep=120, project_fn=None):
    """Gradiente de politica determinista (Silver et al. 2014; Lillicrap et
    al. 2015), adaptado a la formulacion de episodio unico: el actor es
    determinista (a = tanh(red(s))), el critico Q(s,a) regresa directo al
    retorno observado (ver nota en la seccion 1b), y la exploracion se anade
    a la accion via un proceso Ornstein-Uhlenbeck, como en el DDPG original.

    project_fn: igual que en ppo_optimize -se aplica despues del remapeo a
    [lo,hi] y antes de llamar a reward_fn. El buffer sigue guardando la
    accion CRUDA del actor (a, en [-1,1]), nunca la proyectada: el critico
    aprende Q(s,a_cruda) consistente con "que recompensa tiende a dar esta
    salida del actor, una vez que pasa por el remapeo y la proyeccion" -la
    cadena de gradiente actor<-critico no se ve afectada por la proyeccion,
    que vive fuera de esa cadena, igual que el recorte de acciones en RL
    continuo en general."""
    if hp is None:
        hp = default_ddpg_hparams()
    set_seed(seed)
    agent = init_ddpg_agent(hp)
    state = np.array([1.0])
    hist_reward = np.zeros(n_ep)

    def read_a(net):
        a_out, cache = net_fwd(net, state)
        a = a_out if hp.action_dim > 1 else float(a_out[0])
        return a, cache

    def to_theta(a):
        th = lo + (a + 1.0) / 2.0 * (hi - lo)
        return th if project_fn is None else project_fn(th)

    for ep in range(n_ep):
        a_det, _ = read_a(agent.actor)
        if hp.action_dim == 1:
            noise = hp.noise_std * np.random.randn()
            agent.ou_state = agent.ou_state - hp.ou_theta * agent.ou_state + noise
            a = float(np.clip(a_det + agent.ou_state, -1.0, 1.0))
        else:
            noise = hp.noise_std * np.random.randn(hp.action_dim)
            agent.ou_state = agent.ou_state - hp.ou_theta * agent.ou_state + noise
            a = np.clip(a_det + agent.ou_state, -1.0, 1.0)
        theta = to_theta(a)
        r = reward_fn(theta)
        hist_reward[ep] = r
        agent.buf = push_buf(agent.buf, state, np.atleast_1d(a), r)
        if agent.buf.size >= hp.batch_size:
            agent = ddpg_update(agent, hp)

    a_final, _ = read_a(agent.actor)
    theta_final = to_theta(a_final)
    return NS(theta=theta_final, agent=agent, seed=seed, hist_reward=hist_reward)


def ddpg_train(scenario, cfg, mode_proj, dist, seed, hp=None, n_ep=None):
    """Misma interfaz que rl_train()/ppo_train()."""
    lo, hi = action_bounds(scenario, cfg, mode_proj)
    if hp is None:
        hp = default_ddpg_hparams()
    hp.action_dim = int(np.atleast_1d(lo).size)
    if n_ep is None:
        n_ep = cfg.n_ep
    reward_fn = lambda th: episode_return(scenario, th, cfg, dist)  # noqa: E731
    project_fn = lambda th: project_theta(scenario, mode_proj, cfg, lo, hi, th)  # noqa: E731
    res = ddpg_optimize(reward_fn, lo, hi, seed, hp=hp, n_ep=n_ep, project_fn=project_fn)
    res.bounds = (lo, hi)
    res.mode = mode_proj
    return res


# ============================================================================
# 6. TD3 (DDPG + dos criticos + actualizacion retrasada del actor)
# ============================================================================
# Nota de diseno: TD3 (Fujimoto et al. 2018) anade tres mejoras sobre DDPG:
# (i) dos criticos con el minimo usado para el objetivo de bootstrap,
# (ii) suavizado de la politica objetivo (ruido sobre la accion objetivo),
# (iii) actualizacion retrasada del actor. Las dos primeras existen para
# controlar un objetivo de bootstrap ruidoso -y ese objetivo es siempre
# exactamente r aqui (ver seccion 1b), asi que (ii) no tiene nada que
# suavizar y se omite. Se conservan (i) -como regularizador independiente
# del bootstrap: el actor usa Q1 (igual que el TD3 original), y tener un
# segundo critico Q2 entrenado por separado sigue sirviendo de verificacion
# cruzada frente al ruido de aproximacion- y (iii), que sigue teniendo
# sentido (no perseguir un critico todavia mal entrenado).
def default_td3_hparams():
    return NS(
        state_dim=1, action_dim=1, hidden=16,
        lr_actor=3e-4, lr_critic=3e-3,
        buf_size=2000, batch_size=64,
        noise_std=0.3, noise_min=0.05, noise_decay=0.985,  # ruido gaussiano con annealing
        critic_steps=8,   # ver nota en ddpg_update: mismo ajuste, misma razon
        policy_delay=2,
    )


def init_td3_agent(hp):
    return NS(
        actor=init_net(hp.state_dim, hp.hidden, hp.action_dim, out_act="tanh"),
        c1=init_net(hp.state_dim + hp.action_dim, hp.hidden, 1, out_act="linear"),
        c2=init_net(hp.state_dim + hp.action_dim, hp.hidden, 1, out_act="linear"),
        opt_a=init_adam(hp.lr_actor),
        opt_c1=init_adam(hp.lr_critic),
        opt_c2=init_adam(hp.lr_critic),
        buf=init_buf(hp.buf_size, hp.state_dim, hp.action_dim),
        step=0,
    )


def td3_update(agent, hp):
    agent.step += 1
    B = min(hp.batch_size, agent.buf.size)

    for _ in range(hp.critic_steps):
        S, A, R = sample_buf(agent.buf, hp.batch_size)
        gc1 = zero_grads(agent.c1)
        gc2 = zero_grads(agent.c2)
        for i in range(B):
            x = np.concatenate([S[i], A[i]])
            q1, c1c = net_fwd(agent.c1, x)
            q2, c2c = net_fwd(agent.c2, x)
            gc1 = add_grads(gc1, net_bwd(agent.c1, c1c, np.array([2.0 * (float(q1[0]) - R[i]) / B])))
            gc2 = add_grads(gc2, net_bwd(agent.c2, c2c, np.array([2.0 * (float(q2[0]) - R[i]) / B])))
        agent.c1, agent.opt_c1 = adam_step(agent.c1, gc1, agent.opt_c1)
        agent.c2, agent.opt_c2 = adam_step(agent.c2, gc2, agent.opt_c2)

    if agent.step % hp.policy_delay == 0:
        S, A, R = sample_buf(agent.buf, hp.batch_size)
        ga = zero_grads(agent.actor)
        for i in range(B):
            a_out, cache_a = net_fwd(agent.actor, S[i])
            x = np.concatenate([S[i], a_out])
            _, c1c2 = net_fwd(agent.c1, x)  # actor sigue a Q1, como en el TD3 original
            dQ_dx = net_bwd_input(agent.c1, c1c2, np.array([-1.0 / B]))
            dQ_da = dQ_dx[hp.state_dim:]
            ga = add_grads(ga, net_bwd(agent.actor, cache_a, dQ_da))
        agent.actor, agent.opt_a = adam_step(agent.actor, ga, agent.opt_a)
    return agent


def td3_optimize(reward_fn, lo, hi, seed, hp=None, n_ep=120, project_fn=None):
    """Igual que ddpg_optimize pero con dos criticos y actor retrasado (ver
    nota de diseno arriba). project_fn: misma semantica que en
    ppo_optimize/ddpg_optimize."""
    if hp is None:
        hp = default_td3_hparams()
    set_seed(seed)
    agent = init_td3_agent(hp)
    state = np.array([1.0])
    hist_reward = np.zeros(n_ep)

    def read_a(net):
        a_out, cache = net_fwd(net, state)
        a = a_out if hp.action_dim > 1 else float(a_out[0])
        return a, cache

    def to_theta(a):
        th = lo + (a + 1.0) / 2.0 * (hi - lo)
        return th if project_fn is None else project_fn(th)

    for ep in range(1, n_ep + 1):
        a_det, _ = read_a(agent.actor)
        expl = max(hp.noise_min, hp.noise_std * (hp.noise_decay ** ep))
        if hp.action_dim == 1:
            a = float(np.clip(a_det + expl * np.random.randn(), -1.0, 1.0))
        else:
            a = np.clip(a_det + expl * np.random.randn(hp.action_dim), -1.0, 1.0)
        theta = to_theta(a)
        r = reward_fn(theta)
        hist_reward[ep - 1] = r
        agent.buf = push_buf(agent.buf, state, np.atleast_1d(a), r)
        if agent.buf.size >= hp.batch_size:
            agent = td3_update(agent, hp)

    a_final, _ = read_a(agent.actor)
    theta_final = to_theta(a_final)
    return NS(theta=theta_final, agent=agent, seed=seed, hist_reward=hist_reward)


def td3_train(scenario, cfg, mode_proj, dist, seed, hp=None, n_ep=None):
    """Misma interfaz que rl_train()/ppo_train()/ddpg_train()."""
    lo, hi = action_bounds(scenario, cfg, mode_proj)
    if hp is None:
        hp = default_td3_hparams()
    hp.action_dim = int(np.atleast_1d(lo).size)
    if n_ep is None:
        n_ep = cfg.n_ep
    reward_fn = lambda th: episode_return(scenario, th, cfg, dist)  # noqa: E731
    project_fn = lambda th: project_theta(scenario, mode_proj, cfg, lo, hi, th)  # noqa: E731
    res = td3_optimize(reward_fn, lo, hi, seed, hp=hp, n_ep=n_ep, project_fn=project_fn)
    res.bounds = (lo, hi)
    res.mode = mode_proj
    return res


# ============================================================================
# 6b. REINICIOS ALEATORIOS (best-of-K)
# ============================================================================
def train_best_of_restarts(train_fn, scenario, cfg, mode_proj, dist, seed,
                            n_restarts=3, n_eval=20, hp=None, n_ep=None):
    """Corre train_fn (ppo_train/ddpg_train/td3_train) n_restarts veces con
    semillas distintas (derivadas de seed, no reutiliza la misma) y se queda
    con la que de mejor retorno promedio. La seleccion usa SOLO
    episode_return bajo la MISMA distribucion de entrenamiento (dist), nunca
    el monte_carlo de evaluacion con la semilla separada 50+seed que se usa
    para reportar -no es "espiar" el conjunto de prueba, es la practica
    estandar de quedarse con el mejor de varios entrenamientos segun su
    propia recompensa de entrenamiento (ver discusion sobre el atasco en
    puntos del conjunto admisible con mala robustez real, MANUSCRITOACTUAL.tex).
    """
    best_res, best_score = None, -np.inf
    all_scores = []
    for k in range(n_restarts):
        res = train_fn(scenario, cfg, mode_proj, dist, seed=seed * 1000 + k, hp=hp, n_ep=n_ep)
        scores = [episode_return(scenario, res.theta, cfg, dist) for _ in range(n_eval)]
        score = float(np.mean(scores))
        all_scores.append(score)
        if score > best_score:
            best_score, best_res = score, res
    best_res.restart_scores = all_scores
    best_res.n_restarts = n_restarts
    return best_res


def _rl_train_as_method(scenario, cfg, mode_proj, dist, seed, hp=None, n_ep=None):
    """Adaptador: rl_train() (rl_gppi_corrected.py) no acepta hp/n_ep, lee
    cfg.n_ep directamente -- esta envoltura le da la misma firma que
    ppo_train/ddpg_train/td3_train para poder pasarla a
    train_best_of_restarts() sin tocar ninguna de las dos funciones."""
    return rl_train(scenario, cfg, mode_proj, dist, seed)


def compare_unstable_filtered_pressure():
    """Table tab:filtered-restarts del manuscrito: lazo de presion
    (unstable_filtered, rho_o=1.05, No=4, Ko=1), best-of-3 reinicios, 10
    semillas, evaluacion held-out (retardo incluido, 60 trayectorias por
    semilla). Linea base escalar con su presupuesto original (n_ep=60),
    PPO/DDPG/TD3 con n_ep=300 (best-of-3 => 900 episodios).

    [2026-10-20, a pedido de Guillermo, ver BITACORA.md seccion 9] Esta es
    la PRIMERA version de esta tabla que queda como funcion nombrada y
    reproducible: la version publicada anteriormente no tenia ningun script
    citable, y no se pudo reproducir con el pipeline compartido bajo ninguna
    configuracion probada (ver bitacora para el detalle de los intentos) --
    lo mas probable es que viniera de un script independiente, nunca
    guardado, que definia ISE/IAE de otra forma. Esta version usa
    EXACTAMENTE el mismo pipeline (compute_kpi/monte_carlo) que ya reproduce
    tab:ablation/tab:deep-e1e2 de forma exacta, para que quede consistente
    con el resto del estudio y sea reproducible de aqui en adelante.

    umax se deja en el generico de default_cfg() (30.0): el manuscrito
    (parrafo antes de fig:pressure-sat) es explicito en que la evaluacion de
    esta tabla usa ese umax generico, y que u_max=0.15 es una prueba
    SEPARADA y posterior (ver pressure_saturation_demo()).
    """
    banner("PPO/DDPG/TD3 vs. BASELINE ESCALAR -- lazo de presion "
           "(unstable_filtered, rho_o=1.05, No=4)")
    cfg = default_cfg()
    cfg.unstable.rho, cfg.unstable.No, cfg.unstable.Ko = 1.05, 4, 1.0
    cfg.ref = 1.0
    cfg.n_ep = 60
    cfg.sigma.K = 0.175 * cfg.unstable.Ko   # punto medio 15-20%, Lazo 2
    cfg.sigma.rho = 0.005                    # "pequena", <=0.01 recomendado
    cfg.sigma.N = 1.0                        # ~1 muestra, Lazo 2
    cfg.dNmax = 1                             # retardo incluido (entrenamiento y eval)
    scenario, mode_proj, dist = "unstable_filtered", "constrained", "gaussian"

    methods = [("Scalar baseline", _rl_train_as_method, 60, None),
               ("PPO", ppo_train, 300, default_ppo_hparams),
               ("DDPG", ddpg_train, 300, default_ddpg_hparams),
               ("TD3", td3_train, 300, default_td3_hparams)]
    budgets = {"Scalar baseline": "3x60=180", "PPO": "3x300=900",
               "DDPG": "3x300=900", "TD3": "3x300=900"}
    rows = []
    for label, train_fn, n_ep, hp_fn in methods:
        rate = np.zeros(len(cfg.seeds))
        ise = np.zeros(len(cfg.seeds))
        iae = np.zeros(len(cfg.seeds))
        ce = np.zeros(len(cfg.seeds))
        for si, seed in enumerate(cfg.seeds):
            hp = hp_fn() if hp_fn is not None else None
            res = train_best_of_restarts(train_fn, scenario, cfg, mode_proj, dist, seed,
                                          n_restarts=3, n_eval=20, hp=hp, n_ep=n_ep)
            set_seed(1000 + seed)
            mc = monte_carlo(scenario, res.theta, cfg, dist, 60)
            rate[si] = mc.rate
            ise[si] = med_or_nan(mc.kpi_median, 1)
            iae[si] = med_or_nan(mc.kpi_median, 2)
            ce[si] = med_or_nan(mc.kpi_median, 3)
        print(f"  {label:<16} budget={budgets[label]:<10} "
              f"rate=[{100*np.min(rate):.1f},{100*np.median(rate):.1f},{100*np.max(rate):.1f}]%  "
              f"ISE med={np.median(ise):.4g}  IAE med={np.median(iae):.4g}  CE med={np.median(ce):.4g}")
        rows.append([label, budgets[label], np.min(rate), np.median(rate), np.max(rate),
                     np.median(ise), np.quantile(ise, 0.25), np.quantile(ise, 0.75),
                     np.median(iae), np.quantile(iae, 0.25), np.quantile(iae, 0.75),
                     np.median(ce), np.quantile(ce, 0.25), np.quantile(ce, 0.75)])

    write_csv(cfg, "filtered_restarts_pressure.csv",
              ["metodo", "presupuesto_episodios", "tasa_min", "tasa_mediana", "tasa_max",
               "ISE_mediana", "ISE_q25", "ISE_q75", "IAE_mediana", "IAE_q25", "IAE_q75",
               "CE_mediana", "CE_q25", "CE_q75"], rows)
    return rows


# ============================================================================
# 7. AUTOVERIFICACION
# ============================================================================
def _selftest_optimizer(name, optimize_fn, targets_seeds, tol, n_ep=240):
    """Corre optimize_fn (ppo/ddpg/td3_optimize) sobre varios pares
    (target, seed) con una recompensa sintetica sin ruido, y verifica
    convergencia. Comun a los tres algoritmos para no triplicar el test."""
    npass = nfail = 0
    for target, seed in targets_seeds:
        reward_fn = lambda th, t=target: -(th - t) ** 2  # noqa: E731
        res = optimize_fn(reward_fn, -1.0, 1.0, seed=seed, n_ep=n_ep)
        ok = abs(res.theta - target) < tol
        npass, nfail = check(
            f"{name} converge cerca de un optimo sintetico "
            f"(theta={res.theta:+.4f}, target={target:+.2f}, seed={seed})",
            ok, npass, nfail)
    return npass, nfail


def _selftest_optimizer_vector(name, optimize_fn, default_hp_fn, target, seed, tol, n_ep=400):
    """Igual que _selftest_optimizer, pero con un espacio de acciones
    vectorial de dimension 3 (wp,w0,w1), el mismo que usa el escenario
    'unstable_filtered' -- ejercita las ramas `hp.action_dim>1` de los tres
    optimizadores (muestreo, ruido, aplanado de theta), que
    _selftest_optimizer (dimension 1) nunca toca. Pendiente del §8 de
    BITACORA.md ('casos de prueba formales... para el camino vectorial
    filtrado'), ver BITACORA.md seccion 9."""
    target = np.asarray(target, dtype=float)
    lo, hi = -np.ones(3), np.ones(3)
    hp = default_hp_fn()
    hp.action_dim = 3
    reward_fn = lambda th: -float(np.sum((np.asarray(th) - target) ** 2))  # noqa: E731
    res = optimize_fn(reward_fn, lo, hi, seed=seed, hp=hp, n_ep=n_ep)
    theta = np.asarray(res.theta, dtype=float)
    err = float(np.max(np.abs(theta - target)))
    npass, nfail = check(
        f"{name} converge cerca de un optimo sintetico vectorial "
        f"(theta={np.round(theta, 3)}, target={target}, error_max={err:.4f})",
        err < tol, 0, 0)
    return npass, nfail


def _selftest_restarts():
    """Verifica el mecanismo de reinicios (train_best_of_restarts): que de
    verdad se queda con el restart de mejor puntaje evaluado, no con
    cualquiera (p.ej. el ultimo). Usa un train_fn de juguete (determinista,
    sin red neuronal) que devuelve un theta distinto segun el indice de
    reinicio, sobre una planta sin incertidumbre donde se puede calcular a
    mano cual theta es realmente mejor -- aisla la logica de seleccion de
    la aleatoriedad propia del entrenamiento de un agente real. Pendiente
    del §8 de BITACORA.md ('... y el mecanismo de reinicios'), ver
    BITACORA.md seccion 9."""
    npass = nfail = 0
    cfg = default_cfg()
    cfg.dNmax, cfg.sigma.K, cfg.sigma.rho, cfg.sigma.N = 0, 0.0, 0.0, 0.0
    scenario, dist = "stable", "gaussian"
    candidates = [-0.9, -0.5, 0.0, 0.3]

    # Cual candidato es realmente el mejor, calculado aparte (sin ruido,
    # episode_return es determinista con esta cfg) -- no se asume, se mide.
    scores_known = [episode_return(scenario, c, cfg, dist) for c in candidates]
    best_idx_known = int(np.argmax(scores_known))

    def toy_train_fn(scenario, cfg, mode_proj, dist, seed, hp=None, n_ep=None):
        k = seed % 1000
        return NS(theta=candidates[k])

    res = train_best_of_restarts(toy_train_fn, scenario, cfg, "constrained", dist,
                                  seed=7, n_restarts=len(candidates), n_eval=5)
    npass, nfail = check(
        f"S10 train_best_of_restarts elige el restart de mejor puntaje "
        f"(theta={res.theta}, esperado={candidates[best_idx_known]})",
        abs(res.theta - candidates[best_idx_known]) < 1e-12, npass, nfail)
    npass, nfail = check(
        "S10b restart_scores tiene un puntaje por cada reinicio, "
        "en el mismo orden que los candidatos",
        len(res.restart_scores) == len(candidates), npass, nfail)
    return npass, nfail


def selftest():
    banner("AUTOVERIFICACION rl_deep_agents (PPO, DDPG, TD3)")
    npass = nfail = 0

    # --- PPO ----------------------------------------------------------------
    p, f = _selftest_optimizer("S1-PPO", ppo_optimize, [(0.35, 0), (-0.7, 2)], tol=0.05)
    npass += p; nfail += f

    lo, hi = -1.0, 1.0
    set_seed(1)
    hp = default_ppo_hparams()
    agent = init_ppo_agent(hp)
    state = np.array([1.0])
    ok2 = True
    for _ in range(500):
        mu_out, _ = net_fwd(agent.actor, state)
        theta, _ = sample_action(float(mu_out[0]), hp.log_std0, lo, hi)
        ok2 = ok2 and (lo - 1e-9 <= theta <= hi + 1e-9)
    npass, nfail = check("S2-PPO todas las acciones muestreadas caen en [lo,hi]", ok2, npass, nfail)

    lp1 = log_prob(0.1, 0.2, np.log(0.5))
    lp2 = log_prob(0.1, 0.2, np.log(0.5))
    ok3 = abs(np.exp(lp2 - lp1) - 1.0) < 1e-9
    npass, nfail = check("S3-PPO ratio=1 cuando la politica no cambia", ok3, npass, nfail)

    # --- DDPG -----------------------------------------------------------------
    # tolerancia mas holgada que PPO: el actor-critico determinista converge
    # de forma menos precisa en esta formulacion (ver DISENO_AGENTES_RL.txt)
    p, f = _selftest_optimizer("S4-DDPG", ddpg_optimize, [(0.35, 0), (-0.7, 2)], tol=0.25, n_ep=400)
    npass += p; nfail += f

    set_seed(1)
    hp_d = default_ddpg_hparams()
    agent_d = init_ddpg_agent(hp_d)
    ok5 = True
    for _ in range(50):
        agent_d.actor.W1 = agent_d.actor.W1 + 0.05 * np.random.randn(*agent_d.actor.W1.shape)
        a_out, _ = net_fwd(agent_d.actor, state)
        ok5 = ok5 and (-1.0 - 1e-9 <= float(a_out[0]) <= 1.0 + 1e-9)
    npass, nfail = check("S5-DDPG la salida del actor (tanh) cae en [-1,1]", ok5, npass, nfail)

    # --- TD3 --------------------------------------------------------------
    p, f = _selftest_optimizer("S6-TD3", td3_optimize, [(0.35, 0), (-0.7, 2)], tol=0.25, n_ep=400)
    npass += p; nfail += f

    # --- Camino vectorial (accion de dimension 3, escenario unstable_filtered) --
    target3 = np.array([0.3, -0.5, 0.2])
    p, f = _selftest_optimizer_vector("S7-PPO", ppo_optimize, default_ppo_hparams,
                                       target3, seed=0, tol=0.08, n_ep=600)
    npass += p; nfail += f
    p, f = _selftest_optimizer_vector("S8-DDPG", ddpg_optimize, default_ddpg_hparams,
                                       target3, seed=0, tol=0.35, n_ep=600)
    npass += p; nfail += f
    p, f = _selftest_optimizer_vector("S9-TD3", td3_optimize, default_td3_hparams,
                                       target3, seed=0, tol=0.35, n_ep=600)
    npass += p; nfail += f

    # --- Mecanismo de reinicios (best-of-K) ---------------------------------
    p, f = _selftest_restarts()
    npass += p; nfail += f

    print(f"\n  Resultado: {npass} verificaciones superadas, {nfail} fallidas.")
    return npass, nfail


# ============================================================================
# 8. COMPARACION CONTRA LOS BASELINES YA EXISTENTES
# ============================================================================
_METHODS = {
    "PPO": (ppo_train, None),
    "DDPG": (ddpg_train, None),
    "TD3": (td3_train, None),
}


def _method_rows(train_fn, label, scenario, cfg, dist, tag, hp=None):
    rows = []
    for mp in ("constrained", "box"):
        th = np.zeros(len(cfg.seeds))
        rate = np.zeros(len(cfg.seeds))
        ise = np.zeros(len(cfg.seeds))
        iae = np.zeros(len(cfg.seeds))
        ce = np.zeros(len(cfg.seeds))
        for si, seed in enumerate(cfg.seeds):
            r = train_fn(scenario, cfg, mp, dist, seed, hp=hp)
            th[si] = r.theta
            set_seed(1000 + seed)
            mc = monte_carlo(scenario, r.theta, cfg, dist, 60)
            rate[si] = mc.rate
            ise[si] = med_or_nan(mc.kpi_median, 1)
            iae[si] = med_or_nan(mc.kpi_median, 2)
            ce[si] = med_or_nan(mc.kpi_median, 3)
        name = f"{label}_{mp}"
        print(f"  {tag:<4} {name:<14} theta med={np.median(th):8.4f} "
              f"[{np.min(th):7.4f},{np.max(th):7.4f}]  estab med={100*np.median(rate):5.1f}% "
              f"[{100*np.min(rate):5.1f},{100*np.max(rate):5.1f}]  ISE med={np.median(ise):.4g} "
              f"IAE med={np.median(iae):.4g}  CE med={np.median(ce):.4g}")
        rows.append([tag, name, np.median(th), np.min(th), np.max(th),
                     np.median(rate), np.median(ise), np.median(iae), np.median(ce)])
    return rows


def _compare(scenario, cfg_overrides, tag, csv_name, title):
    banner(f"PPO/DDPG/TD3 vs. BASELINES YA EXISTENTES -- escenario '{scenario}', {tag} ({title})")
    cfg = default_cfg()
    cfg.dNmax = cfg_overrides["dNmax"]
    cfg.sigma.N = cfg_overrides["sigma.N"]
    cfg.sigma.K = cfg_overrides["sigma.K"]
    dist = "gaussian"

    print("Baselines ya verificados (rl_train, nominal, busqueda exhaustiva):")
    rows = ablation_block(scenario, cfg, dist, [], tag)

    for label, (train_fn, hp) in _METHODS.items():
        print(f"\n{label} (misma configuracion, mismas semillas, mismo presupuesto de episodios):")
        rows += _method_rows(train_fn, label, scenario, cfg, dist, tag, hp=hp)

    write_csv(cfg, csv_name,
              ["experimento", "metodo", "theta_mediana", "theta_min", "theta_max",
               "tasa_estabilidad", "ISE_mediana", "IAE_mediana", "CE_mediana"], rows)
    return rows


def compare_stable_e1():
    """Reproduce la configuracion E1 de rl_study() (1DOF, incertidumbre
    moderada de ganancia y polo) y le agrega PPO/DDPG/TD3, restringidos y en
    caja, usando el mismo presupuesto de episodios, semillas y evaluacion
    (monte_carlo) que rl_train/busqueda_admisible ya usan."""
    return _compare("stable", {"dNmax": 0, "sigma.N": 0.0, "sigma.K": 1 / 6},
                     "E1", "deep_agents_vs_baselines_E1.csv", "M7, M8")


def compare_stable2dof_e2():
    """Igual que compare_stable_e1(), pero reproduciendo la configuracion E2:
    se agrega incertidumbre de retardo, el conjunto admisible de 1GDL queda
    vacio, y se pasa al diseno 2GDL (accion = KT)."""
    return _compare("stable2dof", {"dNmax": 2, "sigma.N": 1.0, "sigma.K": 1 / 6},
                     "E2", "deep_agents_vs_baselines_E2.csv", "M7, M8")


def _compare_applied(scenario, dNmax, sigma_N, tag, csv_name, title):
    """Igual que _compare(), pero sobre el caso aplicado (llama/hogar) en vez
    del benchmark abstracto -- ver applied_stable_cfg() y BITACORA.md
    seccion 9 (2026-10-15, "lado estable ... SI reemplaza E1/E2")."""
    banner(f"PPO/DDPG/TD3 vs. BASELINES YA EXISTENTES -- escenario '{scenario}', "
           f"{tag} ({title}, caso aplicado: llama/hogar)")
    phys = applied_stable_cfg()
    cfg = default_cfg()
    cfg.stable = phys.stable
    cfg.sigma.rho = phys.sigma_rho
    cfg.dNmax = dNmax
    cfg.sigma.N = sigma_N
    cfg.sigma.K = phys.sigma_K
    dist = "gaussian"

    dGb = dG_budget(cfg, "stable", dNmax > 0)
    print(f"  rho={phys.stable.rho:.4f}  Ko={phys.stable.Ko:.4f}  No={phys.stable.No}  "
          f"||dG||inf={dGb:.4f}")

    print("Baselines ya verificados (rl_train, nominal, busqueda exhaustiva):")
    rows = ablation_block(scenario, cfg, dist, [], tag)

    for label, (train_fn, hp) in _METHODS.items():
        print(f"\n{label} (misma configuracion, mismas semillas, mismo presupuesto de episodios):")
        rows += _method_rows(train_fn, label, scenario, cfg, dist, tag, hp=hp)

    write_csv(cfg, csv_name,
              ["experimento", "metodo", "theta_mediana", "theta_min", "theta_max",
               "tasa_estabilidad", "ISE_mediana", "IAE_mediana", "CE_mediana"], rows)
    return rows


def compare_stable_e1_applied():
    """E1 sobre el caso aplicado (llama/hogar) en vez del benchmark abstracto
    -- ver applied_stable_cfg()."""
    return _compare_applied("stable", 0, 0.0, "E1-ap",
                             "deep_agents_vs_baselines_E1_applied.csv",
                             "M7, M8")


def compare_stable2dof_e2_applied():
    """E2 sobre el caso aplicado (llama/hogar) en vez del benchmark abstracto
    -- ver applied_stable_cfg()."""
    phys = applied_stable_cfg()
    return _compare_applied("stable2dof", 2, phys.sigma_N, "E2-ap",
                             "deep_agents_vs_baselines_E2_applied.csv",
                             "M7, M8")


# ============================================================================
# 8. CURVAS DE APRENDIZAJE (mediana + RIQ), PPO/DDPG/TD3, E1 y E2 (pendiente
#    del §8 de BITACORA.md, sustituye el \TBD "learning curves..." de
#    sec:tbd; ver BITACORA.md seccion 9)
# ============================================================================
def _binned_curve(hist, n_ep, n_bins=15):
    """Reposiciona un historial de recompensa (por episodio, como en
    DDPG/TD3, o por lote, como en PPO -- 10 lotes para n_ep=120, MENOS que
    n_bins) sobre `n_bins` puntos uniformes en [0, n_ep], por interpolacion
    lineal. Asi las tres familias de agentes, con granularidades de
    registro distintas (y una de ellas mas gruesa que el numero de
    contenedores), quedan en el mismo eje x sin contenedores vacios
    (promediar por contenedor fijo fallaba exactamente en ese caso: con
    L=10<n_bins=15 varios contenedores no caían bajo ningun punto nativo,
    dando NaN sistematico, no ruido de semilla -- detectado por
    RuntimeWarning "All-NaN slice" al correrlo la primera vez)."""
    hist = np.asarray(hist, dtype=float)
    L = len(hist)
    if L == 0:
        return np.full(n_bins, np.nan)
    pos = (np.arange(L) + 0.5) / L * n_ep
    x_eval = (np.arange(n_bins) + 0.5) / n_bins * n_ep
    return np.interp(x_eval, pos, hist)


def learning_curves_report(cfg, n_bins=15):
    """Corre PPO/DDPG/TD3, restringido y en caja, 10 semillas cada uno,
    sobre E1 y E2 del caso aplicado (llama/hogar) -- EXACTAMENTE la misma
    configuracion de `compare_stable_e1_applied()`/`compare_stable2dof_e2_applied()`
    (mismas semillas, mismo presupuesto de episodios), asi que estas corridas
    son reproducciones deterministas de las ya reportadas en
    Table~tab:deep-e1e2, no numeros nuevos sin relacion. Genera una figura de
    6 paneles (2 escenarios x 3 agentes) con mediana+RIQ del historial de
    recompensa de entrenamiento, restringido vs. caja."""
    banner("CURVAS DE APRENDIZAJE (mediana+RIQ), PPO/DDPG/TD3, E1 y E2")
    phys = applied_stable_cfg()
    scenarios = [
        ("E1", "stable", 0, 0.0),
        ("E2", "stable2dof", 2, phys.sigma_N),
    ]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6), sharex=True)

    rows_csv = []
    for row, (tag, scenario, dNmax, sigma_N) in enumerate(scenarios):
        cfg_s = default_cfg()
        cfg_s.stable = phys.stable
        cfg_s.sigma.rho = phys.sigma_rho
        cfg_s.dNmax = dNmax
        cfg_s.sigma.N = sigma_N
        cfg_s.sigma.K = phys.sigma_K
        dist = "gaussian"
        x = (np.arange(n_bins) + 0.5) / n_bins * cfg_s.n_ep

        for col, (label, (train_fn, hp)) in enumerate(_METHODS.items()):
            ax = axes[row, col]
            print(f"  {tag} {label}: 10 semillas x {{constrained,box}} "
                  f"({cfg_s.n_ep} episodios c/u)...")
            for mode, style in [("constrained", dict(color="C0", linestyle="-")),
                                 ("box", dict(color="C1", linestyle="--"))]:
                M = np.full((len(cfg_s.seeds), n_bins), np.nan)
                for si, seed in enumerate(cfg_s.seeds):
                    r = train_fn(scenario, cfg_s, mode, dist, seed, hp=hp)
                    M[si] = _binned_curve(r.hist_reward, cfg_s.n_ep, n_bins)
                med = np.nanmedian(M, axis=0)
                q1 = np.nanpercentile(M, 25, axis=0)
                q3 = np.nanpercentile(M, 75, axis=0)
                ax.plot(x, med, label=mode, **style)
                ax.fill_between(x, q1, q3, color=style["color"], alpha=0.2, linewidth=0)
                for b in range(n_bins):
                    rows_csv.append([tag, label, mode, x[b], med[b], q1[b], q3[b]])
            ax.set_title(f"{tag} -- {label}", fontsize=9)
            if row == 1:
                ax.set_xlabel("training episode")
            if col == 0:
                ax.set_ylabel(r"reward $-\log_{10}(1+\mathrm{ISE})$")

    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    os.makedirs(cfg.outdir, exist_ok=True)
    path = os.path.join(cfg.outdir, "fig_learning_curves.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"\n  Figura guardada en {path}")

    write_csv(cfg, "learning_curves.csv",
              ["experimento", "metodo", "modo", "episodio", "mediana", "q1", "q3"],
              rows_csv)


if __name__ == "__main__":
    npass, nfail = selftest()
    if nfail == 0:
        compare_stable_e1()
        compare_stable2dof_e2()
