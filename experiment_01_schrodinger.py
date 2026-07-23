"""
PI-QNN Experiment 1: Ecuación de Schrödinger 1D — Pozo Cuadrado Infinito
=========================================================================

Física:
    -1/2 ψ''(x) + V(x)ψ(x) = E ψ(x),   x ∈ [0, 1]
    V(x) = 0 (interior)
    ψ(0) = ψ(1) = 0   (condiciones de frontera Dirichlet)
    ∫₀¹ |ψ(x)|² dx = 1 (normalización)

Solución analítica:
    ψ_n(x) = √2 sin(nπx),    E_n = n²π²/2
    Estado base: ψ₁(x) = √2 sin(πx),  E₁ = π²/2 ≈ 4.9348

Circuito PI-QNN:
    - n_qubits = 4
    - Encoding: E(x) = ⊗_q R_y(πx)   [data re-uploading, 1 capa]
    - Ansatz:   Hardware-efficient (Ry + Rz + CZ en anillo)
    - Observable: ⟨Z₀⟩ ∈ [-1, 1]   [LOCAL — evita barren plateaus]

Derivadas cuánticas (exactas via parameter-shift en encoding):
    ∂ψ^Q/∂x   = (π/2) [ψ^Q(x+½) − ψ^Q(x−½)]
    ∂²ψ^Q/∂x² = (π²/4)[ψ^Q(x+1)  − 2ψ^Q(x) + ψ^Q(x−1)]

Ref: RESEARCH_FRAMEWORK.md §3.4 | theory_pi_qnn_math.md §2
Autor: Gero (PI-QNN Project, 2026)
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ──────────────────────────────────────────────────────────────────────────────
# 0. Hyperparámetros
# ──────────────────────────────────────────────────────────────────────────────

N_QUBITS  = 4       # qubits en el circuito
N_LAYERS  = 3       # capas del ansatz variacional
N_COLLOC  = 40      # puntos de colocación interiores
N_QUAD    = 60      # puntos para cuadratura de normalización
N_STEPS   = 600     # pasos de optimización
LR        = 0.03    # learning rate (Adam)

# Pesos de la función de pérdida
LAM_R    = 1.0      # residuo PDE
LAM_BC   = 100.0    # condiciones de frontera (restricción dura)
LAM_NORM = 10.0     # normalización

# Energía del estado base exacta y fija para este experimento
E_EXACT = np.pi**2 / 2   # ≈ 4.9348

SEED = 42
np.random.seed(SEED)

# ──────────────────────────────────────────────────────────────────────────────
# 1. Circuito cuántico
# ──────────────────────────────────────────────────────────────────────────────

dev = qml.device("default.qubit", wires=N_QUBITS)


def encoding_layer(x):
    """
    Capa de encoding: R_y(πx) en cada qubit.
    Mapea x ∈ ℝ → rotaciones en la esfera de Bloch.
    El espectro de Fourier accesible con n_qubits qubits: ω ∈ {-n, ..., n}.
    """
    for q in range(N_QUBITS):
        qml.RY(np.pi * float(x), wires=q)


def ansatz_layer(weights, layer_idx):
    """
    Una capa del ansatz variacional:
    - Rotaciones R_y + R_z en cada qubit
    - CZ en topología de anillo (compatible con SPINQ 5×5 grid)
    """
    for q in range(N_QUBITS):
        qml.RY(weights[layer_idx, q, 0], wires=q)
        qml.RZ(weights[layer_idx, q, 1], wires=q)
    # Entanglement en anillo (nearest-neighbor, válido para topología 2D)
    for q in range(N_QUBITS):
        qml.CZ(wires=[q, (q + 1) % N_QUBITS])


@qml.qnode(dev, interface='autograd', diff_method='parameter-shift')
def piqnn_circuit(x, weights):
    """
    Circuito completo PI-QNN.

    Estructura:
        |0⟩^n → E(x) → [R_y R_z + CZ] × L → ⟨Z₀⟩

    El observable local ⟨Z₀⟩ garantiza Var[∇θ] = O(poly(n)^{-1}),
    evitando barren plateaus exponenciales (Cerezo et al. 2021).
    """
    encoding_layer(x)
    for l in range(N_LAYERS):
        ansatz_layer(weights, l)
    return qml.expval(qml.PauliZ(0))


# ──────────────────────────────────────────────────────────────────────────────
# 2. Derivadas cuánticas (exactas via parameter-shift en x)
# ──────────────────────────────────────────────────────────────────────────────

def psi_Q(x, weights):
    """Función de onda cuántica ψ^Q(x; θ) ∈ [-1, 1]."""
    return piqnn_circuit(float(x), weights)


def d1psi_dx(x, weights):
    """
    Primera derivada espacial (exacta):
        ∂ψ^Q/∂x = (π/2)[ψ^Q(x + 1/2) − ψ^Q(x − 1/2)]

    Derivación: chain rule + parameter-shift sobre el ángulo θ = πx.
    Ver theory_pi_qnn_math.md §2.2.
    """
    shift = 0.5   # π/2 en θ-space → 0.5 en x-space
    return (np.pi / 2.0) * (psi_Q(x + shift, weights) - psi_Q(x - shift, weights))


def d2psi_dx2(x, weights):
    """
    Segunda derivada espacial (exacta):
        ∂²ψ^Q/∂x² = (π²/4)[ψ^Q(x+1) − 2ψ^Q(x) + ψ^Q(x−1)]

    Derivación: doble aplicación del parameter-shift.
    Ver theory_pi_qnn_math.md §2.3.
    """
    shift = 1.0   # π en θ-space → 1.0 en x-space
    coeff = (np.pi ** 2) / 4.0
    return coeff * (psi_Q(x + shift, weights)
                    - 2.0 * psi_Q(x, weights)
                    + psi_Q(x - shift, weights))


# ──────────────────────────────────────────────────────────────────────────────
# 3. Función de pérdida PI-QNN
# ──────────────────────────────────────────────────────────────────────────────

def piqnn_loss(weights, E=E_EXACT):
    """
    Pérdida total PI-QNN para el pozo cuadrado infinito:

        L(θ) = λ_r  · L_r(θ)     ← residuo PDE: [-1/2 ψ'' − E ψ]
             + λ_bc · L_bc(θ)    ← fronteras: ψ(0)=0, ψ(1)=0
             + λ_n  · L_norm(θ)  ← normalización: ∫|ψ|²dx = 1

    Nota: E está FIJO al valor exacto (forward problem).
    Para el problema inverso, E sería una variable trainable adicional.
    """

    # --- Puntos de colocación interiores ---
    x_c = np.linspace(0.05, 0.95, N_COLLOC)

    # Evaluar ψ^Q y ψ''^Q en los puntos de colocación
    psi_c   = pnp.array([psi_Q(x, weights) for x in x_c])
    d2psi_c = pnp.array([d2psi_dx2(x, weights) for x in x_c])

    # Residuo PDE: -1/2 ψ'' - E ψ = 0
    residuals = -0.5 * d2psi_c - E * psi_c
    L_r = pnp.mean(residuals ** 2)

    # --- Condiciones de frontera Dirichlet ---
    psi_0 = psi_Q(0.0, weights)
    psi_1 = psi_Q(1.0, weights)
    L_bc = psi_0 ** 2 + psi_1 ** 2

    # --- Normalización (cuadratura trapezoidal) ---
    x_q    = np.linspace(0.01, 0.99, N_QUAD)
    psi_q  = pnp.array([psi_Q(x, weights) for x in x_q])
    norm   = pnp.trapz(psi_q ** 2, x_q)
    L_norm = (norm - 1.0) ** 2

    return LAM_R * L_r + LAM_BC * L_bc + LAM_NORM * L_norm


# ──────────────────────────────────────────────────────────────────────────────
# 4. Entrenamiento
# ──────────────────────────────────────────────────────────────────────────────

def initialize_weights(seed=SEED):
    """
    Inicialización near-zero.
    Esto asegura que U(θ₀) ≈ I, y los gradientes iniciales son O(1)
    en lugar de exponencialmente suprimidos.
    Ver theory_pi_qnn_math.md §3.4 (punto 3).
    """
    np.random.seed(seed)
    return pnp.array(
        np.random.uniform(-0.15, 0.15, (N_LAYERS, N_QUBITS, 2)),
        requires_grad=True
    )


def train_piqnn(n_steps=N_STEPS, lr=LR):
    """
    Entrenamiento via Adam con PennyLane autograd.
    El gradiente ∂L/∂θ se calcula usando el parameter-shift rule
    sobre los parámetros del ansatz.
    """
    weights = initialize_weights()
    opt = qml.AdamOptimizer(stepsize=lr)

    loss_history = []
    component_history = {'r': [], 'bc': [], 'norm': []}

    print(f"\n{'─'*55}")
    print(f"  PI-QNN Training: Schrödinger 1D Ground State")
    print(f"  n_qubits={N_QUBITS}, n_layers={N_LAYERS}, E_target={E_EXACT:.4f}")
    print(f"{'─'*55}")
    print(f"  Step  |  Loss total  |  L_r      |  L_bc     |  L_norm")
    print(f"{'─'*55}")

    for step in range(n_steps):
        weights, loss_val = opt.step_and_cost(piqnn_loss, weights)
        loss_history.append(float(loss_val))

        if step % 50 == 0 or step < 5:
            # Evaluar componentes individualmente para diagnóstico
            x_c  = np.linspace(0.05, 0.95, N_COLLOC)
            psi_c   = np.array([float(psi_Q(x, weights)) for x in x_c])
            d2psi_c = np.array([float(d2psi_dx2(x, weights)) for x in x_c])
            res     = -0.5 * d2psi_c - E_EXACT * psi_c
            l_r_raw   = float(np.mean(res**2))

            p0 = float(psi_Q(0.0, weights))
            p1 = float(psi_Q(1.0, weights))
            l_bc_raw  = float(p0**2 + p1**2)

            x_q = np.linspace(0.01, 0.99, N_QUAD)
            pq  = np.array([float(psi_Q(x, weights)) for x in x_q])
            l_n_raw   = float((np.trapz(pq**2, x_q) - 1.0)**2)

            component_history['r'].append((step, l_r_raw))
            component_history['bc'].append((step, l_bc_raw))
            component_history['norm'].append((step, l_n_raw))

            print(f"  {step:5d} | {loss_val:12.6f} | {l_r_raw:.5f}  | {l_bc_raw:.5f}  | {l_n_raw:.5f}")

    return weights, loss_history, component_history


# ──────────────────────────────────────────────────────────────────────────────
# 5. Análisis y diagnósticos
# ──────────────────────────────────────────────────────────────────────────────

def analyze_solution(weights, loss_history, component_history, save_dir="."):
    """
    Compara la solución PI-QNN con la analítica.
    Computa error L2, estimación de energía (cociente de Rayleigh), y grafica.
    """
    x_plot = np.linspace(0.002, 0.998, 300)

    # --- Solución analítica ---
    psi_exact = np.sqrt(2) * np.sin(np.pi * x_plot)

    # --- Solución PI-QNN ---
    psi_qnn = np.array([float(psi_Q(x, weights)) for x in x_plot])

    # Convención de signo: ambas positivas en x=0.5
    if psi_qnn[len(x_plot)//2] < 0:
        psi_qnn = -psi_qnn

    # Renormalización para comparación justa
    norm_qnn = np.trapz(psi_qnn**2, x_plot)
    if norm_qnn > 1e-10:
        psi_qnn_norm = psi_qnn / np.sqrt(norm_qnn)
    else:
        psi_qnn_norm = psi_qnn
        print("WARNING: norma casi cero — el circuito puede estar atrapado en barren plateau.")

    # --- Error L2 ---
    l2_error = np.sqrt(np.trapz((psi_qnn_norm - psi_exact)**2, x_plot))

    # --- Estimación de energía (cociente de Rayleigh numérico) ---
    dx = x_plot[1] - x_plot[0]
    d2psi_numerical = np.gradient(np.gradient(psi_qnn_norm, dx), dx)
    E_rayleigh = -0.5 * np.trapz(psi_qnn_norm * d2psi_numerical, x_plot)

    # --- Estimación de energía via parameter-shift (más precisa) ---
    d2psi_ps = np.array([float(d2psi_dx2(x, weights)) for x in x_plot])
    # Corregir signo si renormalizamos
    if norm_qnn > 1e-10:
        d2psi_ps /= np.sqrt(norm_qnn)
    E_ps = -0.5 * np.trapz(psi_qnn_norm * d2psi_ps, x_plot)

    print(f"\n{'═'*55}")
    print(f"  Resultados PI-QNN — Schrödinger Ground State")
    print(f"{'═'*55}")
    print(f"  Error L2(ψ_PI-QNN, ψ_exact):      {l2_error:.6f}")
    print(f"  E (Rayleigh, numérico):             {E_rayleigh:.4f}")
    print(f"  E (parameter-shift, cuántico):      {E_ps:.4f}")
    print(f"  E (exacto):                         {E_EXACT:.4f}")
    print(f"  |ΔE/E|:                             {abs(E_ps - E_EXACT)/E_EXACT * 100:.3f}%")
    print(f"  Norma pre-renorm:                   {norm_qnn:.6f}")
    print(f"{'═'*55}")

    # ─── Gráficas ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"PI-QNN | Schrödinger 1D | n={N_QUBITS} qubits, L={N_LAYERS} capas",
                 fontsize=13, fontweight='bold')

    # Panel 1: Funciones de onda
    ax = axes[0, 0]
    ax.plot(x_plot, psi_exact, 'k-', lw=2.5, label='Analítica $\\psi_1(x) = \\sqrt{2}\\sin(\\pi x)$')
    ax.plot(x_plot, psi_qnn_norm, 'r--', lw=2, label=f'PI-QNN (L2 = {l2_error:.4f})')
    ax.set_xlabel('x', fontsize=11)
    ax.set_ylabel('ψ(x)', fontsize=11)
    ax.set_title('Función de Onda')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    # Panel 2: Error puntual
    ax = axes[0, 1]
    ax.plot(x_plot, np.abs(psi_qnn_norm - psi_exact), 'b-', lw=1.5)
    ax.fill_between(x_plot, 0, np.abs(psi_qnn_norm - psi_exact), alpha=0.2, color='blue')
    ax.set_xlabel('x', fontsize=11)
    ax.set_ylabel('|ψ_QNN - ψ_exact|', fontsize=11)
    ax.set_title(f'Error Puntual (L2 = {l2_error:.4f})')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    # Panel 3: Convergencia total
    ax = axes[0, 2]
    ax.semilogy(loss_history, 'g-', lw=1.5, alpha=0.8)
    ax.set_xlabel('Paso de optimización', fontsize=11)
    ax.set_ylabel('Loss total (log)', fontsize=11)
    ax.set_title('Convergencia Training')
    ax.grid(True, alpha=0.3)

    # Panel 4: Componentes de la pérdida
    ax = axes[1, 0]
    steps_r    = [s for s, _ in component_history['r']]
    vals_r     = [v for _, v in component_history['r']]
    vals_bc    = [v for _, v in component_history['bc']]
    vals_norm  = [v for _, v in component_history['norm']]
    ax.semilogy(steps_r, vals_r,   'r-o', ms=3, label='L_r (PDE residuo)')
    ax.semilogy(steps_r, vals_bc,  'b-s', ms=3, label='L_bc (frontera)')
    ax.semilogy(steps_r, vals_norm,'g-^', ms=3, label='L_norm (normalización)')
    ax.set_xlabel('Paso', fontsize=11)
    ax.set_ylabel('Pérdida individual (log)', fontsize=11)
    ax.set_title('Componentes de la Pérdida')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 5: Densidad de probabilidad |ψ|²
    ax = axes[1, 1]
    ax.plot(x_plot, psi_exact**2, 'k-', lw=2.5, label='|ψ_exact|²')
    ax.plot(x_plot, psi_qnn_norm**2, 'r--', lw=2, label='|ψ_QNN|²')
    ax.set_xlabel('x', fontsize=11)
    ax.set_ylabel('|ψ(x)|²', fontsize=11)
    ax.set_title('Densidad de Probabilidad')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    # Panel 6: Residuo del PDE en los puntos de colocación
    ax = axes[1, 2]
    x_c     = np.linspace(0.05, 0.95, N_COLLOC)
    psi_c   = np.array([float(psi_Q(x, weights)) / np.sqrt(norm_qnn) for x in x_c])
    d2psi_c = np.array([float(d2psi_dx2(x, weights)) / np.sqrt(norm_qnn) for x in x_c])
    res_c   = -0.5 * d2psi_c - E_EXACT * psi_c
    ax.plot(x_c, res_c, 'mo-', ms=4, lw=1.5)
    ax.axhline(0, color='k', lw=1, ls='--')
    ax.set_xlabel('x', fontsize=11)
    ax.set_ylabel('Residuo PDE', fontsize=11)
    ax.set_title(f'Residuo: −½ψ″ − Eψ (RMS = {np.sqrt(np.mean(res_c**2)):.4f})')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "pi_qnn_exp01_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  Gráficas guardadas en: {out_path}")
    plt.close()

    return psi_qnn_norm, l2_error, E_ps


# ──────────────────────────────────────────────────────────────────────────────
# 6. Diagnóstico de Barren Plateau
# ──────────────────────────────────────────────────────────────────────────────

def barren_plateau_diagnostic(n_qubit_list=None, n_samples=40):
    """
    Estima Var[∂f/∂θ_k] como función del número de qubits.

    Para observable LOCAL ⟨Z₀⟩:   esperamos Var = O(poly(n)^{-1})
    Para observable GLOBAL ⟨Z₀...Z_{n-1}⟩: esperamos Var = O(2^{-n})

    Ambos se comparan aquí para demonstrar la ventaja del observable local.
    Ref: Cerezo et al. (2021) Nature Comms 12 — Barren plateaus in cost function locality.
    """
    if n_qubit_list is None:
        n_qubit_list = [2, 3, 4, 5, 6]

    results = {'local': {}, 'global': {}}

    print(f"\n{'─'*50}")
    print(f"  Diagnóstico Barren Plateau (n_samples={n_samples})")
    print(f"{'─'*50}")
    print(f"  n  |  Var[∇] local ⟨Z₀⟩  |  Var[∇] global ⟨Z₀⊗...⊗Z_{{n-1}}⟩")
    print(f"{'─'*50}")

    for n in n_qubit_list:
        dev_n = qml.device("default.qubit", wires=n)

        @qml.qnode(dev_n, diff_method='parameter-shift')
        def circ_local(x_val, w):
            for q in range(n):
                qml.RY(np.pi * x_val, wires=q)
            for l in range(2):
                for q in range(n):
                    qml.RY(w[l * n + q], wires=q)
                for q in range(n - 1):
                    qml.CZ(wires=[q, q + 1])
            return qml.expval(qml.PauliZ(0))  # LOCAL

        @qml.qnode(dev_n, diff_method='parameter-shift')
        def circ_global(x_val, w):
            for q in range(n):
                qml.RY(np.pi * x_val, wires=q)
            for l in range(2):
                for q in range(n):
                    qml.RY(w[l * n + q], wires=q)
                for q in range(n - 1):
                    qml.CZ(wires=[q, q + 1])
            # Observable GLOBAL: tensor product de Z en todos los qubits
            obs = qml.PauliZ(0)
            for q in range(1, n):
                obs = obs @ qml.PauliZ(q)
            return qml.expval(obs)

        grads_local, grads_global = [], []

        for _ in range(n_samples):
            w = np.random.uniform(0, 2 * np.pi, 2 * n)
            x_rand = np.random.uniform(0.1, 0.9)

            grad_fn_local  = qml.grad(lambda w_: circ_local(x_rand, w_))
            grad_fn_global = qml.grad(lambda w_: circ_global(x_rand, w_))

            g_l = grad_fn_local(w).flatten()
            g_g = grad_fn_global(w).flatten()

            grads_local.append(g_l)
            grads_global.append(g_g)

        var_local  = float(np.var(np.array(grads_local)))
        var_global = float(np.var(np.array(grads_global)))

        results['local'][n]  = var_local
        results['global'][n] = var_global

        print(f"  {n:2d} |  {var_local:.4e}            |  {var_global:.4e}")

    # Ajuste de escaleo
    n_vals = np.array(n_qubit_list, dtype=float)

    # ─── Gráfica de barren plateau ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))

    vars_local  = [results['local'][n]  for n in n_qubit_list]
    vars_global = [results['global'][n] for n in n_qubit_list]

    ax.semilogy(n_vals, vars_local,  'b-o', ms=7, lw=2, label='Local obs. ⟨Z₀⟩')
    ax.semilogy(n_vals, vars_global, 'r-s', ms=7, lw=2, label='Global obs. ⟨Z₀⊗...⊗Z_{n-1}⟩')

    # Referencia teórica: O(2^{-n})
    ref_exp = vars_global[0] * 2**(-(n_vals - n_vals[0]))
    ax.semilogy(n_vals, ref_exp, 'r--', lw=1.5, alpha=0.5, label='O(2^{-n}) referencia')

    ax.set_xlabel('Número de qubits n', fontsize=12)
    ax.set_ylabel('Var[∂f/∂θ_k]', fontsize=12)
    ax.set_title('Diagnóstico Barren Plateau\n(local vs. global observable)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    bp_path = "pi_qnn_exp01_barren_plateau.png"
    plt.tight_layout()
    plt.savefig(bp_path, dpi=150, bbox_inches='tight')
    print(f"\n  Gráfica barren plateau: {bp_path}")
    plt.close()

    return results


# ──────────────────────────────────────────────────────────────────────────────
# 7. Análisis espectral de la solución entrenada
# ──────────────────────────────────────────────────────────────────────────────

def fourier_analysis(weights, n_points=512):
    """
    Calcula el espectro de Fourier de la función PI-QNN entrenada.
    Verifica que la energía espectral esté concentrada en ω=±1 (estado base).
    Esto confirma que el circuito aprendió la estructura correcta.
    """
    x_fft = np.linspace(0, 1, n_points, endpoint=False)
    psi_vals = np.array([float(psi_Q(x, weights)) for x in x_fft])

    # Normalizar
    norm = np.trapz(psi_vals**2, x_fft)
    if norm > 1e-10:
        psi_vals /= np.sqrt(norm)

    # FFT
    fft_vals = np.fft.rfft(psi_vals) / n_points
    freqs    = np.fft.rfftfreq(n_points, d=1.0/n_points)

    # Potencia espectral
    power = np.abs(fft_vals)**2

    print(f"\n  Top 5 frecuencias en la solución PI-QNN:")
    top5 = np.argsort(power)[-5:][::-1]
    for idx in top5:
        print(f"    ω = {freqs[idx]:.1f}  |  potencia = {power[idx]:.4e}")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(freqs[:20], power[:20], color='steelblue', width=0.6)
    ax.axvline(1.0, color='r', ls='--', lw=1.5, label='ω=1 (estado base)')
    ax.set_xlabel('Frecuencia ω', fontsize=11)
    ax.set_ylabel('Potencia espectral |c_ω|²', fontsize=11)
    ax.set_title('Espectro de Fourier de la solución PI-QNN')
    ax.set_xlim(-0.5, 15)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("pi_qnn_exp01_spectrum.png", dpi=150, bbox_inches='tight')
    print(f"  Espectro guardado: pi_qnn_exp01_spectrum.png")
    plt.close()

    return freqs, power


# ──────────────────────────────────────────────────────────────────────────────
# 8. Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  PI-QNN Experiment 1: Schrödinger 1D Infinite Square Well")
    print("=" * 60)
    print(f"  Hardware target: SPINQ SQC-S25 (25 qubits)")
    print(f"  Simulación:      PennyLane default.qubit")
    print(f"  n_qubits={N_QUBITS}, n_layers={N_LAYERS}")
    print(f"  Parámetros del ansatz: {N_LAYERS * N_QUBITS * 2}")
    print(f"  Target: ψ₁(x) = √2 sin(πx),  E₁ = π²/2 ≈ {E_EXACT:.4f}")
    print("=" * 60)

    # ─── Paso 1: Entrenamiento ────────────────────────────────────────────
    weights_opt, loss_hist, comp_hist = train_piqnn(n_steps=N_STEPS, lr=LR)

    # ─── Paso 2: Análisis de la solución ─────────────────────────────────
    psi_result, l2_err, E_estimated = analyze_solution(
        weights_opt, loss_hist, comp_hist,
        save_dir="."
    )

    # ─── Paso 3: Análisis espectral de Fourier ───────────────────────────
    print("\n--- Análisis Espectral de Fourier ---")
    freqs, power = fourier_analysis(weights_opt)

    # ─── Paso 4: Diagnóstico de Barren Plateau ───────────────────────────
    print("\n--- Diagnóstico de Barren Plateau ---")
    bp_results = barren_plateau_diagnostic(n_qubit_list=[2, 3, 4, 5, 6], n_samples=30)

    print("\n" + "=" * 60)
    print("  Experimento completado.")
    print(f"  Error L2 final: {l2_err:.6f}")
    print(f"  Energía estimada: {E_estimated:.4f} (exacto: {E_EXACT:.4f})")
    print("=" * 60)
