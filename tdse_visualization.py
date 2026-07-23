"""
tdse_visualization.py
=====================
TDSE visualisation suite — NumPy only, no PyTorch needed.

Solver: Split-step Fourier method (exact to machine precision for V=0,
        spectral accuracy for smooth V). Each time step:
          ψ → exp(-iV Δt/2) · IFFT[exp(-iħk²Δt/2m) · FFT[ψ]] · exp(-iV Δt/2)

Scenes:
  1. Free Gaussian wave packet (V=0)      — exact + numerical + diagnostics
  2. Harmonic oscillator coherent state   — Ehrenfest test
  3. Rectangular barrier tunneling        — transmission / reflection

Graphs produced (saved as PNG + shown if interactive):
  fig1_gaussian_heatmap.png   — |ψ|² space-time map, exact vs numerical
  fig2_gaussian_snapshots.png — time snapshots at 4 instants
  fig3_norm_energy.png        — N(t) and <H>(t) conservation
  fig4_error.png              — ‖ψ_num - ψ_exact‖₂(t)
  fig5_ho_coherent.png        — HO: density + <x>(t) vs classical
  fig6_tunneling.png          — barrier: transmission/reflection over time

Run:
    python tdse_visualization.py [--out ./figs] [--show]
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
import os, argparse

# ── colour palette ────────────────────────────────────────────────────────────
C = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "figure.dpi": 130, "lines.linewidth": 1.8,
})

# ─────────────────────────────────────────────────────────────────────────────
# SPLIT-STEP FOURIER SOLVER
# ─────────────────────────────────────────────────────────────────────────────
def solve_tdse(psi0, x, V, T, Nt, store_every=1):
    """
    Split-step Fourier solver for iψ_t = (-½∂_xx + V)ψ  (ħ=m=1).

    Parameters
    ----------
    psi0      : complex array (Nx,)  — initial wavefunction (need not be normalised)
    x         : real array   (Nx,)  — uniform spatial grid
    V         : real array   (Nx,)  — potential
    T         : float               — total time
    Nt        : int                 — number of time steps
    store_every : int               — store state every this many steps

    Returns
    -------
    t_stored  : (M,)  times at which ψ was stored
    psi_stored: (M, Nx) complex wavefunctions
    """
    Nx = len(x)
    dx = x[1] - x[0]
    dt = T / Nt

    # Normalise
    psi = psi0.copy().astype(complex)
    psi /= np.sqrt(np.trapz(np.abs(psi)**2, x))

    # k-space grid (FFT convention)
    k = 2*np.pi * np.fft.fftfreq(Nx, d=dx)

    # Precompute propagators
    exp_V_half = np.exp(-1j * V * dt / 2)
    exp_K      = np.exp(-1j * k**2 * dt / 2)   # ħ²k²/2m with ħ=m=1

    t_stored, psi_stored = [], []
    for step in range(Nt):
        if step % store_every == 0:
            t_stored.append(step * dt)
            psi_stored.append(psi.copy())
        # Half-step potential
        psi *= exp_V_half
        # Full-step kinetic (in k-space)
        psi = np.fft.ifft(exp_K * np.fft.fft(psi))
        # Half-step potential
        psi *= exp_V_half

    t_stored.append(Nt * dt)
    psi_stored.append(psi.copy())
    return np.array(t_stored), np.array(psi_stored)


# ─────────────────────────────────────────────────────────────────────────────
# EXACT SOLUTIONS
# ─────────────────────────────────────────────────────────────────────────────
def gaussian_exact(x, t, sigma0=1.0, k0=1.0):
    """Exact free Gaussian: (πσ₀²)^{-1/4}/(1+it/σ₀²)^{1/2} · exp(...)"""
    denom = 1.0 + 1j * t / sigma0**2
    prefactor = (np.pi * sigma0**2)**(-0.25) / np.sqrt(denom)
    exponent  = -(x - k0*t)**2 / (2*sigma0**2*denom) + 1j*k0*x - 0.5j*k0**2*t
    return prefactor * np.exp(exponent)


def sigma_t(t, sigma0=1.0):
    return sigma0 * np.sqrt(1 + (t/sigma0**2)**2)


# ─────────────────────────────────────────────────────────────────────────────
# DIAGNOSTICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_norm(psi_stack, x):
    dx = x[1] - x[0]
    return np.array([np.trapz(np.abs(p)**2, x) for p in psi_stack])


def compute_energy(psi_stack, x, V):
    """<H> = ∫ ψ*(-½∂_xx + V)ψ dx = ∫ ½|∂_x ψ|² + V|ψ|² dx  (IBP)."""
    dx = x[1] - x[0]
    energies = []
    for p in psi_stack:
        dp = np.gradient(p, x)
        ke = 0.5 * np.trapz(np.abs(dp)**2, x)
        pe = np.trapz(V * np.abs(p)**2, x)
        energies.append(ke + pe)
    return np.array(energies)


def compute_xmean(psi_stack, x):
    dx = x[1] - x[0]
    return np.array([np.trapz(x * np.abs(p)**2, x) for p in psi_stack])


def l2_error(psi_stack, psi_exact_stack, x):
    dx = x[1] - x[0]
    diff = psi_stack - psi_exact_stack
    return np.array([np.sqrt(np.trapz(np.abs(d)**2, x)) for d in diff])


# ─────────────────────────────────────────────────────────────────────────────
# SCENE 1: FREE GAUSSIAN
# ─────────────────────────────────────────────────────────────────────────────
def scene_gaussian(out_dir, sigma0=1.0, k0=1.0, T=3.0, Nx=512, Nt=2000):
    print(f"\n[Scene 1] Free Gaussian  σ₀={sigma0}, k₀={k0}, T={T}")
    L  = max(12.0, k0*T + 5*sigma_t(T, sigma0))
    x  = np.linspace(-L, L, Nx)
    V  = np.zeros(Nx)

    psi0 = gaussian_exact(x, 0.0, sigma0, k0)
    store = max(1, Nt // 200)
    t, psi = solve_tdse(psi0, x, V, T, Nt, store_every=store)

    # Exact on same time grid
    psi_ex = np.array([gaussian_exact(x, ti, sigma0, k0) for ti in t])

    rho     = np.abs(psi)**2          # (M, Nx)
    rho_ex  = np.abs(psi_ex)**2
    norms   = compute_norm(psi, x)
    energies= compute_energy(psi, x, V)
    E_exact = 0.5*k0**2 + 0.25/sigma0**2
    errors  = l2_error(psi, psi_ex, x)

    snap_t  = np.linspace(0, T, 5)[:-1]
    snap_idx= [np.argmin(np.abs(t - s)) for s in snap_t]

    # ── Fig 1: heatmaps ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    T_grid, X_grid = np.meshgrid(t, x)
    vmax = rho_ex.max()
    for ax, data, title in zip(axes, [rho_ex.T, rho.T],
                                ["Exact $|\\psi|^2$", "Split-step $|\\psi|^2$"]):
        im = ax.pcolormesh(T_grid, X_grid, data, cmap="inferno",
                           vmin=0, vmax=vmax, shading="auto")
        plt.colorbar(im, ax=ax, label="$|\\psi(x,t)|^2$")
        ax.set_xlabel("time $t$"); ax.set_ylabel("position $x$")
        ax.set_title(title)
    fig.suptitle(f"Free Gaussian  ($\\sigma_0={sigma0}$, $k_0={k0}$)", fontsize=13)
    plt.tight_layout()
    _save(fig, out_dir, "fig1_gaussian_heatmap.png")

    # ── Fig 2: snapshots ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for ii, si in enumerate(snap_idx):
        col = C[ii]
        tv  = t[si]
        ax.plot(x, rho_ex[si], color=col, lw=2.0,
                label=f"exact $t={tv:.1f}$")
        ax.plot(x, rho[si],   color=col, lw=1.5, ls="--",
                label=f"num $t={tv:.1f}$")
    ax.set_xlabel("$x$"); ax.set_ylabel("$|\\psi(x,t)|^2$")
    ax.set_title("Snapshots: exact (—) vs numerical (- -)")
    ax.legend(ncol=2, fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, out_dir, "fig2_gaussian_snapshots.png")

    # ── Fig 3: N(t) and <H>(t) ───────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(t, norms, C[0], label="$N(t)$ numerical")
    ax1.axhline(1.0, color="k", ls="--", lw=1.2, label="exact $N=1$")
    ax1.set_xlabel("$t$"); ax1.set_ylabel("$N(t) = \\int|\\psi|^2\\,dx$")
    ax1.set_title("Norm conservation (unitarity)")
    ax1.set_ylim(0.98, 1.02); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(t, energies, C[1], label="$\\langle\\hat{H}\\rangle$ numerical")
    ax2.axhline(E_exact, color="k", ls="--", lw=1.2,
                label=f"exact $E={E_exact:.4f}$")
    ax2.set_xlabel("$t$"); ax2.set_ylabel("$\\langle\\hat{H}\\rangle(t)$")
    ax2.set_title("Energy conservation")
    ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    _save(fig, out_dir, "fig3_norm_energy.png")

    # ── Fig 4: L2 error ───────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(t, errors + 1e-16, C[2])
    ax.set_xlabel("$t$"); ax.set_ylabel("$\\|\\psi_\\mathrm{num} - \\psi_\\mathrm{exact}\\|_2$")
    ax.set_title("Split-step $L^2$ error vs time (V=0 free Gaussian)")
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    _save(fig, out_dir, "fig4_error.png")

    print(f"  N drift max: {np.max(np.abs(norms-1)):.2e}")
    print(f"  E drift max: {np.max(np.abs(energies-E_exact)):.2e}")
    print(f"  L2 err max:  {errors.max():.2e}")
    return t, psi, psi_ex, x


# ─────────────────────────────────────────────────────────────────────────────
# SCENE 2: HARMONIC OSCILLATOR COHERENT STATE
# ─────────────────────────────────────────────────────────────────────────────
def scene_harmonic(out_dir, x0=2.0, omega=1.0, sigma0=1.0, T=4*np.pi, Nx=512, Nt=4000):
    print(f"\n[Scene 2] HO coherent state  x₀={x0}, ω={omega}, T={T:.2f}")
    L  = x0 + 6*sigma0 + 2
    x  = np.linspace(-L, L, Nx)
    V  = 0.5 * omega**2 * x**2

    # Coherent state: displaced ground state of HO
    # ψ₀(x) ∝ exp(-(x-x₀)²/(2σ₀²)) with σ₀=1/√ω (ground state width)
    sigma_gs = 1.0 / np.sqrt(omega)
    psi0 = np.exp(-(x - x0)**2 / (2*sigma_gs**2))
    psi0 = psi0.astype(complex)

    store = max(1, Nt // 300)
    t, psi = solve_tdse(psi0, x, V, T, Nt, store_every=store)

    norms    = compute_norm(psi, x)
    x_mean   = compute_xmean(psi, x)
    x_class  = x0 * np.cos(omega * t)         # classical Ehrenfest
    energies = compute_energy(psi, x, V)
    E0_ho    = 0.5 * omega * (1 + omega*x0**2)   # ground-state E + displacement

    rho = np.abs(psi)**2

    # ── Fig 5: HO density + <x>(t) ───────────────────────────────────────────
    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    ax_heat = fig.add_subplot(gs[0])
    T_grid, X_grid = np.meshgrid(t, x)
    im = ax_heat.pcolormesh(T_grid, X_grid, rho.T,
                            cmap="inferno", shading="auto")
    plt.colorbar(im, ax=ax_heat, label="$|\\psi|^2$")
    ax_heat.set_xlabel("$t$"); ax_heat.set_ylabel("$x$")
    ax_heat.set_title("HO coherent state — $|\\psi(x,t)|^2$")

    ax_x = fig.add_subplot(gs[1])
    ax_x.plot(t, x_mean,  C[0], lw=2.0, label="$\\langle x\\rangle(t)$ quantum")
    ax_x.plot(t, x_class, C[1], lw=2.0, ls="--",
              label=f"$x_0\\cos(\\omega t)$ classical ($x_0={x0}$)")
    ax_x.set_xlabel("$t$"); ax_x.set_ylabel("$\\langle x\\rangle$")
    ax_x.set_title("Ehrenfest: quantum vs classical centre-of-mass")
    ax_x.legend(fontsize=9); ax_x.grid(alpha=0.3)

    fig.suptitle(f"Harmonic oscillator coherent state ($x_0={x0}$, $\\omega={omega}$)", fontsize=13)
    plt.tight_layout()
    _save(fig, out_dir, "fig5_ho_coherent.png")

    ehrenfest_err = np.max(np.abs(x_mean - x_class))
    print(f"  Ehrenfest max error: {ehrenfest_err:.2e}")
    print(f"  N drift max:  {np.max(np.abs(norms-1)):.2e}")


# ─────────────────────────────────────────────────────────────────────────────
# SCENE 3: RECTANGULAR BARRIER — TUNNELING
# ─────────────────────────────────────────────────────────────────────────────
def scene_tunneling(out_dir, V0=5.0, a=0.5, sigma0=0.8, k0=2.5,
                    T=6.0, Nx=1024, Nt=4000):
    print(f"\n[Scene 3] Barrier tunneling  V₀={V0}, a={a}, k₀={k0}")
    L  = 20.0
    x  = np.linspace(-L, L, Nx)
    V  = np.where(np.abs(x) < a, V0, 0.0)

    # Start packet to the left of barrier
    x_start = -L/2
    psi0 = np.exp(-(x - x_start)**2 / (2*sigma0**2) + 1j*k0*x)
    psi0 = psi0.astype(complex)

    store = max(1, Nt // 200)
    t, psi = solve_tdse(psi0, x, V, T, Nt, store_every=store)

    norms    = compute_norm(psi, x)
    energies = compute_energy(psi, x, V)
    rho      = np.abs(psi)**2

    # Split at barrier: left = reflected, right = transmitted
    mid = Nx // 2
    T_coeff = np.array([np.trapz(rho[i, mid:], x[mid:]) for i in range(len(t))])
    R_coeff = np.array([np.trapz(rho[i, :mid], x[:mid]) for i in range(len(t))])

    # WKB transmission coefficient (approximate, for reference)
    E_k = 0.5 * k0**2
    if E_k < V0:
        kappa = np.sqrt(2*(V0 - E_k))
        T_wkb = 1.0 / (1 + (V0**2 * np.sinh(kappa*a)**2) / (4*E_k*(V0-E_k)))
    else:
        k2 = np.sqrt(2*(E_k - V0))
        T_wkb = 1.0 / (1 + (V0**2 * np.sin(k2*a)**2) / (4*E_k*(E_k-V0)))

    # ── Fig 6 ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # Heatmap
    ax_heat = fig.add_subplot(gs[0, :])
    T_grid, X_grid = np.meshgrid(t, x)
    im = ax_heat.pcolormesh(T_grid, X_grid, rho.T, cmap="inferno", shading="auto")
    plt.colorbar(im, ax=ax_heat, label="$|\\psi|^2$")
    ax_heat.axvline(x=0, color="cyan", lw=0.7, ls="--")  # barrier centre
    ax_heat.axhline(y=-a, color="white", lw=0.8, ls=":")
    ax_heat.axhline(y= a, color="white", lw=0.8, ls=":")
    ax_heat.set_xlabel("$t$"); ax_heat.set_ylabel("$x$")
    ax_heat.set_title(f"Barrier tunneling: $|\\psi(x,t)|^2$  ($V_0={V0}$, $a={a}$, $k_0={k0}$, $E={E_k:.2f}$)")

    # T(t) and R(t)
    ax_tr = fig.add_subplot(gs[1, 0])
    ax_tr.plot(t, T_coeff, C[0], label="Transmission $T(t)$")
    ax_tr.plot(t, R_coeff, C[1], label="Reflection $R(t)$")
    ax_tr.plot(t, T_coeff + R_coeff, C[2], ls=":", lw=1.5, label="$T+R$ (unitarity)")
    ax_tr.axhline(T_wkb, color="k", ls="--", lw=1.0, label=f"WKB $T_\\infty={T_wkb:.3f}$")
    ax_tr.set_xlabel("$t$"); ax_tr.set_ylabel("Probability")
    ax_tr.set_title("Transmission & Reflection")
    ax_tr.legend(fontsize=9); ax_tr.grid(alpha=0.3)

    # Snapshots at final time
    ax_snap = fig.add_subplot(gs[1, 1])
    snap_t = [0.0, T/4, T/2, T]
    for ii, sv in enumerate(snap_t):
        si = np.argmin(np.abs(t - sv))
        ax_snap.plot(x, rho[si], C[ii % len(C)], label=f"$t={sv:.1f}$", lw=1.5)
    vbar = np.clip(V / V0 * rho.max() * 0.4, 0, None)
    ax_snap.fill_between(x, 0, vbar, alpha=0.15, color="gray", label=f"$V/V_0$ (scaled)")
    ax_snap.set_xlabel("$x$"); ax_snap.set_ylabel("$|\\psi(x,t)|^2$")
    ax_snap.set_xlim(-L, L); ax_snap.set_title("Wave packet snapshots")
    ax_snap.legend(fontsize=9); ax_snap.grid(alpha=0.3)

    fig.suptitle("Rectangular Barrier: Quantum Tunneling", fontsize=13, fontweight="bold")
    _save(fig, out_dir, "fig6_tunneling.png")

    print(f"  WKB T = {T_wkb:.4f}")
    print(f"  Numerical T(final) = {T_coeff[-1]:.4f}")
    print(f"  N drift max: {np.max(np.abs(norms-1)):.2e}")


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tdse_figs", help="output directory")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"Output → {args.out}/")

    scene_gaussian(args.out)
    scene_harmonic(args.out)
    scene_tunneling(args.out)

    print("\nAll figures saved.")
    if args.show:
        import subprocess
        for f in sorted(os.listdir(args.out)):
            if f.endswith(".png"):
                subprocess.Popen(["xdg-open", os.path.join(args.out, f)])
