"""
experiment_02_tdse_gaussian.py
=================================
TDSE PINN — Free Gaussian Wave Packet (V=0)
Validation target: exact spreading Gaussian solution.

Equation (hbar=m=1, V=0):
    i ∂_t ψ = -½ ∂_xx ψ
Decomposed into two real PDEs:
    ∂_t ψ_R = -½ ∂_xx ψ_I      (r_R = 0)
    ∂_t ψ_I = +½ ∂_xx ψ_R      (r_I = 0)

Two variants trained and compared:
  - "soft":  soft IC penalty (λ_ic * L_ic)
  - "hard":  hard IC ansatz  ψ_θ(x,t) = ψ₀(x) + t · e^{-x²/(2σ_e²)} · N_θ(x,t)

Graphs produced:
  (a) |ψ(x,t)|² heatmap — PINN vs exact, + 4 time snapshots
  (b) N(t) = ∫|ψ|²dx vs t — soft vs hard
  (c) <H>(t) = ∫(½|∂_x ψ|² + V|ψ|²)dx vs t
  (d) ‖ψ_θ(·,t) − ψ_exact(·,t)‖₂ vs t
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os, time

# ── reproducibility ──────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. PHYSICS PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
SIGMA0 = 1.0       # initial packet width
K0     = 1.0       # initial mean momentum
X_LO   = -8.0
X_HI   =  8.0
T_MAX  =  2.0

# Training collocation counts
N_COLL = 4000      # interior
N_IC   = 500       # initial condition
N_BC   = 200       # boundary (per side)
N_NORM = 100       # time points for norm diagnostic during training

# Optimisation
N_STEPS = 8000
LR      = 1e-3
HIDDEN  = 64
DEPTH   = 4        # hidden layers

# Penalty weights (soft variant)
LAMBDA_IC   = 100.0
LAMBDA_BC   = 10.0
LAMBDA_NORM = 10.0

# Hard ansatz envelope
SIGMA_ENV = 3.0 * SIGMA0

# Evaluation
N_EVAL_X = 200
N_EVAL_T = 150


# ─────────────────────────────────────────────────────────────────────────────
# 2. EXACT SOLUTION
# ─────────────────────────────────────────────────────────────────────────────
def sigma_t(t):
    """Gaussian width at time t (as numpy or torch scalar/array)."""
    return SIGMA0 * (1 + (t / SIGMA0**2)**2)**0.5


def psi_exact(x, t):
    """
    Exact free Gaussian:
      ψ(x,t) = (πσ₀²)^{-1/4} / sqrt(1 + it/σ₀²)
              · exp(-(x-k₀t)² / (2σ₀²(1+it/σ₀²)) + ik₀x - ik₀²t/2)
    Returns (psi_R, psi_I) as torch tensors.
    Works with x, t as 1-D tensors of the same shape.
    """
    denom = 1.0 + 1j * (t / SIGMA0**2)               # complex
    norm  = (np.pi * SIGMA0**2)**(-0.25) / torch.sqrt(
                (1 + (t/SIGMA0**2)**2)**0.5            # |denom|
            ).to(dtype=torch.complex128)
    # build complex x, t
    xc = x.to(dtype=torch.complex128)
    tc = t.to(dtype=torch.complex128)
    phase_env  = -(xc - K0*tc)**2 / (2*SIGMA0**2 * (1 + 1j*(tc/SIGMA0**2)))
    phase_osc  = 1j*K0*xc - 1j*0.5*K0**2*tc
    # (πσ₀²)^{-1/4}
    prefactor  = torch.tensor((np.pi * SIGMA0**2)**(-0.25),
                              dtype=torch.complex128, device=x.device)
    sqrt_denom = torch.sqrt(1 + 1j*(tc/SIGMA0**2))
    psi        = (prefactor / sqrt_denom) * torch.exp(phase_env + phase_osc)
    return psi.real.float(), psi.imag.float()


def psi0_exact(x):
    """Initial condition ψ₀(x) = (πσ₀²)^{-1/4} exp(-x²/(2σ₀²) + ik₀x)."""
    t0 = torch.zeros_like(x)
    return psi_exact(x, t0)


def density_exact(x_np, t_np):
    """Return |ψ|² on numpy meshgrid for plotting."""
    sig = sigma_t(t_np)  # shape (Nt,)
    x2  = (x_np[:, None] - K0*t_np[None, :])**2  # (Nx, Nt)
    sig2 = sig[None, :]**2
    return (np.pi * sig2)**(-0.5) * np.exp(-x2 / sig2)


# ─────────────────────────────────────────────────────────────────────────────
# 3. NETWORK ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    """4-hidden-layer tanh MLP, maps (x,t) -> (ψ_R, ψ_I)."""
    def __init__(self, hidden=HIDDEN, depth=DEPTH):
        super().__init__()
        layers = [nn.Linear(2, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        inp = torch.cat([x, t], dim=-1)
        return self.net(inp)   # shape (..., 2)


# ─────────────────────────────────────────────────────────────────────────────
# 4. PINN VARIANTS
# ─────────────────────────────────────────────────────────────────────────────
class SoftPINN(nn.Module):
    """Standard PINN: no architectural constraint; uses soft IC/norm penalties."""
    def __init__(self):
        super().__init__()
        self.net = MLP()

    def forward(self, x, t):
        out = self.net(x, t)
        return out[:, 0:1], out[:, 1:2]   # psi_R, psi_I


class HardPINN(nn.Module):
    """Hard IC ansatz: ψ_θ(x,t) = ψ₀(x) + t · e^{-x²/(2σ_e²)} · N_θ(x,t)."""
    def __init__(self):
        super().__init__()
        self.net = MLP()
        self.sigma_env = SIGMA_ENV

    def forward(self, x, t):
        psi0_R, psi0_I = psi0_exact(x)
        env = torch.exp(-x**2 / (2*self.sigma_env**2))
        out = self.net(x, t)
        delta_R = t * env * out[:, 0:1]
        delta_I = t * env * out[:, 1:2]
        return psi0_R + delta_R, psi0_I + delta_I


# ─────────────────────────────────────────────────────────────────────────────
# 5. LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def pde_residuals(model, x_c, t_c):
    """
    Compute PDE residuals:
        r_R = ∂_t ψ_R + ½ ∂_xx ψ_I
        r_I = ∂_t ψ_I - ½ ∂_xx ψ_R
    Uses autograd for all derivatives.
    """
    x_c.requires_grad_(True)
    t_c.requires_grad_(True)
    pR, pI = model(x_c, t_c)

    # First derivatives via autograd
    def grad1(f, v):
        return torch.autograd.grad(f.sum(), v,
                                   create_graph=True, retain_graph=True)[0]

    pR_t = grad1(pR, t_c)
    pI_t = grad1(pI, t_c)
    pR_x = grad1(pR, x_c)
    pI_x = grad1(pI, x_c)

    # Second spatial derivatives
    pR_xx = grad1(pR_x, x_c)
    pI_xx = grad1(pI_x, x_c)

    r_R = pR_t + 0.5 * pI_xx   # ∂_t ψ_R = -½ ∂_xx ψ_I  ↔ r_R = 0
    r_I = pI_t - 0.5 * pR_xx   # ∂_t ψ_I = +½ ∂_xx ψ_R  ↔ r_I = 0

    return r_R, r_I


def total_loss(model, x_c, t_c, x_ic, x_bc, t_bc, x_norm, t_norm,
               use_soft_ic=True, use_norm=True):
    """
    L_total = L_pde + λ_ic * L_ic + λ_bc * L_bc [+ λ_norm * L_norm]
    L_pde  = mean(r_R² + r_I²)
    L_ic   = mean(|ψ_θ(x,0) - ψ₀(x)|²)      [only for soft PINN]
    L_bc   = mean(|ψ_θ(±L, t)|²)
    L_norm = mean((∫|ψ|²dx - 1)²)             [quadrature over x_norm]
    """
    r_R, r_I = pde_residuals(model, x_c, t_c)
    L_pde = (r_R**2 + r_I**2).mean()

    losses = {"pde": L_pde.item()}
    total  = L_pde

    if use_soft_ic:
        t0 = torch.zeros_like(x_ic)
        pR0, pI0 = model(x_ic, t0)
        ex_R, ex_I = psi0_exact(x_ic)
        L_ic = ((pR0 - ex_R)**2 + (pI0 - ex_I)**2).mean()
        total = total + LAMBDA_IC * L_ic
        losses["ic"] = L_ic.item()

    # Boundary (both sides)
    pR_bc, pI_bc = model(x_bc, t_bc)
    L_bc = (pR_bc**2 + pI_bc**2).mean()
    total = total + LAMBDA_BC * L_bc
    losses["bc"] = L_bc.item()

    if use_norm:
        # Trapezoidal norm along x for each t
        # x_norm shape (Nx_norm, 1), t_norm shape (Nt_norm, 1)
        Nx  = x_norm.shape[0]
        Nt  = t_norm.shape[0]
        # expand to (Nx*Nt, 1)
        xx  = x_norm.repeat(Nt, 1)   # (Nx*Nt, 1)
        tt  = t_norm.repeat_interleave(Nx, dim=0)
        pRn, pIn = model(xx, tt)
        density = pRn**2 + pIn**2
        density = density.view(Nt, Nx)
        # trapezoidal: Δx constant
        dx = (X_HI - X_LO) / (Nx - 1)
        norms = torch.trapezoid(density, dx=dx, dim=1)   # (Nt,)
        L_norm = ((norms - 1.0)**2).mean()
        total  = total + LAMBDA_NORM * L_norm
        losses["norm"] = L_norm.item()

    losses["total"] = total.item()
    return total, losses


# ─────────────────────────────────────────────────────────────────────────────
# 6. TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def sample_collocation():
    """Sample interior, IC, BC, and norm-diagnostic points."""
    x_c  = (torch.rand(N_COLL, 1) * (X_HI - X_LO) + X_LO).to(device)
    t_c  = (torch.rand(N_COLL, 1) * T_MAX).to(device)
    x_ic = (torch.rand(N_IC, 1)   * (X_HI - X_LO) + X_LO).to(device)
    # boundary: x = ±L, random t
    t_bc = (torch.rand(N_BC, 1) * T_MAX).to(device)
    x_lo = torch.full((N_BC, 1), X_LO, device=device)
    x_hi = torch.full((N_BC, 1), X_HI, device=device)
    x_bc = torch.cat([x_lo, x_hi], dim=0)
    t_bc = torch.cat([t_bc, t_bc],  dim=0)
    # norm quadrature points
    x_norm = torch.linspace(X_LO, X_HI, 150, device=device).unsqueeze(1)
    t_norm = torch.linspace(0, T_MAX, N_NORM, device=device).unsqueeze(1)
    return x_c, t_c, x_ic, x_bc, t_bc, x_norm, t_norm


def train(model, use_soft_ic, label):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, N_STEPS)
    history = {"total": [], "pde": []}
    t0_wall = time.time()
    print(f"\n{'='*55}")
    print(f"Training [{label}] — {N_STEPS} steps, lr={LR}")
    print(f"{'='*55}")
    for step in range(1, N_STEPS + 1):
        x_c, t_c, x_ic, x_bc, t_bc, x_norm, t_norm = sample_collocation()
        optimizer.zero_grad()
        loss, losses = total_loss(model, x_c, t_c, x_ic, x_bc, t_bc,
                                  x_norm, t_norm, use_soft_ic=use_soft_ic,
                                  use_norm=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        history["total"].append(losses["total"])
        history["pde"].append(losses["pde"])
        if step % 1000 == 0 or step == 1:
            elapsed = time.time() - t0_wall
            msg = (f"  Step {step:5d}/{N_STEPS} | "
                   f"total={losses['total']:.4e} | "
                   f"pde={losses['pde']:.4e} | "
                   f"bc={losses['bc']:.4e} | "
                   f"t={elapsed:.1f}s")
            if "ic" in losses:
                msg += f" | ic={losses['ic']:.4e}"
            if "norm" in losses:
                msg += f" | norm={losses['norm']:.4e}"
            print(msg)
    print(f"  Done in {time.time()-t0_wall:.1f}s")
    return history


# ─────────────────────────────────────────────────────────────────────────────
# 7. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, t_vals):
    """
    Returns dict with arrays for each t in t_vals:
      - density  : |ψ_θ|² on (x_eval,)
      - norm     : N(t)
      - energy   : <H>(t) = ∫ ½|∂_x ψ|² dx   (V=0)
      - err_L2   : ‖ψ_θ - ψ_exact‖₂
    Also returns x_eval and full density grid (Nx, Nt).
    """
    x_eval = torch.linspace(X_LO, X_HI, N_EVAL_X, device=device)
    dx     = (X_HI - X_LO) / (N_EVAL_X - 1)

    norms, energies, errors = [], [], []
    density_grid = np.zeros((N_EVAL_X, len(t_vals)))

    for j, tv in enumerate(t_vals):
        t_arr = torch.full((N_EVAL_X, 1), tv, device=device)
        x_arr = x_eval.unsqueeze(1)
        x_arr.requires_grad_(True)

        pR, pI = model(x_arr, t_arr)

        # density
        rho = (pR**2 + pI**2).squeeze().detach().cpu().numpy()
        density_grid[:, j] = rho

        # norm (trapz)
        rho_t = torch.from_numpy(rho).to(device)
        N_t   = torch.trapezoid(rho_t, dx=dx).item()
        norms.append(N_t)

        # energy <H> = ∫ ½|∂_x ψ|² dx   (kinetic only, V=0)
        pR_x = torch.autograd.grad(pR.sum(), x_arr,
                                   create_graph=False, retain_graph=True)[0]
        pI_x = torch.autograd.grad(pI.sum(), x_arr,
                                   create_graph=False)[0]
        kinetic = 0.5 * (pR_x**2 + pI_x**2).squeeze().detach()
        energy  = torch.trapezoid(kinetic, dx=dx).item()
        energies.append(energy)

        # L2 error
        t_e = torch.full((N_EVAL_X,), tv, device=device)
        ex_R, ex_I = psi_exact(x_eval, t_e)
        err_R = (pR.squeeze().detach() - ex_R)**2
        err_I = (pI.squeeze().detach() - ex_I)**2
        err   = torch.sqrt(torch.trapezoid(err_R + err_I, dx=dx)).item()
        errors.append(err)

    return {
        "x"        : x_eval.cpu().numpy(),
        "density"  : density_grid,
        "norms"    : np.array(norms),
        "energies" : np.array(energies),
        "errors"   : np.array(errors),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. PLOTTING
# ─────────────────────────────────────────────────────────────────────────────
def make_plots(results_soft, results_hard, t_vals, out_dir="."):
    os.makedirs(out_dir, exist_ok=True)
    x_np  = results_soft["x"]
    t_np  = t_vals
    x_grid, t_grid = np.meshgrid(x_np, t_np, indexing="ij")  # (Nx, Nt)

    exact_grid = density_exact(x_np, t_np)     # (Nx, Nt)
    snap_times = [0.0, 0.5, 1.0, 2.0]
    snap_idx   = [np.argmin(np.abs(t_np - s)) for s in snap_times]

    # ── Figure (a): heatmaps + snapshots ─────────────────────────────────────
    fig = plt.figure(figsize=(16, 10))
    gs  = GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    vmax = float(exact_grid.max())

    def heatmap(ax, data, title):
        im = ax.pcolormesh(t_grid, x_grid, data,
                           cmap="inferno", vmin=0, vmax=vmax, shading="auto")
        plt.colorbar(im, ax=ax, label=r"$|\psi|^2$")
        ax.set_xlabel("t"); ax.set_ylabel("x")
        ax.set_title(title)

    ax0 = fig.add_subplot(gs[0, 0]); heatmap(ax0, results_soft["density"], "(a) PINN soft IC — $|\\psi|^2$")
    ax1 = fig.add_subplot(gs[0, 1]); heatmap(ax1, results_hard["density"], "(a) PINN hard IC — $|\\psi|^2$")
    ax2 = fig.add_subplot(gs[0, 2]); heatmap(ax2, exact_grid, "(a) Exact — $|\\psi|^2$")

    ax3 = fig.add_subplot(gs[1, :])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ii, si in enumerate(snap_idx):
        tv_val = t_np[si]
        ax3.plot(x_np, exact_grid[:, si], color=colors[ii],
                 lw=2.0, label=f"exact t={tv_val:.1f}")
        ax3.plot(x_np, results_soft["density"][:, si], "--",
                 color=colors[ii], lw=1.5, label=f"soft t={tv_val:.1f}")
        ax3.plot(x_np, results_hard["density"][:, si], ":",
                 color=colors[ii], lw=1.5, label=f"hard t={tv_val:.1f}")
    ax3.set_xlabel("x"); ax3.set_ylabel(r"$|\psi(x,t)|^2$")
    ax3.set_title("(a) Snapshots: exact (—) vs soft (- -) vs hard (·····)")
    ax3.legend(fontsize=7, ncol=4)
    plt.savefig(os.path.join(out_dir, "fig_a_density.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig_a_density.png")

    # ── Figure (b): N(t) ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(1.0, color="k", lw=1.5, ls="--", label="exact N=1")
    ax.plot(t_np, results_soft["norms"], color="#1f77b4", lw=2,
            label="soft IC + soft norm penalty")
    ax.plot(t_np, results_hard["norms"], color="#ff7f0e", lw=2,
            label="hard IC + soft norm penalty")
    ax.set_xlabel("t"); ax.set_ylabel(r"$N(t) = \int|\psi|^2\,dx$")
    ax.set_title("(b) Norm N(t) — unitarity check")
    ax.legend(); ax.grid(alpha=0.3)
    plt.savefig(os.path.join(out_dir, "fig_b_norm.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig_b_norm.png")

    # ── Figure (c): <H>(t) ────────────────────────────────────────────────────
    E_exact = 0.5 * K0**2 + 0.25 / SIGMA0**2    # k₀²/2 + 1/(4σ₀²)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(E_exact, color="k", lw=1.5, ls="--",
               label=f"exact $\\langle H\\rangle={E_exact:.4f}$")
    ax.plot(t_np, results_soft["energies"], color="#1f77b4", lw=2, label="soft IC")
    ax.plot(t_np, results_hard["energies"], color="#ff7f0e", lw=2, label="hard IC")
    ax.set_xlabel("t"); ax.set_ylabel(r"$\langle\hat{H}\rangle(t)$")
    ax.set_title("(c) Energy conservation")
    ax.legend(); ax.grid(alpha=0.3)
    plt.savefig(os.path.join(out_dir, "fig_c_energy.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig_c_energy.png")

    # ── Figure (d): L2 error ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(t_np, results_soft["errors"], color="#1f77b4", lw=2, label="soft IC")
    ax.semilogy(t_np, results_hard["errors"], color="#ff7f0e", lw=2, label="hard IC")
    ax.set_xlabel("t"); ax.set_ylabel(r"$\|\psi_\theta(\cdot,t) - \psi_\mathrm{exact}(\cdot,t)\|_2$")
    ax.set_title("(d) $L^2$ error vs. time")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    plt.savefig(os.path.join(out_dir, "fig_d_error.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved fig_d_error.png")

    # ── Training summary table ────────────────────────────────────────────────
    print("\n" + "="*55)
    print("DIAGNOSTICS SUMMARY (t=2.0)")
    print("="*55)
    for label, res in [("Soft IC", results_soft), ("Hard IC", results_hard)]:
        last = -1
        print(f"\n  [{label}]")
        print(f"    N(t=2.0)       = {res['norms'][last]:.6f}  (exact: 1.0)")
        print(f"    <H>(t=2.0)     = {res['energies'][last]:.6f}  (exact: {E_exact:.6f})")
        print(f"    L2 err(t=2.0)  = {res['errors'][last]:.4e}")
        print(f"    max |N(t)-1|   = {np.max(np.abs(res['norms']-1.0)):.4e}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("="*55)
    print(" TDSE PINN — Free Gaussian Wave Packet")
    print(f" σ₀={SIGMA0}, k₀={K0}, x∈[{X_LO},{X_HI}], t∈[0,{T_MAX}]")
    print("="*55)

    # ── Train both variants ──────────────────────────────────────────────────
    soft_model = SoftPINN().to(device)
    hard_model = HardPINN().to(device)

    hist_soft = train(soft_model, use_soft_ic=True,  label="SOFT IC (penalty)")
    hist_hard = train(hard_model, use_soft_ic=False, label="HARD IC (ansatz)")

    # ── Evaluate on a fine t-grid ────────────────────────────────────────────
    print("\nEvaluating on fine grid...")
    t_eval = np.linspace(0.0, T_MAX, N_EVAL_T)

    soft_model.eval()
    hard_model.eval()

    results_soft = evaluate(soft_model, t_eval)
    results_hard = evaluate(hard_model, t_eval)

    # ── Save figures ─────────────────────────────────────────────────────────
    out_dir = "tdse_gaussian_figs"
    print(f"\nSaving figures to ./{out_dir}/")
    make_plots(results_soft, results_hard, t_eval, out_dir=out_dir)

    print("\nAll figures saved. Experiment complete.")


if __name__ == "__main__":
    main()
