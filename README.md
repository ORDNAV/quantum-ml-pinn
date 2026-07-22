# Physics-Informed Quantum Machine Learning — Simulations

Reference simulations and figures for a research line on **physics-informed
neural approaches to quantum dynamics** — solving the time-dependent
Schrödinger equation (TDSE) and studying where learned solvers agree with,
and diverge from, classical numerical integration.

> **Scope of this repository.** This is the *public, demonstrative* slice:
> runnable simulation code and generated figures. The full formal write-ups
> (theoretical derivations, computational-limits analysis and the neural-ODE
> bridge) are kept private while the work is in progress.

## Contents
- `experiment_01_schrodinger.py` — baseline TDSE solver
- `experiment_02_tdse_gaussian.py` — Gaussian wave-packet evolution
- `tdse_visualization.py` — figure generation
- `figures/` — heatmaps, snapshots, norm/energy conservation, error growth,
  harmonic-oscillator coherent states, and quantum tunnelling

## Run
```bash
pip install numpy scipy matplotlib
python experiment_02_tdse_gaussian.py
python tdse_visualization.py
```

## License
MIT — see [LICENSE](LICENSE).
