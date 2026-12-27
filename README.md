# Non-Commutative Zeroth-Order Optimization

MATLAB code, worked examples, and a step-by-step tutorial accompanying the paper:

> **A Non-Commutative Map Approach to Zeroth-Order Optimization with Exponential Convergence for Higher-Order Nonquadratic Objectives**  
> Hesham Abdelfattah, Victoria Grushkovskaya, and Sameh A. Eisa (2026)

## Overview

This repository provides a deterministic, discrete-time, zeroth-order (derivative-free) optimization algorithm for smooth unconstrained minimization problems

    min  J(x)   over x in R^n

around higher-order flat-bottomed minima where `J(x) - J(x*)` behaves like `||x - x*||^m` for an even degree `m >= 2`. When `m >= 4`, both the gradient and the Hessian vanish at `x*`. The nested non-commutative Heun method approximates `(m-1)`th-order directional derivatives using only scalar evaluations of `J(x)` and `O(n)` dynamic state memory (via a resettable cycle-average accumulator), restoring a locally exponential (linear) convergence rate without computing derivatives or solving inner subproblems.

The repository includes:
- A plain-language mathematical tutorial (`tutorial.pdf`, source: `walkthrough.tex`) showing how the switching tables, Heun updates, cycle averaging, and directional stencils work by hand.
- Three self-contained beginner MATLAB examples (`examples/`).
- Core MATLAB solver functions and all scripts needed to reproduce the paper's figures and tables (`codes/`).

## Repository Contents

Recommended folder layout:

```text
NonCommutative_ZerothOrderOptimization/
├── README.md
├── tutorial.pdf
├── walkthrough.tex
├── examples/
│   ├── example_1d_m4.m
│   ├── example_1d_m6.m
│   └── example_2d_m4.m
└── codes/
    ├── build_commutator_table.m
    ├── run_noncommutative_opt.m
    ├── apply_nsf_axes_style.m
    ├── export_paper_fig.m
    ├── plot_nsf_trajectory.m
    ├── plot_fig2_m4_convergence.m
    ├── plot_1d_benchmarks_1x2.m
    ├── plot_fig4_tensor_x4.m
    ├── demo_highdim_m4_vs_tensor.m
    ├── demo_2D_m4_direction_comparison.m
    ├── demo_unknown_m_chebyshev.m
    ├── demo_SIOPT_reversibility_and_spherical_2D.m
    ├── demo_1D_m4_quartic.m
    ├── demo_1D_m4_convergence_and_zigzag.m
    ├── demo_1D_m6.m
    ├── demo_1D_m8_octic.m
    ├── demo_1D_m10_decic.m
    ├── demo_1D_m4_vs_tensor_x4.m
    └── demo_2D_m4_coupled_quartic.m
```

### Tutorial and Beginner Examples

| File | Description |
| :--- | :--- |
| `tutorial.pdf` (source: `walkthrough.tex`) | Step-by-step tutorial from switching tables to R^n optimization, including worked hand calculations. |
| `examples/example_1d_m4.m` | 1D quartic (`m = 4`) with nonzero minimum `J(x*) = 2`, compared against the analytical `J^(3)` flow. |
| `examples/example_1d_m6.m` | 1D sextic (`m = 6`) with nonzero minimum `J(x*) = 4`, compared against the analytical `J^(5)` flow. |
| `examples/example_2d_m4.m` | 2D coupled quartic (`m = 4`) with order-4 isotropic probing `W_sph` vs. `m = 2` (`I_2`). |

### Core MATLAB Functions (`codes/`)

| File | Description |
| :--- | :--- |
| `build_commutator_table.m` | Builds the recursive centered switching table `P_{m-1}`, sign-paired table `P_{m-1}^sym`, and merged table `P_bar_{m-1}^sym` for any even `m >= 2`. |
| `run_noncommutative_opt.m` | Executes Algorithm 4.1 in R^n with an exact `O(n)` resettable cycle accumulator (`'RecordStage', false` for minimal memory; optional Kahan summation for high orders such as `m = 10`). |
| `apply_nsf_axes_style.m` | Applies consistent figure typography (minimum 20 pt font size and thick line styles). |
| `export_paper_fig.m` | Exports figures at fixed physical dimensions and 300 DPI. |
| `plot_nsf_trajectory.m` | Helper for plotting raw and filtered trajectories. |

### Paper Benchmarks and Figures (`codes/`)

| Script | Paper Output |
| :--- | :--- |
| `plot_fig2_m4_convergence.m` | Figure 2: 1D `m = 4` raw trajectory vs. moving-average output (full run and 4-cycle zoom). |
| `plot_1d_benchmarks_1x2.m` | Figure 3 and Table 2: 1D benchmarks for `m = 4, 6, 8, 10` vs. analytical `J^(m-1)` flow and `m = 2` baseline. |
| `plot_fig4_tensor_x4.m` | Figure 4: 1D `J(x) = x^4` comparison against model-based third-order tensor regularization (AR3). |
| `demo_highdim_m4_vs_tensor.m` | Figure 5 and Table 3: 8D coupled quartic (`J* = 5`) vs. `m = 2` and AR3, plus memory scaling (`n` in `[2, 64]`). |
| `demo_2D_m4_direction_comparison.m` | Figure 6 and Table 2: 2D coupled quartic `J_A(x)` comparing coordinate axes `I_2` vs. isotropic `W_sph`. |
| `demo_unknown_m_chebyshev.m` | Figure 7: Adaptive unknown-degree optimization (Algorithm 6.1) in 1D (`m*` in `{2, 4, 6, 8}`) and 2D (`J_A + 3`). |
| `demo_SIOPT_reversibility_and_spherical_2D.m` | Table 2: Nonzero `J* = 5` step-size scaling verification (`m = 4, 6`) and 2D `J_A` consistency checks. |
| `demo_1D_m4_quartic.m`, `demo_1D_m4_convergence_and_zigzag.m`, `demo_1D_m6.m`, `demo_1D_m8_octic.m`, `demo_1D_m10_decic.m`, `demo_1D_m4_vs_tensor_x4.m`, `demo_2D_m4_coupled_quartic.m` | Standalone per-benchmark scripts for individual scalar and 2D test problems. |

## Quick Start

1. Read `tutorial.pdf` for a self-contained introduction to the method and its tuning rules (`beta << alpha^((m-1)/3)`).
2. Open MATLAB, navigate to the `examples/` folder, and run any beginner script (each script automatically adds `../codes` to the MATLAB path):
   ```matlab
   cd examples
   example_1d_m4
   example_1d_m6
   example_2d_m4
   ```
3. To reproduce the figures and tables from the paper, navigate to `codes/` and run any benchmark script:
   ```matlab
   cd codes
   plot_fig2_m4_convergence
   plot_1d_benchmarks_1x2
   plot_fig4_tensor_x4
   demo_highdim_m4_vs_tensor
   demo_2D_m4_direction_comparison
   demo_unknown_m_chebyshev
   demo_SIOPT_reversibility_and_spherical_2D
   ```

## Requirements

- MATLAB R2020a or later (tested on MATLAB R2026b).
- No additional MATLAB toolboxes are required.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{abdelfattah2026noncommutative,
  title  = {A Non-Commutative Map Approach to Zeroth-Order Optimization with Exponential Convergence for Higher-Order Nonquadratic Objectives},
  author = {Abdelfattah, Hesham and Grushkovskaya, Victoria and Eisa, Sameh A.},
  year   = {2026},
  note   = {Code available at \url{https://github.com/MDCL-UC/NonCommutative_ZerothOrderOptimization}}
}
```
