% 1D quartic benchmark (m = 4, M = 33).

clear; clc; close all;
set(0, 'DefaultFigureWindowStyle', 'docked');
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

%% 1. Problem Setup (Quartic-Flat Objective, m = 4)
m     = 4;
N     = m - 1;
kappa = 1.0;
xstar = 0.5;
x0    = 1.0;

% Non-polynomial quartic-flat objective:
%   J(x) = 4*(cosh(kappa*(x - x^*)) - 1)^2 = kappa^4*(x - x^*)^4 + O((x - x^*)^6)
J  = @(x) 4 * (cosh(kappa * (x - xstar)) - 1).^2;
J3 = @(x) 8 * kappa^3 * sinh(kappa * (x - xstar)) .* (4 * cosh(kappa * (x - xstar)) - 1);

% (Optional) Pure quartic polynomial:
% J  = @(x) kappa^4 * (x - xstar).^4;
% J3 = @(x) 24 * kappa^4 * (x - xstar);

%% 2. Algorithm Parameters (True Single-Loop Option A + Asymmetric Option (i))
alpha    = 0.10;                 % Exploration pulse scale for E = d/dx
tau_E    = alpha * ones(1, N);   % [tau_1, tau_2, tau_3]
tau_J    = 0.50;                 % Independent pulse scale beta for D_J = -J*d/dx
N_cycles = 1200;

[P, info] = build_commutator_table(tau_E, tau_J, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

fprintf('=== 1D Quartic-Flat Benchmark (m = %d, N = %d) ===\n', m, N);
fprintf('  Stages/cycle M = %d  (%d J-evals/cycle under Heun)\n', info.M, info.n_evals_heun);
fprintf('  tau_E          = [%.4g, %.4g, %.4g],  tau_J = %.4g\n', tau_E, tau_J);
fprintf('  Exact h_eff    = %.6e  (kappa_H = %.1f, end_shift = %.1e, mean_shift = %.1e)\n', ...
    info.h_eff, info.kappa_H, info.end_shift, info.mean_shift);

%% 3. Run Single-Loop Non-Commutative Heun Optimizer (m = 4)
res = run_noncommutative_opt(J, x0, P, N_cycles, 'Method', 'heun');

% Matched exact J^{(3)} reference recursion: x_{k+1} = x_k - h_eff * J^{(3)}(x_k)
X_ref = zeros(1, N_cycles + 1);
X_ref(1) = x0;
for k = 1:N_cycles
    X_ref(k + 1) = X_ref(k) - info.h_eff * J3(X_ref(k));
end

% First-order non-commutative map baseline (Feiling et al. 2018, m = 2)
[P_m2, ~] = build_commutator_table(alpha, tau_J, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res_m2 = run_noncommutative_opt(J, x0, P_m2, N_cycles, 'Method', 'heun');

%% 4. Print Numerical Diagnostics
max_ref_diff = max(abs(res.Y_outer - X_ref));
fprintf('\nResults after %d outer cycles (%d total J-evaluations):\n', N_cycles, res.n_evals);
fprintf('  Proposed m = 4 filtered y_end = %.10f  (|y - x^*| = %.3e, |dJ| = %.3e)\n', ...
    res.Y_outer(end), abs(res.Y_outer(end) - xstar), abs(J(res.Y_outer(end)) - J(xstar)));
fprintf('  Proposed m = 4 raw      x_end = %.10f  (max |y_k - x_k^{ref}| = %.3e)\n', ...
    res.X_outer(end), max_ref_diff);
fprintf('  Baseline m = 2 filtered y_end = %.10f  (|y - x^*| = %.3e, %d evals)\n', ...
    res_m2.Y_outer(end), abs(res_m2.Y_outer(end) - xstar), res_m2.n_evals);

%% 5. Figure 1: NSF-Style Switching & Filtered Trajectory (Full + Zoomed)
plot_nsf_trajectory(res, ...
    'XStar', xstar, ...
    'ZoomCycles', 8, ...
    'Title', sprintf('Nested Heun switching trajectory (m = 4, M = %d)', info.M), ...
    'FontSize', 14, ...
    'LegendLoc', 'northeast');

%% 6. Figure 2: Filtered Outer Iterates vs. Matched J^{(3)} Reference & m = 2 Baseline
cyc_axis = 0:N_cycles;
fig2 = figure('Color', 'w');
ax2  = axes(fig2); hold(ax2, 'on');
plot(ax2, cyc_axis, res.Y_outer, '-', 'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Proposed m = 4 (filtered y_k)');
plot(ax2, cyc_axis, X_ref, 'k--', 'LineWidth', 2.4, ...
    'DisplayName', 'Matched exact J^{(3)} flow');
plot(ax2, cyc_axis, res_m2.Y_outer, '-.', 'Color', [0.00, 0.447, 0.741], 'LineWidth', 2.6, ...
    'DisplayName', 'First-order m = 2 map (filtered)');
yline(ax2, xstar, '--', 'Color', [0.10, 0.72, 0.10], 'LineWidth', 2.0, 'DisplayName', 'x^*');
xlabel(ax2, 'Outer cycle k');
ylabel(ax2, 'State');
title(ax2, 'Outer iterates on quartic-flat objective (m = 4)', 'FontWeight', 'bold');
ylim(ax2, [0.44, 1.04]);
apply_nsf_axes_style(ax2, 'FontSize', 14, 'LegendLocation', 'northeast');

%% 7. Figure 3: Objective Decay |J(y_k) - J(x^*)| (Exponential vs. Sublinear)
J_star = J(xstar);
err_J_m4  = max(abs(J(res.Y_outer)    - J_star), 1e-32);
err_J_ref = max(abs(J(X_ref)          - J_star), 1e-32);
err_J_m2  = max(abs(J(res_m2.Y_outer) - J_star), 1e-32);

fig3 = figure('Color', 'w');
ax3  = axes(fig3);
semilogy(ax3, cyc_axis, err_J_m4, '-', 'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Proposed m = 4 (filtered y_k)'); hold(ax3, 'on');
semilogy(ax3, cyc_axis, err_J_ref, 'k--', 'LineWidth', 2.4, ...
    'DisplayName', 'Matched exact J^{(3)} flow');
semilogy(ax3, cyc_axis, err_J_m2, '-.', 'Color', [0.00, 0.447, 0.741], 'LineWidth', 2.6, ...
    'DisplayName', 'First-order m = 2 map (polynomial decay)');
xlabel(ax3, 'Outer cycle k');
ylabel(ax3, '|J(y_k) - J(x^*)|');
title(ax3, 'Objective decay on quartic-flat objective (m = 4)', 'FontWeight', 'bold');
apply_nsf_axes_style(ax3, 'FontSize', 14, 'LegendLocation', 'southwest');
