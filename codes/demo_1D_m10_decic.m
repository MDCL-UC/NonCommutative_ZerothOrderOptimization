% 1D tenth-order benchmark (m = 10, M = 2049, Kahan summation).

clear; clc; close all;
set(0, 'DefaultFigureWindowStyle', 'docked');
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

%% 1. Problem Setup (Tenth-Order Flat Objective, m = 10)
m     = 10;
N     = m - 1;
kappa = 1.0;
xstar = 0.5;
x0    = 1.0;

% Tenth-order flat polynomial: J(x) = kappa^10 * (x - x^*)^10
% Exact 9th derivative: 10! * kappa^10 * (x - x^*) = 3628800 * kappa^10 * (x - x^*)
J  = @(x) kappa^10 * (x - xstar).^10;
J9 = @(x) 3628800 * kappa^10 * (x - xstar);

%% 2. Algorithm Parameters (True Single-Loop Option A + Asymmetric Option (i))
alpha    = 0.18;                 % Exploration pulse scale for E = d/dx
tau_E    = alpha * ones(1, N);   % [tau_1, ..., tau_9]
tau_J    = 0.005;                % Independent pulse scale beta for D_J = -J*d/dx
N_cycles = 1400;

[P, info] = build_commutator_table(tau_E, tau_J, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

fprintf('=== 1D Tenth-Order Flat Benchmark (m = %d, N = %d) ===\n', m, N);
fprintf('  Stages/cycle M = %d  (%d J-evals/cycle under Heun)\n', info.M, info.n_evals_heun);
fprintf('  alpha          = %.4g (equal scales),  tau_J = %.4g\n', alpha, tau_J);
fprintf('  Exact h_eff    = %.6e  (kappa_H = %.1f, end_shift = %.1e, mean_shift = %.1e)\n', ...
    info.h_eff, info.kappa_H, info.end_shift, info.mean_shift);

%% 3. Run Single-Loop Non-Commutative Heun Optimizer (m = 10, Kahan enabled)
res = run_noncommutative_opt(J, x0, P, N_cycles, 'Method', 'heun', 'Kahan', true);

% Matched exact J^{(9)} reference recursion: x_{k+1} = x_k - h_eff * J^{(9)}(x_k)
X_ref = zeros(1, N_cycles + 1);
X_ref(1) = x0;
for k = 1:N_cycles
    X_ref(k + 1) = X_ref(k) - info.h_eff * J9(X_ref(k));
end

%% 4. Print Numerical Diagnostics
max_ref_diff = max(abs(res.Y_outer - X_ref));
fprintf('\nResults after %d outer cycles (%d total J-evaluations):\n', N_cycles, res.n_evals);
fprintf('  Filtered y_end = %.10f  (|y - x^*| = %.3e, |dJ| = %.3e)\n', ...
    res.Y_outer(end), abs(res.Y_outer(end) - xstar), abs(J(res.Y_outer(end)) - J(xstar)));
fprintf('  Raw      x_end = %.10f  (max |y_k - x_k^{ref}| = %.3e)\n', ...
    res.X_outer(end), max_ref_diff);

%% 5. Figure 1: NSF-Style Switching & Filtered Trajectory (Full + Zoomed)
plot_nsf_trajectory(res, ...
    'XStar', xstar, ...
    'ZoomCycles', 2, ...
    'Title', sprintf('Nested Heun switching trajectory (m = 10, M = %d)', info.M), ...
    'FontSize', 14, ...
    'LegendLoc', 'northeast');

%% 6. Figure 2: Filtered Outer Iterates vs. Matched Exact J^{(9)} Reference
cyc_axis = 0:N_cycles;
fig2 = figure('Color', 'w');
ax2  = axes(fig2); hold(ax2, 'on');
plot(ax2, cyc_axis, res.Y_outer, '-', 'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Proposed m = 10 (filtered y_k)');
plot(ax2, cyc_axis, res.X_outer, ':', 'Color', [0.00, 0.447, 0.741], 'LineWidth', 2.4, ...
    'DisplayName', 'Proposed m = 10 (cycle-end x_k)');
plot(ax2, cyc_axis, X_ref, 'k--', 'LineWidth', 2.4, ...
    'DisplayName', 'Matched exact J^{(9)} flow');
yline(ax2, xstar, '--', 'Color', [0.10, 0.72, 0.10], 'LineWidth', 2.0, 'DisplayName', 'x^*');
xlabel(ax2, 'Outer cycle k');
ylabel(ax2, 'State');
title(ax2, 'Outer iterates on tenth-order flat objective (m = 10)', 'FontWeight', 'bold');
ylim(ax2, [0.44, 1.04]);
apply_nsf_axes_style(ax2, 'FontSize', 14, 'LegendLocation', 'northeast');

%% 7. Figure 3: Objective Decay |J(y_k) - J(x^*)|
J_star    = J(xstar);
err_J     = max(abs(J(res.Y_outer) - J_star), 1e-40);
err_J_ref = max(abs(J(X_ref)       - J_star), 1e-40);

fig3 = figure('Color', 'w');
ax3  = axes(fig3);
semilogy(ax3, cyc_axis, err_J, '-', 'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Proposed m = 10 (filtered y_k)'); hold(ax3, 'on');
semilogy(ax3, cyc_axis, err_J_ref, 'k--', 'LineWidth', 2.4, ...
    'DisplayName', 'Matched exact J^{(9)} flow');
xlabel(ax3, 'Outer cycle k');
ylabel(ax3, '|J(y_k) - J(x^*)|');
title(ax3, 'Objective decay on tenth-order flat objective (m = 10)', 'FontWeight', 'bold');
apply_nsf_axes_style(ax3, 'FontSize', 14, 'LegendLocation', 'northeast');
