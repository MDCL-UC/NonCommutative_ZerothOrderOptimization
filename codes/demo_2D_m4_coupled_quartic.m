% 2D coupled quartic benchmark (m = 4): coordinate axes vs. 4-direction stencil.

clear; clc; close all;
set(0, 'DefaultFigureWindowStyle', 'docked');
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

%% 1. Problem Setup (2D Coupled Quartic-Flat Objective, m = 4)
m     = 4;
N     = m - 1;
xstar = [1.0; 1.0];
x0    = [0.0; 0.0];

J = @(x) (x(1) - 1.0).^4 + (x(1) - x(2)).^4;

% Exact leading drifts for matched reference comparisons:
% Coordinate-wise: [d^3J/dx_1^3; d^3J/dx_2^3]
drift_coord = @(x) [24.0 * (x(1) - 1.0) + 24.0 * (x(1) - x(2));
                   -24.0 * (x(1) - x(2))];

% Spherical 4-design: sum_{d=1}^4 (D_{v_d}^3 J(x)) v_d = (3/2) * grad(Delta J(x))
drift_sph4  = @(x) [36.0 * (x(1) - 1.0) + 72.0 * (x(1) - x(2));
                   -72.0 * (x(1) - x(2))];

%% 2. Algorithm Parameters & Direction Matrices
alpha = 0.12;
tau_E = alpha * ones(1, N);
tau_J = 0.15;

[P_1d, info] = build_commutator_table(tau_E, tau_J, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

s2      = 1.0 / sqrt(2.0);
V_coord = [1, 0;
           0, 1];
V_sph4  = [1, 0,  s2,  s2;
           0, 1,  s2, -s2];

N_cycles_coord = 4000;
N_cycles_sph4  = 2500;

fprintf('=== 2D Coupled Quartic Benchmark (m = 4, N = 3) ===\n');
fprintf('  1D block M_dir = %d stages,  alpha = %.4g,  tau_J = %.4g,  h_eff = %.6e\n', ...
    info.M, alpha, tau_J, info.h_eff);

%% 3. Run Both Probing Strategies
res_coord = run_noncommutative_opt(J, x0, P_1d, N_cycles_coord, ...
    'Directions', V_coord, 'Method', 'heun');
res_sph4  = run_noncommutative_opt(J, x0, P_1d, N_cycles_sph4, ...
    'Directions', V_sph4, 'Method', 'heun');

% Matched exact reference trajectories
X_ref_coord = zeros(2, N_cycles_coord + 1);
X_ref_coord(:, 1) = x0;
for k = 1:N_cycles_coord
    X_ref_coord(:, k + 1) = X_ref_coord(:, k) - info.h_eff * drift_coord(X_ref_coord(:, k));
end

X_ref_sph4 = zeros(2, N_cycles_sph4 + 1);
X_ref_sph4(:, 1) = x0;
for k = 1:N_cycles_sph4
    X_ref_sph4(:, k + 1) = X_ref_sph4(:, k) - info.h_eff * drift_sph4(X_ref_sph4(:, k));
end

%% 4. Print Numerical Diagnostics
err_coord = norm(res_coord.Y_outer(:, end) - xstar);
err_sph4  = norm(res_sph4.Y_outer(:, end)  - xstar);
fprintf('\nCoordinate-wise (M = %d, %d cycles, %d evals):\n', ...
    res_coord.M, N_cycles_coord, res_coord.n_evals);
fprintf('  Filtered y_end = [%.8f; %.8f],  ||y - x^*|| = %.3e,  max||x - x^{ref}|| = %.3e\n', ...
    res_coord.Y_outer(1, end), res_coord.Y_outer(2, end), err_coord, ...
    max(vecnorm(res_coord.X_outer - X_ref_coord, 2, 1)));

fprintf('\nSpherical 4-design (M = %d, %d cycles, %d evals):\n', ...
    res_sph4.M, N_cycles_sph4, res_sph4.n_evals);
fprintf('  Filtered y_end = [%.8f; %.8f],  ||y - x^*|| = %.3e,  max||x - x^{ref}|| = %.3e\n', ...
    res_sph4.Y_outer(1, end), res_sph4.Y_outer(2, end), err_sph4, ...
    max(vecnorm(res_sph4.X_outer - X_ref_sph4, 2, 1)));

%% 5. Figure 1: 2D NSF-Style Switching & Red Filtered Trajectory (Coordinate-Wise)
plot_nsf_trajectory(res_coord, ...
    'XStar', xstar, ...
    'ZoomCycles', 6, ...
    'Title', sprintf('2D Switching trajectory: coordinate-wise (M = %d)', res_coord.M), ...
    'StateLabels', {'x_1', 'x_2'}, ...
    'FontSize', 14, ...
    'LegendLoc', 'southeast');

%% 6. Figure 2: Filtered Outer Iterates vs. Matched Exact Reference
fig2 = figure('Color', 'w');

ax2a = subplot(1, 2, 1); hold(ax2a, 'on');
plot(ax2a, 0:N_cycles_coord, res_coord.Y_outer(1, :), '-', 'Color', [0.00, 0.447, 0.741], ...
    'LineWidth', 3.0, 'DisplayName', 'y_{1,k} (filtered)');
plot(ax2a, 0:N_cycles_coord, res_coord.Y_outer(2, :), '-', 'Color', [0.90, 0.08, 0.08], ...
    'LineWidth', 3.0, 'DisplayName', 'y_{2,k} (filtered)');
plot(ax2a, 0:N_cycles_coord, X_ref_coord(1, :), 'k--', 'LineWidth', 2.4, ...
    'DisplayName', 'x_{1,k}^{ref} (\partial^3 J)');
plot(ax2a, 0:N_cycles_coord, X_ref_coord(2, :), 'm:', 'LineWidth', 2.6, ...
    'DisplayName', 'x_{2,k}^{ref} (\partial^3 J)');
yline(ax2a, 1.0, '--', 'Color', [0.10, 0.72, 0.10], 'LineWidth', 2.0, 'DisplayName', 'x^* = (1,1)');
xlabel(ax2a, 'Outer cycle k'); ylabel(ax2a, 'States x_1, x_2');
title(ax2a, sprintf('Coordinate-wise probing (M = %d)', res_coord.M), 'FontWeight', 'bold');
ylim(ax2a, [-0.08, 1.12]);
apply_nsf_axes_style(ax2a, 'FontSize', 13, 'LegendLocation', 'southeast');

ax2b = subplot(1, 2, 2); hold(ax2b, 'on');
plot(ax2b, 0:N_cycles_sph4, res_sph4.Y_outer(1, :), '-', 'Color', [0.00, 0.447, 0.741], ...
    'LineWidth', 3.0, 'DisplayName', 'y_{1,k} (filtered)');
plot(ax2b, 0:N_cycles_sph4, res_sph4.Y_outer(2, :), '-', 'Color', [0.90, 0.08, 0.08], ...
    'LineWidth', 3.0, 'DisplayName', 'y_{2,k} (filtered)');
plot(ax2b, 0:N_cycles_sph4, X_ref_sph4(1, :), 'k--', 'LineWidth', 2.4, ...
    'DisplayName', 'x_{1,k}^{ref} (3/2 \nabla\Delta J)');
plot(ax2b, 0:N_cycles_sph4, X_ref_sph4(2, :), 'm:', 'LineWidth', 2.6, ...
    'DisplayName', 'x_{2,k}^{ref} (3/2 \nabla\Delta J)');
yline(ax2b, 1.0, '--', 'Color', [0.10, 0.72, 0.10], 'LineWidth', 2.0, 'DisplayName', 'x^* = (1,1)');
xlabel(ax2b, 'Outer cycle k'); ylabel(ax2b, 'States x_1, x_2');
title(ax2b, sprintf('Spherical 4-design probing (M = %d)', res_sph4.M), 'FontWeight', 'bold');
ylim(ax2b, [-0.08, 1.12]);
apply_nsf_axes_style(ax2b, 'FontSize', 13, 'LegendLocation', 'southeast');

%% 7. Figure 3: Semilog Objective Decay |J(y_k) - J(x^*)|
J_coord     = (res_coord.Y_outer(1, :) - 1).^4 + (res_coord.Y_outer(1, :) - res_coord.Y_outer(2, :)).^4;
J_ref_coord = (X_ref_coord(1, :)       - 1).^4 + (X_ref_coord(1, :)       - X_ref_coord(2, :)).^4;
J_sph4      = (res_sph4.Y_outer(1, :)  - 1).^4 + (res_sph4.Y_outer(1, :)  - res_sph4.Y_outer(2, :)).^4;
J_ref_sph4  = (X_ref_sph4(1, :)        - 1).^4 + (X_ref_sph4(1, :)        - X_ref_sph4(2, :)).^4;

fig3 = figure('Color', 'w');
ax3  = axes(fig3);
semilogy(ax3, 0:N_cycles_coord, max(J_coord, 1e-22), '-', 'Color', [0.00, 0.447, 0.741], ...
    'LineWidth', 2.8, 'DisplayName', 'Coordinate-wise (filtered y_k)'); hold(ax3, 'on');
semilogy(ax3, 0:N_cycles_coord, max(J_ref_coord, 1e-22), '--', 'Color', [0.25, 0.25, 0.25], ...
    'LineWidth', 2.4, 'DisplayName', 'Coordinate-wise matched reference');
semilogy(ax3, 0:N_cycles_sph4, max(J_sph4, 1e-22), '-', 'Color', [0.90, 0.08, 0.08], ...
    'LineWidth', 3.0, 'DisplayName', 'Spherical 4-design (filtered y_k)');
semilogy(ax3, 0:N_cycles_sph4, max(J_ref_sph4, 1e-22), 'k:', 'LineWidth', 2.6, ...
    'DisplayName', 'Spherical 4-design matched reference');
xlabel(ax3, 'Outer cycle k');
ylabel(ax3, '|J(y_k) - J(x^*)|');
title(ax3, '2D objective decay: J(x_1, x_2) = (x_1 - 1)^4 + (x_1 - x_2)^4', 'FontWeight', 'bold');
apply_nsf_axes_style(ax3, 'FontSize', 14, 'LegendLocation', 'northeast');

%% 8. Figure 4: 3D Surface and Optimization Trajectory
fig4 = figure('Color', 'w');
ax4  = axes(fig4); hold(ax4, 'on');
[X1_g, X2_g] = meshgrid(linspace(-0.20, 1.25, 45), linspace(-0.20, 1.25, 45));
J_g = (X1_g - 1.0).^4 + (X1_g - X2_g).^4;

mesh(ax4, X1_g, X2_g, J_g, 'EdgeAlpha', 0.35, 'FaceAlpha', 0.15, 'HandleVisibility', 'off');
colormap(ax4, parula);

J_stage_tr = (res_sph4.X_stage(1, :) - 1.0).^4 + (res_sph4.X_stage(1, :) - res_sph4.X_stage(2, :)).^4;
plot3(ax4, res_sph4.X_stage(1, :), res_sph4.X_stage(2, :), J_stage_tr, '-', ...
    'Color', [0.00, 0.447, 0.741], 'LineWidth', 1.4, 'DisplayName', 'Switching trajectory x_l');
plot3(ax4, res_sph4.Y_outer(1, :), res_sph4.Y_outer(2, :), J_sph4, '-', ...
    'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.5, 'DisplayName', 'Filtered trajectory y_k');
plot3(ax4, x0(1), x0(2), J(x0), 'ko', 'MarkerSize', 10, 'MarkerFaceColor', 'k', ...
    'DisplayName', 'Initial x_0 = (0, 0)');
plot3(ax4, xstar(1), xstar(2), J(xstar), 'go', 'MarkerSize', 10, 'MarkerFaceColor', [0.10, 0.72, 0.10], ...
    'DisplayName', 'Minimum x^* = (1, 1)');

xlabel(ax4, 'x_1'); ylabel(ax4, 'x_2'); zlabel(ax4, 'J(x_1, x_2)');
title(ax4, '3D trajectory on flat quartic surface (spherical 4-design)', 'FontWeight', 'bold');
view(ax4, [-135, 30]);
grid(ax4, 'on'); box(ax4, 'on');
set(ax4, 'FontSize', 13, 'LineWidth', 1.2);
legend(ax4, 'Location', 'northeast', 'Box', 'on', 'Color', 'w', 'LineWidth', 1.0);
