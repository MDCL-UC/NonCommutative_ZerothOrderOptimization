% Nonzero-offset step-size sweep (m = 4, 6) and 2D probing comparison on J_A.

clear; clc; close all;
set(0, 'DefaultFigureWindowStyle', 'docked');
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% EXPERIMENT A1: Log-Log Consistency Sweep at Nonzero Offset J^* = 5
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('========================================================================\n');
fprintf('EXPERIMENT A1: Single-Block Consistency Sweep at x = 1.0 with J^* = 5\n');
fprintf('========================================================================\n');

xstar = 0.5;
xp    = 1.0;

J4_off = @(x) 5.0 + 4.0 * (cosh(x - xstar) - 1.0).^2;
J4_d3  = @(x) 8.0 * sinh(x - xstar) .* (4.0 * cosh(x - xstar) - 1.0);

J6_off = @(x) 5.0 + (x - xstar).^6;
J6_d5  = @(x) 720.0 * (x - xstar);

% m = 4 consistency sweep
alphas4       = [0.16, 0.12, 0.08, 0.06, 0.04, 0.02];
err4_naive    = zeros(size(alphas4));
err4_asym     = zeros(size(alphas4));
ref4_val      = J4_d3(xp);

fprintf('\nm = 4  (J(x) = 5 + 4*(cosh(x - 0.5) - 1)^2, exact J^{(3)}(1.0) = %.6f):\n', ref4_val);
for i = 1:numel(alphas4)
    a = alphas4(i);
    % Naive equal scaling: tau_J = alpha
    [Pn, infn] = build_commutator_table(a * ones(1, 3), a, 'Variant', 'centered', 'CollapseE', true);
    rn = run_noncommutative_opt(J4_off, xp, Pn, 1, 'Method', 'heun');
    est_n = -(rn.X_outer(end) - xp) / infn.h_eff;
    err4_naive(i) = abs(est_n - ref4_val) / abs(ref4_val);

    % Asymmetric Option (i): tau_J = 0.05 * alpha^(5/3)
    b = 0.05 * a^(5/3);
    [Pa, infa] = build_commutator_table(a * ones(1, 3), b, 'Variant', 'centered', 'CollapseE', true);
    ra = run_noncommutative_opt(J4_off, xp, Pa, 1, 'Method', 'heun');
    est_a = -(ra.X_outer(end) - xp) / infa.h_eff;
    err4_asym(i) = abs(est_a - ref4_val) / abs(ref4_val);

    fprintf('  alpha = %.3f | Naive (tau_J=a) relErr = %.3e | Asym (tau_J=%.2e) relErr = %.3e\n', ...
        a, err4_naive(i), b, err4_asym(i));
end

% m = 6 consistency sweep
alphas6       = [0.20, 0.16, 0.12, 0.08, 0.06];
err6_naive    = zeros(size(alphas6));
err6_asym     = zeros(size(alphas6));
ref6_val      = J6_d5(xp);

fprintf('\nm = 6  (J(x) = 5 + (x - 0.5)^6, exact J^{(5)}(1.0) = %.6f):\n', ref6_val);
for i = 1:numel(alphas6)
    a = alphas6(i);
    [Pn, infn] = build_commutator_table(a * ones(1, 5), a, 'Variant', 'centered', 'CollapseE', true);
    rn = run_noncommutative_opt(J6_off, xp, Pn, 1, 'Method', 'heun');
    est_n = -(rn.X_outer(end) - xp) / infn.h_eff;
    err6_naive(i) = abs(est_n - ref6_val) / abs(ref6_val);

    b = 0.20 * a^(7/3);
    [Pa, infa] = build_commutator_table(a * ones(1, 5), b, 'Variant', 'centered', 'CollapseE', true);
    ra = run_noncommutative_opt(J6_off, xp, Pa, 1, 'Method', 'heun');
    est_a = -(ra.X_outer(end) - xp) / infa.h_eff;
    err6_asym(i) = abs(est_a - ref6_val) / abs(ref6_val);

    fprintf('  alpha = %.3f | Naive (tau_J=a) relErr = %.3e | Asym (tau_J=%.2e) relErr = %.3e\n', ...
        a, err6_naive(i), b, err6_asym(i));
end

% Figure 1: Log-Log Consistency Plot (m = 4 and m = 6)
fig1 = figure('Color', 'w');

ax1a = subplot(1, 2, 1);
loglog(ax1a, alphas4, err4_naive, 's--', 'Color', [0.00, 0.447, 0.741], ...
    'LineWidth', 2.6, 'MarkerSize', 8, 'MarkerFaceColor', [0.00, 0.447, 0.741], ...
    'DisplayName', 'Naive equal-scale (\tau_J = \alpha)'); hold(ax1a, 'on');
loglog(ax1a, alphas4, err4_asym, 'o-', 'Color', [0.90, 0.08, 0.08], ...
    'LineWidth', 3.0, 'MarkerSize', 8, 'MarkerFaceColor', [0.90, 0.08, 0.08], ...
    'DisplayName', 'Asymmetric Option (i) (\tau_J \propto \alpha^{5/3})');
xlabel(ax1a, 'Exploration pulse scale \alpha');
ylabel(ax1a, 'Relative error in J^{(3)}(1.0)');
title(ax1a, 'Consistency barrier at J^* = 5 (m = 4)', 'FontWeight', 'bold');
apply_nsf_axes_style(ax1a, 'FontSize', 13, 'LegendLocation', 'southwest');

ax1b = subplot(1, 2, 2);
loglog(ax1b, alphas6, err6_naive, 's--', 'Color', [0.00, 0.447, 0.741], ...
    'LineWidth', 2.6, 'MarkerSize', 8, 'MarkerFaceColor', [0.00, 0.447, 0.741], ...
    'DisplayName', 'Naive equal-scale (\tau_J = \alpha, O(\alpha^{-2}) blowup)'); hold(ax1b, 'on');
loglog(ax1b, alphas6, err6_asym, 'o-', 'Color', [0.90, 0.08, 0.08], ...
    'LineWidth', 3.0, 'MarkerSize', 8, 'MarkerFaceColor', [0.90, 0.08, 0.08], ...
    'DisplayName', 'Asymmetric Option (i) (\tau_J \propto \alpha^{7/3}, O(\alpha^2))');
xlabel(ax1b, 'Exploration pulse scale \alpha');
ylabel(ax1b, 'Relative error in J^{(5)}(1.0)');
title(ax1b, 'Consistency barrier at J^* = 5 (m = 6)', 'FontWeight', 'bold');
apply_nsf_axes_style(ax1b, 'FontSize', 13, 'LegendLocation', 'southwest');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% EXPERIMENT A2: Closed-Loop Optimization Trajectories at J^* = 5
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('\n========================================================================\n');
fprintf('EXPERIMENT A2: Closed-Loop Trajectories at J^* = 5 (Naive vs. Asymmetric)\n');
fprintf('========================================================================\n');

x0 = 1.0;

% m = 4 with J^* = 5
[P4_naive, ~] = build_commutator_table(0.05 * ones(1, 3), 0.05,  'Variant', 'centered', 'CollapseE', true);
[P4_asym,  ~] = build_commutator_table(0.14 * ones(1, 3), 0.015, 'Variant', 'centered', 'CollapseE', true);
res4_naive = run_noncommutative_opt(J4_off, x0, P4_naive,  5000, 'Method', 'heun');
res4_asym  = run_noncommutative_opt(J4_off, x0, P4_asym,  10000, 'Method', 'heun');

fprintf('m = 4 (J^* = 5):\n');
fprintf('  Naive (a=0.05, b=0.05,  5000 cyc): y_end = %.6f (|y - x^*| = %.3e)\n', ...
    res4_naive.Y_outer(end), abs(res4_naive.Y_outer(end) - xstar));
fprintf('  Asym  (a=0.14, b=0.015,10000 cyc): y_end = %.6f (|y - x^*| = %.3e)\n', ...
    res4_asym.Y_outer(end),  abs(res4_asym.Y_outer(end) - xstar));

% m = 6 with J^* = 5
[P6_naive, ~] = build_commutator_table(0.05 * ones(1, 5), 0.05,  'Variant', 'centered', 'CollapseE', true);
[P6_asym,  ~] = build_commutator_table(0.16 * ones(1, 5), 0.006, 'Variant', 'centered', 'CollapseE', true);
res6_naive = run_noncommutative_opt(J6_off, x0, P6_naive,  2000, 'Method', 'heun');
res6_asym  = run_noncommutative_opt(J6_off, x0, P6_asym,  15000, 'Method', 'heun');

fprintf('m = 6 (J^* = 5):\n');
fprintf('  Naive (a=0.05, b=0.05,  2000 cyc): y_end = %.6f (|y - x^*| = %.3e)\n', ...
    res6_naive.Y_outer(end), abs(res6_naive.Y_outer(end) - xstar));
fprintf('  Asym  (a=0.16, b=0.006,15000 cyc): y_end = %.6f (|y - x^*| = %.3e)\n', ...
    res6_asym.Y_outer(end),  abs(res6_asym.Y_outer(end) - xstar));

% Figure 2: Trajectory comparison at J^* = 5
fig2 = figure('Color', 'w');

ax2a = subplot(1, 2, 1); hold(ax2a, 'on');
plot(ax2a, 0:res4_naive.completed_cycles, res4_naive.Y_outer, '--', ...
    'Color', [0.00, 0.447, 0.741], 'LineWidth', 2.6, ...
    'DisplayName', 'Naive equal-scale (\alpha = \tau_J = 0.05)');
plot(ax2a, 0:res4_asym.completed_cycles, res4_asym.Y_outer, '-', ...
    'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Asymmetric Option (i) (\alpha = 0.14, \tau_J = 0.015)');
yline(ax2a, xstar, '--', 'Color', [0.10, 0.72, 0.10], 'LineWidth', 2.0, 'DisplayName', 'x^* = 0.5');
xlabel(ax2a, 'Outer cycle k'); ylabel(ax2a, 'Filtered state y_k');
title(ax2a, 'Closed-loop trajectories at J^* = 5 (m = 4)', 'FontWeight', 'bold');
ylim(ax2a, [0.45, 1.04]);
apply_nsf_axes_style(ax2a, 'FontSize', 13, 'LegendLocation', 'northeast');

ax2b = subplot(1, 2, 2); hold(ax2b, 'on');
plot(ax2b, 0:res6_naive.completed_cycles, res6_naive.Y_outer, '--', ...
    'Color', [0.00, 0.447, 0.741], 'LineWidth', 2.6, ...
    'DisplayName', 'Naive equal-scale (\alpha = \tau_J = 0.05)');
plot(ax2b, 0:res6_asym.completed_cycles, res6_asym.Y_outer, '-', ...
    'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Asymmetric Option (i) (\alpha = 0.16, \tau_J = 0.006)');
yline(ax2b, xstar, '--', 'Color', [0.10, 0.72, 0.10], 'LineWidth', 2.0, 'DisplayName', 'x^* = 0.5');
xlabel(ax2b, 'Outer cycle k'); ylabel(ax2b, 'Filtered state y_k');
title(ax2b, 'Closed-loop trajectories at J^* = 5 (m = 6)', 'FontWeight', 'bold');
ylim(ax2b, [0.45, 1.04]);
apply_nsf_axes_style(ax2b, 'FontSize', 13, 'LegendLocation', 'northeast');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% EXPERIMENT B: 2D Non-Separable Quartic Counterexample (Coord vs. Spherical)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('\n========================================================================\n');
fprintf('EXPERIMENT B: 2D Coercive Quartic Counterexample (Coordinate vs. Spherical)\n');
fprintf('========================================================================\n');

% Coercive, star-convex homogeneous quartic with unique stationary point and
% global minimizer x^* = (0, 0):
%   J(x_1, x_2) = (x_1^2 - 2.5*x_1*x_2 + x_2^2)^2 + 1.75*x_1^2*x_2^2
%               = x_1^4 - 5*x_1^3*x_2 + 10*x_1^2*x_2^2 - 5*x_1*x_2^3 + x_2^4
% Coordinate-wise drift: A_coord = [24, -30; -30, 24] (eigenvalues -6, 54 -> unstable)
% Spherical 4-design drift: (3/2)*grad(Delta J) = [96, -90; -90, 96] x (eigenvalues 6, 186 > 0)
J_2d  = @(x) (x(1)^2 - 2.5 * x(1) * x(2) + x(2)^2)^2 + 1.75 * x(1)^2 * x(2)^2;
x0_2d = [0.5; 0.5];
xs_2d = [0.0; 0.0];

alpha_2d = 0.14;
tauJ_2d  = 0.20;
[P2d, info2d] = build_commutator_table(alpha_2d * ones(1, 3), tauJ_2d, ...
    'Variant', 'centered', 'CollapseE', true);

s2      = 1.0 / sqrt(2.0);
V_coord = [1, 0; 0, 1];
V_sph4  = [1, 0,  s2,  s2;
           0, 1,  s2, -s2];

% Coordinate-wise probing (runs briefly with BlowupBound = 5 to capture divergence)
res_2d_coord = run_noncommutative_opt(J_2d, x0_2d, P2d, 250, ...
    'Directions', V_coord, 'Method', 'heun', 'BlowupBound', 5.0);

% Spherical 4-design probing
N_cyc_sph = 4000;
res_2d_sph = run_noncommutative_opt(J_2d, x0_2d, P2d, N_cyc_sph, ...
    'Directions', V_sph4, 'Method', 'heun');

% Exact matched spherical reference flow: x_{k+1} = x_k - h_eff * [96,-90;-90,96] x_k
A_sph = [96, -90; -90, 96];
X_ref_sph = zeros(2, N_cyc_sph + 1);
X_ref_sph(:, 1) = x0_2d;
for k = 1:N_cyc_sph
    X_ref_sph(:, k + 1) = X_ref_sph(:, k) - info2d.h_eff * (A_sph * X_ref_sph(:, k));
end

fprintf('Coordinate-wise (V = I_2, M = %d, %d cycles): escapes x^* (||x_0|| = %.3f -> ||y_end|| = %.3f, blowup=%d)\n', ...
    res_2d_coord.M, res_2d_coord.completed_cycles, norm(x0_2d), ...
    norm(res_2d_coord.Y_outer(:, end)), res_2d_coord.diverged);
fprintf('Spherical 4-design (M = %d, %d cycles): y_end = [%.6f; %.6f], ||y - x^*|| = %.3e\n', ...
    res_2d_sph.M, N_cyc_sph, res_2d_sph.Y_outer(1, end), res_2d_sph.Y_outer(2, end), ...
    norm(res_2d_sph.Y_outer(:, end) - xs_2d));

% Figure 3: NSF-Style Switching & Filtered Trajectory for Spherical 4-Design on Counterexample
plot_nsf_trajectory(res_2d_sph, ...
    'XStar', xs_2d, ...
    'ZoomCycles', 6, ...
    'Title', sprintf('Spherical 4-design on non-separable quartic (M = %d)', res_2d_sph.M), ...
    'StateLabels', {'x_1', 'x_2'}, ...
    'FontSize', 14, ...
    'LegendLoc', 'northeast');

% Figure 4: Phase-Plane Contour Comparison (Coordinate-Wise Divergence vs. Spherical Convergence)
fig4 = figure('Color', 'w');

ax4a = subplot(1, 2, 1); hold(ax4a, 'on');
[G1, G2] = meshgrid(linspace(-0.2, 1.6, 80), linspace(-0.2, 1.5, 80));
JG = (G1.^2 - 2.5 .* G1 .* G2 + G2.^2).^2 + 1.75 .* (G1.^2) .* (G2.^2);
contour(ax4a, G1, G2, log10(JG + 1e-12), 18, 'LineWidth', 1.0, 'HandleVisibility', 'off');
colormap(ax4a, parula);

plot(ax4a, res_2d_coord.Y_outer(1, :), res_2d_coord.Y_outer(2, :), '--', ...
    'Color', [0.00, 0.447, 0.741], 'LineWidth', 2.8, ...
    'DisplayName', 'Coordinate-wise (escapes x^*)');
plot(ax4a, res_2d_sph.Y_outer(1, :), res_2d_sph.Y_outer(2, :), '-', ...
    'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Spherical 4-design (converges)');
plot(ax4a, x0_2d(1), x0_2d(2), 'ko', 'MarkerSize', 9, 'MarkerFaceColor', 'k', ...
    'DisplayName', 'Initial x_0 = (0.5, 0.5)');
plot(ax4a, 0, 0, 'go', 'MarkerSize', 10, 'MarkerFaceColor', [0.10, 0.72, 0.10], ...
    'DisplayName', 'Unique minimum x^* = (0, 0)');
xlim(ax4a, [-0.15, 1.55]); ylim(ax4a, [-0.15, 1.35]);
xlabel(ax4a, 'x_1'); ylabel(ax4a, 'x_2');
title(ax4a, 'Phase plane on log_{10} J contours', 'FontWeight', 'bold');
apply_nsf_axes_style(ax4a, 'FontSize', 13, 'LegendLocation', 'southeast');

ax4b = subplot(1, 2, 2);
norm_coord = vecnorm(res_2d_coord.Y_outer - xs_2d, 2, 1);
norm_sph   = vecnorm(res_2d_sph.Y_outer   - xs_2d, 2, 1);
norm_ref   = vecnorm(X_ref_sph            - xs_2d, 2, 1);
semilogy(ax4b, 0:res_2d_coord.completed_cycles, norm_coord, '--', ...
    'Color', [0.00, 0.447, 0.741], 'LineWidth', 2.6, ...
    'DisplayName', 'Coordinate-wise (escapes x^*)'); hold(ax4b, 'on');
semilogy(ax4b, 0:N_cyc_sph, norm_sph, '-', ...
    'Color', [0.90, 0.08, 0.08], 'LineWidth', 3.0, ...
    'DisplayName', 'Spherical 4-design (filtered y_k)');
semilogy(ax4b, 0:N_cyc_sph, norm_ref, 'k:', 'LineWidth', 2.6, ...
    'DisplayName', 'Matched (3/2)\nabla\Delta J reference');
xlabel(ax4b, 'Outer cycle k');
ylabel(ax4b, '||y_k - x^*||_2');
title(ax4b, 'Distance to minimum x^* = (0, 0)', 'FontWeight', 'bold');
apply_nsf_axes_style(ax4b, 'FontSize', 13, 'LegendLocation', 'northeast');
