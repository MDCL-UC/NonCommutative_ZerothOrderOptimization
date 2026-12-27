% 1D quartic benchmark (m = 4): full trajectory and 4-cycle zoom.

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% 1. Problem Setup (Quartic-Flat Objective, m = 4)
m     = 4;
N     = m - 1;
kappa = 1.0;
xstar = 0.5;
x0    = 1.0;

J  = @(x) 4 * (cosh(kappa * (x - xstar)) - 1).^2;
J3 = @(x) 8 * kappa^3 * sinh(kappa * (x - xstar)) .* (4 * cosh(kappa * (x - xstar)) - 1);

%% 2. Algorithm Parameters (Discrete-Time Switched Nested Heun, M = 33)
alpha    = 0.10;                 % Exploration step size alpha
tau_E    = alpha * ones(1, N);   % [alpha, alpha, alpha]
tau_J    = 0.50;                 % Objective Heun step size beta
N_cycles = 1200;

[P, info] = build_commutator_table(tau_E, tau_J, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

fprintf('=== 1D Quartic-Flat Convergence & Zig-Zag Export (m = %d, N = %d) ===\n', m, N);
fprintf('  Stages/cycle M = %d  (%d J-evals/cycle under Heun)\n', info.M, info.n_evals_heun);
fprintf('  alpha = %.4g,  beta = %.4g,  h_eff = %.6e\n', alpha, tau_J, info.h_eff);

%% 3. Run Discrete-Time Switched Nested Heun Optimizer
res = run_noncommutative_opt(J, x0, P, N_cycles, 'Method', 'heun');

fprintf('  Final filtered y_end = %.10f  (|y - x^*| = %.3e, |J(y) - J^*| = %.3e)\n', ...
    res.Y_outer(end), abs(res.Y_outer(end) - xstar), abs(J(res.Y_outer(end)) - J(xstar)));

%% 4. Shared Visual Palette (Matching demo_1D_m4_quartic.m & plot_nsf_trajectory.m)
fs        = 14;
blue_col  = [0.00, 0.447, 0.741];
red_col   = [0.90, 0.08,  0.08];
green_col = [0.10, 0.72,  0.10];
stage_idx = res.StageIndex;
n_pts     = numel(stage_idx);

%% 5. Figure 1: Full Convergence Trajectory (Switching + Filtered States)
fig1 = figure('WindowStyle', 'normal', 'Color', 'w', 'Units', 'pixels', ...
    'Position', [100, 100, 640, 420]);
ax1 = axes(fig1); hold(ax1, 'on');

m_idx = unique(round(linspace(1, n_pts, 3500)));
plot(ax1, stage_idx, res.X_stage(1, :), '-o', ...
    'Color', blue_col, ...
    'LineWidth', 1.25, ...
    'MarkerSize', 3.0, ...
    'MarkerEdgeColor', 'k', ...
    'MarkerFaceColor', 'k', ...
    'MarkerIndices', m_idx, ...
    'DisplayName', 'Switching trajectory x_\ell');
plot(ax1, stage_idx, res.Y_stage(1, :), '-', ...
    'Color', red_col, ...
    'LineWidth', 3.0, ...
    'DisplayName', 'Filtered trajectory y_\ell');
yline(ax1, xstar, '--', ...
    'Color', green_col, ...
    'LineWidth', 2.2, ...
    'DisplayName', 'x^*');

xlim(ax1, [stage_idx(1), stage_idx(end)]);
xlabel(ax1, 'Switching stage index \ell', 'FontSize', fs);
ylabel(ax1, 'State', 'FontSize', fs);
title(ax1, sprintf('Full convergence trajectory (m = 4, M = %d)', info.M), ...
    'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax1, 'FontSize', fs, 'LegendLocation', 'northeast');

out_png_conv = fullfile(fig_dir, 'fig_1d_m4_convergence.png');
exportgraphics(fig1, out_png_conv, 'Resolution', 300);
fprintf('  Saved Figure 1 -> %s\n', out_png_conv);

%% 6. Figure 2: Zoomed Intra-Cycle Zig-Zag Steps (First 4 Cycles = 132 Stages)
zoom_cycles = 4;
max_stage   = min(n_pts, zoom_cycles * res.M + 1);
idx_z       = 1:max_stage;
s_zoom      = stage_idx(idx_z);
x_zoom      = res.X_stage(1, idx_z);
y_zoom      = res.Y_stage(1, idx_z);

fig2 = figure('WindowStyle', 'normal', 'Color', 'w', 'Units', 'pixels', ...
    'Position', [780, 100, 640, 420]);
ax2 = axes(fig2); hold(ax2, 'on');

% Subtle vertical cycle-boundary markers every M = 33 stages
for c = 1:zoom_cycles
    xline(ax2, c * res.M, ':', ...
        'Color', [0.55, 0.55, 0.55], ...
        'LineWidth', 1.1, ...
        'HandleVisibility', 'off');
end

plot(ax2, s_zoom, x_zoom, '-o', ...
    'Color', blue_col, ...
    'LineWidth', 1.5, ...
    'MarkerSize', 3.8, ...
    'MarkerEdgeColor', 'k', ...
    'MarkerFaceColor', 'k', ...
    'DisplayName', 'Switching trajectory x_\ell');
plot(ax2, s_zoom, y_zoom, '-', ...
    'Color', red_col, ...
    'LineWidth', 3.0, ...
    'DisplayName', 'Filtered trajectory y_\ell');
yline(ax2, xstar, '--', ...
    'Color', green_col, ...
    'LineWidth', 2.2, ...
    'DisplayName', 'x^*');

y_min = min(min(x_zoom), min(y_zoom));
y_max = max(max(x_zoom), max(y_zoom));
span  = max(y_max - y_min, 1e-6);
ylim(ax2, [y_min - 0.08 * span, y_max + 0.08 * span]);
xlim(ax2, [s_zoom(1), s_zoom(end)]);

xlabel(ax2, 'Switching stage index \ell', 'FontSize', fs);
ylabel(ax2, 'State', 'FontSize', fs);
title(ax2, sprintf('Intra-cycle probing steps (first %d cycles, M = %d)', zoom_cycles, info.M), ...
    'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax2, 'FontSize', fs, 'LegendLocation', 'northeast');

out_png_zoom = fullfile(fig_dir, 'fig_1d_m4_zigzag_steps.png');
exportgraphics(fig2, out_png_zoom, 'Resolution', 300);
fprintf('  Saved Figure 2 -> %s\n', out_png_zoom);
