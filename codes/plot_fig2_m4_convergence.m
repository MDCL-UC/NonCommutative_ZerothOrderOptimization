% Generates Figure 2 panels at consistent typography (FontSize = 20, LineWidth = 3.0).

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

xstar = 0.5;
x0 = 1.0;
J4 = @(x) 4 * (cosh(x - xstar) - 1)^2;

alpha = 0.10;
beta = 0.50;
N_cyc = 1200;

[P, ~] = build_commutator_table(alpha * ones(1, 3), beta, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res = run_noncommutative_opt(J4, x0, P, N_cyc, 'Directions', 1.0, 'Method', 'heun');

x_hist = res.X_stage;
y_hist = res.Y_stage;
idx_all = 0:(numel(x_hist) - 1);

fs = 20;
blue_col = [0.00, 0.45, 0.74];
red_col = [0.85, 0.12, 0.12];
green_col = [0.15, 0.65, 0.15];

% Panel (a): full 1200 cycles
fig1 = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 6.8, 3.8]);
ax1 = axes(fig1); hold(ax1, 'on');
plot(ax1, idx_all, x_hist, '-', 'Color', blue_col, 'LineWidth', 1.8, ...
    'DisplayName', 'Raw x_l');
plot(ax1, idx_all, y_hist, '-', 'Color', red_col, 'LineWidth', 3.0, ...
    'DisplayName', 'Filtered y_l');
yline(ax1, xstar, '--', 'Color', green_col, 'LineWidth', 3.0, ...
    'DisplayName', 'x^* = 0.5');
xlim(ax1, [0, idx_all(end)]);
ylim(ax1, [0.32, 1.25]);
xlabel(ax1, 'Stage index l', 'FontSize', fs);
ylabel(ax1, 'State', 'FontSize', fs);
title(ax1, 'Full trajectory (m = 4, M = 33)', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax1, 'FontSize', fs, 'LegendLocation', 'northeast');
export_paper_fig(fig1, fullfile(fig_dir, 'fig_1d_m4_convergence.png'), 6.8, 3.8, 300);

% Panel (b): first 4 cycles (132 stages)
n_zoom = 4 * res.M;
idx_z = 0:n_zoom;
fig2 = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 6.8, 3.8]);
ax2 = axes(fig2); hold(ax2, 'on');
plot(ax2, idx_z, x_hist(1:(n_zoom + 1)), '-o', 'Color', blue_col, ...
    'LineWidth', 2.5, 'MarkerSize', 4, 'MarkerFaceColor', 'k', 'MarkerEdgeColor', 'k', ...
    'DisplayName', 'Raw x_l');
plot(ax2, idx_z, y_hist(1:(n_zoom + 1)), '-', 'Color', red_col, 'LineWidth', 3.0, ...
    'DisplayName', 'Filtered y_l');
xlim(ax2, [0, n_zoom]);
ylim(ax2, [0.78, 1.28]);
xlabel(ax2, 'Stage index l', 'FontSize', fs);
ylabel(ax2, 'State', 'FontSize', fs);
title(ax2, 'First 4 cycles (132 stages)', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax2, 'FontSize', fs, 'LegendLocation', 'northeast');
export_paper_fig(fig2, fullfile(fig_dir, 'fig_1d_m4_zigzag_steps.png'), 6.8, 3.8, 300);

fprintf('Saved Figure 2 panels to %s\n', fig_dir);
