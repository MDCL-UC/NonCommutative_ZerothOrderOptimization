% Generates Figure 4 (1D m=4 vs. AR3 tensor on J(x) = x^4) at FontSize = 20, LineWidth = 3.0.

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

J = @(x) x^4;
x0 = 1.0;
xstar = 0.0;

alpha = 0.20;
beta = 0.05;
N_cyc = 1000;

[P, info] = build_commutator_table(alpha * ones(1, 3), beta, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res = run_noncommutative_opt(J, x0, P, N_cyc, 'Directions', 1.0, 'Method', 'heun');

lambda = 24.0 * info.h_eff;
x_ar3 = zeros(1, N_cyc + 1);
x_ar3(1) = x0;
for k = 1:N_cyc
    x_ar3(k + 1) = (1.0 - lambda) * x_ar3(k);
end

fs = 20;
red_col = [0.85, 0.12, 0.12];
blue_col = [0.00, 0.45, 0.74];
green_col = [0.15, 0.65, 0.15];

fig = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 7.6, 3.5]);
ax = axes(fig); hold(ax, 'on');
plot(ax, 0:N_cyc, res.Y_outer, '-', 'Color', red_col, 'LineWidth', 3.0, ...
    'DisplayName', 'Zeroth-order m = 4 (y_k)');
plot(ax, 0:N_cyc, x_ar3, '--', 'Color', blue_col, 'LineWidth', 3.0, ...
    'DisplayName', 'Model-based AR3 (p = 3)');
yline(ax, xstar, ':', 'Color', green_col, 'LineWidth', 3.0, ...
    'DisplayName', 'x^* = 0');
xlim(ax, [0, N_cyc]);
ylim(ax, [-0.05, 1.05]);
xlabel(ax, 'Outer cycle / iteration k', 'FontSize', fs);
ylabel(ax, 'State', 'FontSize', fs);
title(ax, 'J(x) = x^4: m = 4 vs. AR3', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax, 'FontSize', fs, 'LegendLocation', 'northeast');
export_paper_fig(fig, fullfile(fig_dir, 'fig_1d_m4_vs_tensor_x4.png'), 7.6, 3.5, 300);

fprintf('Saved Figure 4 to %s\n', fig_dir);
