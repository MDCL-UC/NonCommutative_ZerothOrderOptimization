% Compact 1x2 scalar benchmark figure (m = 4,6 on left; m = 8,10 on right).
% Exports fig_1d_benchmarks_1x2.png without raw intra-cycle zig-zag curves.

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

xstar = 0.5;
x0 = 1.0;

% m = 4 (vs m = 2 baseline)
J4 = @(x) 4 * (cosh(x - xstar) - 1)^2;
d3J4 = @(x) 4 * (6 * sinh(x - xstar) * cosh(x - xstar) + 2 * sinh(x - xstar) * (cosh(x - xstar) - 1));
d1J4 = @(x) 8 * (cosh(x - xstar) - 1) * sinh(x - xstar);
alpha4 = 0.10; beta4 = 0.50; K4 = 1200;
[P4, info4] = build_commutator_table(alpha4 * ones(1, 3), beta4, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res4 = run_noncommutative_opt(J4, x0, P4, K4, 'Directions', 1.0, 'Method', 'heun');
[P2, ~] = build_commutator_table(alpha4, beta4, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res2 = run_noncommutative_opt(J4, x0, P2, K4, 'Directions', 1.0, 'Method', 'heun');

x_ref4 = zeros(1, K4 + 1); x_ref4(1) = x0;
for k = 1:K4
    x_ref4(k + 1) = x_ref4(k) - info4.h_eff * d3J4(x_ref4(k));
end
J_y4 = arrayfun(J4, res4.Y_outer);
J_y2 = arrayfun(J4, res2.Y_outer);
J_r4 = arrayfun(J4, x_ref4);

% m = 6: J6(x) = 8*(cosh(u)-1)^3 = 2*(cosh(3u) - 6*cosh(2u) + 15*cosh(u) - 10)
J6 = @(x) 8 * (cosh(x - xstar) - 1)^3;
d5J6 = @(x) 2 * (243 * sinh(3 * (x - xstar)) - 192 * sinh(2 * (x - xstar)) + 15 * sinh(x - xstar));
alpha6 = 0.065; beta6 = 0.75; K6 = 12000;
[P6, info6] = build_commutator_table(alpha6 * ones(1, 5), beta6, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res6 = run_noncommutative_opt(J6, x0, P6, K6, 'Directions', 1.0, 'Method', 'heun');
x_ref6 = zeros(1, K6 + 1); x_ref6(1) = x0;
for k = 1:K6
    x_ref6(k + 1) = x_ref6(k) - info6.h_eff * d5J6(x_ref6(k));
end
J_y6 = arrayfun(J6, res6.Y_outer);
J_r6 = arrayfun(J6, x_ref6);

% m = 8
J8 = @(x) (x - xstar)^8;
d7J8 = @(x) factorial(8) * (x - xstar);
alpha8 = 0.15; beta8 = 0.06; K8 = 1800;
[P8, info8] = build_commutator_table(alpha8 * ones(1, 7), beta8, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res8 = run_noncommutative_opt(J8, x0, P8, K8, 'Directions', 1.0, 'Method', 'heun');
x_ref8 = zeros(1, K8 + 1); x_ref8(1) = x0;
for k = 1:K8
    x_ref8(k + 1) = x_ref8(k) - info8.h_eff * d7J8(x_ref8(k));
end
J_y8 = arrayfun(J8, res8.Y_outer);
J_r8 = arrayfun(J8, x_ref8);

% m = 10
J10 = @(x) (x - xstar)^10;
d9J10 = @(x) factorial(10) * (x - xstar);
alpha10 = 0.18; beta10 = 0.005; K10 = 1400;
[P10, info10] = build_commutator_table(alpha10 * ones(1, 9), beta10, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
res10 = run_noncommutative_opt(J10, x0, P10, K10, 'Directions', 1.0, 'Method', 'heun');
x_ref10 = zeros(1, K10 + 1); x_ref10(1) = x0;
for k = 1:K10
    x_ref10(k + 1) = x_ref10(k) - info10.h_eff * d9J10(x_ref10(k));
end
J_y10 = arrayfun(J10, res10.Y_outer);
J_r10 = arrayfun(J10, x_ref10);

fs = 20;
red_col = [0.85, 0.12, 0.12];
blue_col = [0.00, 0.45, 0.74];
green_col = [0.15, 0.60, 0.20];
purple_col = [0.49, 0.18, 0.56];

fig = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 12.8, 4.2]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'tight');

ax1 = nexttile(tl, 1); hold(ax1, 'on');
semilogy(ax1, (0:K4)/K4, max(J_y2, 1e-30), '-.', 'Color', purple_col, 'LineWidth', 3.0, ...
    'DisplayName', 'm=2 baseline (J_4)');
semilogy(ax1, (0:K4)/K4, max(J_y4, 1e-30), '-', 'Color', red_col, 'LineWidth', 3.0, ...
    'DisplayName', 'm=4 filtered y_k');
semilogy(ax1, (0:K4)/K4, max(J_r4, 1e-30), '--k', 'LineWidth', 3.0, ...
    'DisplayName', 'm=4 ref. J^{(3)}');
semilogy(ax1, (0:K6)/K6, max(J_y6, 1e-30), '-', 'Color', blue_col, 'LineWidth', 3.0, ...
    'DisplayName', 'm=6 filtered y_k');
semilogy(ax1, (0:K6)/K6, max(J_r6, 1e-30), ':', 'Color', [0.1, 0.1, 0.1], 'LineWidth', 3.0, ...
    'DisplayName', 'm=6 ref. J^{(5)}');
set(ax1, 'YScale', 'log');
xlim(ax1, [0, 1]);
ylim(ax1, [1e-30, 1]);
xlabel(ax1, 'Normalized cycle k / K_{max}', 'FontSize', fs);
ylabel(ax1, '|J(y_k) - J^*|', 'FontSize', fs);
title(ax1, 'm = 4 and m = 6', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax1, 'FontSize', fs, 'LegendLocation', 'southwest');
set(ax1, 'YScale', 'log');

ax2 = nexttile(tl, 2); hold(ax2, 'on');
semilogy(ax2, (0:K8)/K8, max(J_y8, 1e-30), '-', 'Color', red_col, 'LineWidth', 3.0, ...
    'DisplayName', 'm=8 filtered y_k');
semilogy(ax2, (0:K8)/K8, max(J_r8, 1e-30), '--k', 'LineWidth', 3.0, ...
    'DisplayName', 'm=8 ref. J^{(7)}');
semilogy(ax2, (0:K10)/K10, max(J_y10, 1e-30), '-', 'Color', green_col, 'LineWidth', 3.0, ...
    'DisplayName', 'm=10 filtered y_k');
semilogy(ax2, (0:K10)/K10, max(J_r10, 1e-30), ':', 'Color', [0.1, 0.1, 0.1], 'LineWidth', 3.0, ...
    'DisplayName', 'm=10 ref. J^{(9)}');
set(ax2, 'YScale', 'log');
xlim(ax2, [0, 1]);
ylim(ax2, [1e-30, 1]);
xlabel(ax2, 'Normalized cycle k / K_{max}', 'FontSize', fs);
ylabel(ax2, '|J(y_k) - J^*|', 'FontSize', fs);
title(ax2, 'm = 8 and m = 10', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax2, 'FontSize', fs, 'LegendLocation', 'southwest');
set(ax2, 'YScale', 'log');

out_path = fullfile(fig_dir, 'fig_1d_benchmarks_1x2.png');
export_paper_fig(fig, out_path, 12.8, 4.2, 300);
fprintf('Saved -> %s\n', out_path);
