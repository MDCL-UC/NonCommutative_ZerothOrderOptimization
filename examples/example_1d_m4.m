% Example 1: n = 1, m = 4
% J(x) = (x - 2)^4 + 1.5*sin(x - 2)^4 + 2, minimum at x* = 2.

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
addpath(script_dir);
if exist(fullfile(script_dir, '..', 'codes'), 'dir')
    addpath(fullfile(script_dir, '..', 'codes'));
end

J = @(x) (x - 2.0)^4 + 1.5 * sin(x - 2.0)^4 + 2.0;
xstar = 2.0;
x0 = 2.6;

m = 4;
alpha = 0.12;
beta = 0.04;
K_cyc = 800;

[P, info] = build_commutator_table(alpha * ones(1, m - 1), beta, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

res = run_noncommutative_opt(J, x0, P, K_cyc, 'Directions', 1.0, 'Method', 'heun', 'RecordStage', false);

% Analytical reference: J^(3)(x) = 60*(x - 2) + O((x - 2)^3)
x_ref = zeros(1, K_cyc + 1);
x_ref(1) = x0;
for k = 1:K_cyc
    x_ref(k + 1) = x_ref(k) - info.h_eff * (60.0 * (x_ref(k) - xstar));
end

fprintf('Example 1 (n=1, m=4): final |y - x*| = %.3e, M = %d, h_eff = %.3e\n', ...
    abs(res.Y_outer(end) - xstar), res.M, info.h_eff);

fs = 20;
fig = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 12.8, 4.8]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile; hold on;
plot(0:K_cyc, abs(res.X_outer - xstar), '-', 'Color', [0.00, 0.45, 0.74], ...
    'LineWidth', 3.0, 'DisplayName', 'Raw x_k');
plot(0:K_cyc, abs(res.Y_outer - xstar), '-', 'Color', [0.85, 0.12, 0.12], ...
    'LineWidth', 3.0, 'DisplayName', 'Filtered y_k');
plot(0:K_cyc, max(abs(x_ref - xstar), 1e-16), '--k', ...
    'LineWidth', 3.0, 'DisplayName', 'Ref. -h_{eff} J^{(3)}');
set(gca, 'YScale', 'log', 'FontSize', fs);
xlabel('Cycle k', 'FontSize', fs);
ylabel('|x - x^*|', 'FontSize', fs);
title('n = 1, m = 4 convergence', 'FontSize', fs);
legend('Location', 'northeast', 'FontSize', fs);
grid on;

nexttile; hold on;
plot(res.X_outer, 'Color', [0.00, 0.45, 0.74], 'LineWidth', 3.0, 'DisplayName', 'Raw x_k');
plot(res.Y_outer, 'Color', [0.85, 0.12, 0.12], 'LineWidth', 3.0, 'DisplayName', 'Filtered y_k');
yline(xstar, '--k', 'LineWidth', 3.0, 'DisplayName', 'x^* = 2');
set(gca, 'FontSize', fs);
xlabel('Cycle k', 'FontSize', fs);
ylabel('State', 'FontSize', fs);
title('State trajectory', 'FontSize', fs);
legend('Location', 'northeast', 'FontSize', fs);
grid on;
exportgraphics(fig, fullfile(fileparts(mfilename('fullpath')), 'example_1d_m4.png'), 'Resolution', 300);
