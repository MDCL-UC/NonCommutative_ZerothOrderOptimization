% Example 2: n = 1, m = 6
% J(x) = (x + 1)^6 + 0.5*(x + 1)^8 + 4, minimum at x* = -1.

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
addpath(script_dir);
if exist(fullfile(script_dir, '..', 'codes'), 'dir')
    addpath(fullfile(script_dir, '..', 'codes'));
end

J = @(x) (x + 1.0)^6 + 0.5 * (x + 1.0)^8 + 4.0;
xstar = -1.0;
x0 = -0.45;

m = 6;
alpha = 0.14;
beta = 0.008;
K_cyc = 3000;

[P, info] = build_commutator_table(alpha * ones(1, m - 1), beta, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

res = run_noncommutative_opt(J, x0, P, K_cyc, 'Directions', 1.0, 'Method', 'heun', 'RecordStage', false);

% Leading 5th-order derivative near x*: 6! * (x + 1) = 720 * (x + 1)
x_ref = zeros(1, K_cyc + 1);
x_ref(1) = x0;
for k = 1:K_cyc
    x_ref(k + 1) = x_ref(k) - info.h_eff * (720.0 * (x_ref(k) - xstar));
end

fprintf('Example 2 (n=1, m=6): final |y - x*| = %.3e, M = %d, h_eff = %.3e\n', ...
    abs(res.Y_outer(end) - xstar), res.M, info.h_eff);

fs = 20;
fig = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 6.8, 4.8]);
hold on;
semilogy(0:K_cyc, abs(res.X_outer - xstar), '-', 'Color', [0.00, 0.45, 0.74], ...
    'LineWidth', 3.0, 'DisplayName', 'Raw x_k');
semilogy(0:K_cyc, abs(res.Y_outer - xstar), '-', 'Color', [0.85, 0.12, 0.12], ...
    'LineWidth', 3.0, 'DisplayName', 'Filtered y_k');
semilogy(0:K_cyc, max(abs(x_ref - xstar), 1e-16), '--k', ...
    'LineWidth', 3.0, 'DisplayName', 'Ref. -h_{eff} J^{(5)}');
set(gca, 'YScale', 'log', 'FontSize', fs);
xlabel('Cycle k', 'FontSize', fs);
ylabel('|x - x^*|', 'FontSize', fs);
title('n = 1, m = 6 convergence (J^* = 4)', 'FontSize', fs);
legend('Location', 'northeast', 'FontSize', fs);
grid on;
exportgraphics(fig, fullfile(fileparts(mfilename('fullpath')), 'example_1d_m6.png'), 'Resolution', 300);
