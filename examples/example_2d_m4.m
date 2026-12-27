% Example 3: n = 2, m = 4
% J(x) = 2*x1^4 + 4*x1^2*x2^2 + 3*x2^4 + 0.5*(x1 + x2)^4 + 1, minimum at x* = [0; 0].

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
addpath(script_dir);
if exist(fullfile(script_dir, '..', 'codes'), 'dir')
    addpath(fullfile(script_dir, '..', 'codes'));
end

J = @(x) 2.0*x(1)^4 + 4.0*x(1)^2*x(2)^2 + 3.0*x(2)^4 + 0.5*(x(1) + x(2))^4 + 1.0;
xstar = [0.0; 0.0];
x0 = [0.6; -0.4];

s2 = 1.0 / sqrt(2.0);
W_sph = [1.0, 0.0, s2,  s2;
         0.0, 1.0, s2, -s2];

m = 4;
alpha = 0.15;
beta = 0.04;
K_cyc = 1500;

[P, info] = build_commutator_table(alpha * ones(1, m - 1), beta, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

res_sph = run_noncommutative_opt(J, x0, P, K_cyc, 'Directions', W_sph, 'Method', 'heun', 'RecordStage', false);
res_m2  = run_noncommutative_opt(J, x0, ...
    build_commutator_table(alpha, beta, 'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true), ...
    K_cyc, 'Directions', eye(2), 'Method', 'heun', 'RecordStage', false);

err_sph = vecnorm(res_sph.Y_outer - xstar, 2, 1);
err_m2  = vecnorm(res_m2.Y_outer - xstar, 2, 1);

fprintf('Example 3 (n=2, m=4): final ||y - x*|| = %.3e (m=4, W_sph) vs %.3e (m=2, I_2)\n', ...
    err_sph(end), err_m2(end));

fs = 20;
fig = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 12.8, 4.8]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

nexttile; hold on;
semilogy(0:K_cyc, err_m2, '-.', 'Color', [0.49, 0.18, 0.56], ...
    'LineWidth', 3.0, 'DisplayName', 'm=2 baseline (I_2)');
semilogy(0:K_cyc, err_sph, '-', 'Color', [0.85, 0.12, 0.12], ...
    'LineWidth', 3.0, 'DisplayName', 'm=4 filtered y_k (W_{sph})');
set(gca, 'YScale', 'log', 'FontSize', fs);
xlabel('Cycle k', 'FontSize', fs);
ylabel('||y_k - x^*||', 'FontSize', fs);
title('n = 2, m = 4 error decay', 'FontSize', fs);
legend('Location', 'southwest', 'FontSize', fs);
grid on;

nexttile; hold on;
plot(res_sph.Y_outer(1, :), res_sph.Y_outer(2, :), '-', ...
    'Color', [0.85, 0.12, 0.12], 'LineWidth', 3.0, 'DisplayName', 'W_{sph} trajectory');
plot(x0(1), x0(2), 'ko', 'MarkerSize', 9, 'MarkerFaceColor', 'w', ...
    'LineWidth', 2.5, 'DisplayName', 'x_0');
plot(0, 0, 'p', 'Color', [0.10, 0.65, 0.15], 'MarkerFaceColor', [0.10, 0.65, 0.15], ...
    'MarkerSize', 14, 'LineWidth', 2.0, 'DisplayName', 'x^* = (0,0)^T');
axis square;
set(gca, 'FontSize', fs);
xlabel('x_1', 'FontSize', fs);
ylabel('x_2', 'FontSize', fs);
title('2D trajectory', 'FontSize', fs);
legend('Location', 'northwest', 'FontSize', fs);
grid on;
exportgraphics(fig, fullfile(fileparts(mfilename('fullpath')), 'example_2d_m4.png'), 'Resolution', 300);
