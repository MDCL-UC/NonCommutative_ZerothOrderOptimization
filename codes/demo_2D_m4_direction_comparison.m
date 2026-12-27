% 2D m=4 probing-direction comparison: W = I_2 vs. W_sph.

clear; clc; close all;
set(groot, ...
    "defaultAxesFontSize", 20, ...
    "defaultTextFontSize", 20, ...
    "defaultLegendFontSize", 20)
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% 1. Probing Direction Matrices in R^2 (m = 4, N = 3)
m = 4;
N = m - 1;

% Coordinate axes (K = 2, NOT order-4 isotropic)
W_axes = eye(2);

% Order-4 isotropic 4-direction stencil (K = 4, axes + diagonals)
s2    = 1.0 / sqrt(2.0);
W_sph = [1.0, 0.0,  s2,  s2;
         0.0, 1.0,  s2, -s2];

% Verify order-4 spherical moment isotropy of W_sph:
%   E[v_1^4] = E[v_2^4] = 3/8,  E[v_1^2 v_2^2] = 1/8,  E[v_1^3 v_2] = 0
mom_40 = mean(W_sph(1, :).^4);
mom_04 = mean(W_sph(2, :).^4);
mom_22 = mean((W_sph(1, :).^2) .* (W_sph(2, :).^2));
mom_31 = mean((W_sph(1, :).^3) .* W_sph(2, :));
fprintf('=== Order-4 Spherical Moment Verification for W_sph (n = 2, K = 4) ===\n');
fprintf('  (1/K) sum v_1^4     = %.6f  (exact E[v_1^4]     = %.6f)\n', mom_40, 3/8);
fprintf('  (1/K) sum v_2^4     = %.6f  (exact E[v_2^4]     = %.6f)\n', mom_04, 3/8);
fprintf('  (1/K) sum v_1^2v_2^2= %.6f  (exact E[v_1^2v_2^2]= %.6f)\n', mom_22, 1/8);
fprintf('  (1/K) sum v_1^3v_2  = %.6f  (exact E[v_1^3v_2]  = %.6f)\n\n', mom_31, 0.0);

%% ========================================================================
%  2. Benchmark A: Strongly Coupled Coercive Quartic J_A(x)
%     (W = I_2 violates A_4^{sym} > 0 and diverges; W_sph converges)
%% ========================================================================
J_A = @(x) (x(1)^2 - 2.5 * x(1) * x(2) + x(2)^2)^2 + 1.75 * (x(1)^2) * (x(2)^2);
grad_P4_JA = @(v) [4*v(1)^3 - 15*(v(1)^2)*v(2) + 20*v(1)*(v(2)^2) - 5*v(2)^3;
                   -5*v(1)^3 + 20*(v(1)^2)*v(2) - 15*v(1)*(v(2)^2) + 4*v(2)^3];

% Compute exact Jacobian matrices A_4(W) = 3! * sum_d v_d * grad P_4(v_d)^T
A4_JA_axes = zeros(2, 2);
for d = 1:size(W_axes, 2)
    vd = W_axes(:, d);
    A4_JA_axes = A4_JA_axes + 6.0 * (vd * grad_P4_JA(vd).');
end

A4_JA_sph = zeros(2, 2);
for d = 1:size(W_sph, 2)
    vd = W_sph(:, d);
    A4_JA_sph = A4_JA_sph + 6.0 * (vd * grad_P4_JA(vd).');
end

eig_JA_axes = sort(eig(0.5 * (A4_JA_axes + A4_JA_axes.')));
eig_JA_sph  = sort(eig(0.5 * (A4_JA_sph  + A4_JA_sph.')));

fprintf('=== Benchmark J_A: Coercive Coupled Quartic (x^* = [0; 0]) ===\n');
fprintf('  A_4(I_2)   = [%6.1f, %6.1f; %6.1f, %6.1f],  eig(A_4^{sym}) = [%.2f, %.2f]\n', ...
    A4_JA_axes(1,1), A4_JA_axes(1,2), A4_JA_axes(2,1), A4_JA_axes(2,2), ...
    eig_JA_axes(1), eig_JA_axes(2));
fprintf('  A_4(W_sph) = [%6.1f, %6.1f; %6.1f, %6.1f],  eig(A_4^{sym}) = [%.2f, %.2f]\n', ...
    A4_JA_sph(1,1), A4_JA_sph(1,2), A4_JA_sph(2,1), A4_JA_sph(2,2), ...
    eig_JA_sph(1), eig_JA_sph(2));

alpha_ja = 0.17;
beta_ja  = 0.06;
xstar_ja = [0.0; 0.0];
x0_ja    = [0.5; 0.5];

[P_ja, info_ja] = build_commutator_table(alpha_ja * ones(1, N), beta_ja, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

N_cyc_ja_axes = 250;
N_cyc_ja_sph  = 4000;

res_JA_axes = run_noncommutative_opt(J_A, x0_ja, P_ja, N_cyc_ja_axes, ...
    'Directions', W_axes, 'Method', 'heun');
res_JA_sph  = run_noncommutative_opt(J_A, x0_ja, P_ja, N_cyc_ja_sph, ...
    'Directions', W_sph, 'Method', 'heun');

% Analytical isotropic reference: x_{k+1}^{ref} = x_k^{ref} - h_eff * A_4(W_sph) * x_k^{ref}
X_ref_JA = zeros(2, N_cyc_ja_sph + 1);
X_ref_JA(:, 1) = x0_ja;
for k = 1:N_cyc_ja_sph
    X_ref_JA(:, k + 1) = X_ref_JA(:, k) - info_ja.h_eff * (A4_JA_sph * X_ref_JA(:, k));
end

err_JA_axes = vecnorm(res_JA_axes.Y_outer - xstar_ja, 2, 1);
err_JA_sph  = vecnorm(res_JA_sph.Y_outer  - xstar_ja, 2, 1);
err_JA_ref  = vecnorm(X_ref_JA            - xstar_ja, 2, 1);

fprintf('  W = I_2   (250 cycles, M = %d)  : ||y_end - x^*|| = %.4f (diverges from %.4f)\n', ...
    res_JA_axes.M, err_JA_axes(end), norm(x0_ja));
fprintf('  W = W_sph (4000 cycles, M = %d): ||y_end - x^*|| = %.3e,  J_A(y_end) = %.3e\n\n', ...
    res_JA_sph.M, err_JA_sph(end), J_A(res_JA_sph.Y_outer(:, end)));

% Off-diagonal initial condition for 2D phase/contour visualization:
% Shows saddle-like attraction onto x_1 = x_2 followed by escape under W = I_2,
% versus smooth attraction into x^* = [0; 0] under W_sph.
x0_ja_phase = [0.65; 0.25];
res_JA_axes_phase = run_noncommutative_opt(J_A, x0_ja_phase, P_ja, 320, ...
    'Directions', W_axes, 'Method', 'heun');
res_JA_sph_phase  = run_noncommutative_opt(J_A, x0_ja_phase, P_ja, 2500, ...
    'Directions', W_sph, 'Method', 'heun');

%% ========================================================================
%  3. Benchmark B: Weakly Coupled Quartic J_GE(x) = (x_1 - 1)^4 + (x_1 - x_2)^4
%     (Both W = I_2 and W_sph satisfy A_4^{sym} > 0 and converge)
%% ========================================================================
J_GE = @(x) (x(1) - 1.0)^4 + (x(1) - x(2))^4;
grad_P4_GE = @(v) [4*v(1)^3 + 4*(v(1) - v(2))^3;
                   -4*(v(1) - v(2))^3];

A4_GE_axes = zeros(2, 2);
for d = 1:size(W_axes, 2)
    vd = W_axes(:, d);
    A4_GE_axes = A4_GE_axes + 6.0 * (vd * grad_P4_GE(vd).');
end

A4_GE_sph = zeros(2, 2);
for d = 1:size(W_sph, 2)
    vd = W_sph(:, d);
    A4_GE_sph = A4_GE_sph + 6.0 * (vd * grad_P4_GE(vd).');
end

eig_GE_axes = sort(eig(0.5 * (A4_GE_axes + A4_GE_axes.')));
eig_GE_sph  = sort(eig(0.5 * (A4_GE_sph  + A4_GE_sph.')));

fprintf('=== Benchmark J_GE: Weakly Coupled Quartic (x^* = [1; 1]) ===\n');
fprintf('  eig(A_4^{sym}(I_2))   = [%.2f, %.2f] > 0\n', eig_GE_axes(1), eig_GE_axes(2));
fprintf('  eig(A_4^{sym}(W_sph)) = [%.2f, %.2f] > 0\n', eig_GE_sph(1), eig_GE_sph(2));

alpha_ge = 0.12;
beta_ge  = 0.15;
xstar_ge = [1.0; 1.0];
x0_ge    = [0.0; 0.0];

[P_ge, info_ge] = build_commutator_table(alpha_ge * ones(1, N), beta_ge, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

N_cyc_ge_axes = 4000;
N_cyc_ge_sph  = 2500;

res_GE_axes = run_noncommutative_opt(J_GE, x0_ge, P_ge, N_cyc_ge_axes, ...
    'Directions', W_axes, 'Method', 'heun');
res_GE_sph  = run_noncommutative_opt(J_GE, x0_ge, P_ge, N_cyc_ge_sph, ...
    'Directions', W_sph, 'Method', 'heun');

err_GE_axes = vecnorm(res_GE_axes.Y_outer - xstar_ge, 2, 1);
err_GE_sph  = vecnorm(res_GE_sph.Y_outer  - xstar_ge, 2, 1);

fprintf('  W = I_2   (4000 cycles, M = %d) : ||y_end - x^*|| = %.3e,  J_GE(y_end) = %.3e\n', ...
    res_GE_axes.M, err_GE_axes(end), J_GE(res_GE_axes.Y_outer(:, end)));
fprintf('  W = W_sph (2500 cycles, M = %d): ||y_end - x^*|| = %.3e,  J_GE(y_end) = %.3e\n\n', ...
    res_GE_sph.M, err_GE_sph(end), J_GE(res_GE_sph.Y_outer(:, end)));

%% ========================================================================
%  4. Publication Figures (NSF / SIOPT Style)
%% ========================================================================
fs       = 20;
blue_col = [0.00, 0.447, 0.741];
red_col  = [0.90, 0.08, 0.08];
green_col= [0.10, 0.72, 0.10];

% --- Figure 1: J_A Error Convergence vs. Divergence (I_2 vs. W_sph) ---
fig1 = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 6.8, 4.8], ...
    'DefaultAxesFontSize', fs, 'DefaultTextFontSize', fs, 'DefaultLegendFontSize', fs);
ax1 = axes(fig1); hold(ax1, 'on');

semilogy(ax1, 0:N_cyc_ja_axes, err_JA_axes, '-.', ...
    'Color', blue_col, 'LineWidth', 3.0, ...
    'DisplayName', 'W = I_2 (diverges)');
semilogy(ax1, 0:N_cyc_ja_sph, err_JA_sph, '-', ...
    'Color', red_col, 'LineWidth', 3.0, ...
    'DisplayName', 'W_{sph} (filtered y_q)');
semilogy(ax1, 0:N_cyc_ja_sph, max(err_JA_ref, 1e-16), 'k--', ...
    'LineWidth', 3, ...
    'DisplayName', 'Exact (3/2)\nabla(\Delta J_A)');

set(ax1, 'YScale', 'log');
xlim(ax1, [0, N_cyc_ja_sph]);
ylim(ax1, [1e-5, 10]);
xlabel(ax1, 'Outer cycle q', 'FontSize', fs);
ylabel(ax1, 'Iterate error ||y_q - x^*||', 'FontSize', fs);
title(ax1, 'Coupled quartic J_A(x): W = I_2 vs. W_{sph}', ...
    'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax1, 'FontSize', fs, 'LegendLocation', 'southwest');
set(ax1, 'YScale', 'log');

out_ja_conv = fullfile(fig_dir, 'fig_2d_m4_ja_convergence.png');
export_paper_fig(fig1, out_ja_conv, 6.8, 4.8, 300);
fprintf('Saved -> %s\n', out_ja_conv);

% --- Figure 2: J_A 2D Level Contours & State-Space Trajectories ---
fig2 = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 9.6, 5.2]);
ax2 = axes(fig2); hold(ax2, 'on');

grid_vec = linspace(-0.25, 1.25, 220);
[X1g, X2g] = meshgrid(grid_vec, grid_vec);
Z_JA = (X1g.^2 - 2.5 .* X1g .* X2g + X2g.^2).^2 + 1.75 .* (X1g.^2) .* (X2g.^2);
contour_levels = logspace(-4, 0.6, 14);
contour(ax2, X1g, X2g, Z_JA, contour_levels, 'LineWidth', 1.2, ...
    'LineColor', [0.72, 0.72, 0.72], 'HandleVisibility', 'off');

plot(ax2, [-0.2, 1.2], [-0.2, 1.2], ':', 'Color', [0.45, 0.45, 0.45], ...
    'LineWidth', 3.0, 'DisplayName', 'x_1 = x_2');

plot(ax2, res_JA_axes_phase.Y_outer(1, :), res_JA_axes_phase.Y_outer(2, :), '-.', ...
    'Color', blue_col, 'LineWidth', 3.0, ...
    'DisplayName', 'W = I_2 (escapes)');
plot(ax2, res_JA_sph_phase.Y_outer(1, :), res_JA_sph_phase.Y_outer(2, :), '-', ...
    'Color', red_col, 'LineWidth', 3.0, ...
    'DisplayName', 'W_{sph} (converges)');

plot(ax2, x0_ja_phase(1), x0_ja_phase(2), 'ko', 'MarkerSize', 9, ...
    'MarkerFaceColor', 'w', 'LineWidth', 2.5, 'DisplayName', 'Initial x_0');
plot(ax2, 0.0, 0.0, 'p', 'Color', green_col, 'MarkerFaceColor', green_col, ...
    'MarkerSize', 14, 'LineWidth', 2.0, 'DisplayName', 'x^* = (0,0)^T');

xlim(ax2, [-0.18, 1.20]);
ylim(ax2, [-0.18, 1.20]);
axis(ax2, 'square');
xlabel(ax2, 'x_1', 'FontSize', fs);
ylabel(ax2, 'x_2', 'FontSize', fs);
title(ax2, 'Level sets & trajectories on J_A(x)', ...
    'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax2, 'FontSize', fs, 'LegendLocation', 'eastoutside');

out_ja_cont = fullfile(fig_dir, 'fig_2d_m4_ja_contours.png');
export_paper_fig(fig2, out_ja_cont, 9.6, 5.2, 300);
fprintf('Saved -> %s\n', out_ja_cont);

% % --- Figure 3: Weakly Coupled J_GE Error Decay (I_2 vs. W_sph) ---
% fig3 = figure('WindowStyle', 'normal', 'Color', 'w', 'Units', 'pixels', ...
%     'Position', [180, 180, 620, 430]);
% ax3 = axes(fig3); hold(ax3, 'on');
% 
% semilogy(ax3, 0:N_cyc_ge_axes, err_GE_axes, '-.', ...
%     'Color', blue_col, 'LineWidth', 2.8, ...
%     'DisplayName', 'Coordinate axes W = I_2');
% semilogy(ax3, 0:N_cyc_ge_sph, err_GE_sph, '-', ...
%     'Color', red_col, 'LineWidth', 3.0, ...
%     'DisplayName', 'Isotropic 4-dir. W_{sph}');
% 
% set(ax3, 'YScale', 'log');
% xlim(ax3, [0, N_cyc_ge_axes]);
% ylim(ax3, [1e-5, 3]);
% xlabel(ax3, 'Outer cycle q', 'FontSize', fs);
% ylabel(ax3, 'Iterate error ||y_q - x^*||', 'FontSize', fs);
% title(ax3, 'Weakly coupled (x_1-1)^4 + (x_1-x_2)^4', ...
%     'FontWeight', 'bold', 'FontSize', fs);
% apply_nsf_axes_style(ax3, 'FontSize', fs, 'LegendLocation', 'northeast');
% set(ax3, 'YScale', 'log');
% 
% out_ge_conv = fullfile(fig_dir, 'fig_2d_m4_weak_coupling.png');
% exportgraphics(fig3, out_ge_conv, 'Resolution', 300);
% fprintf('Saved -> %s\n', out_ge_conv);
% 
% % --- Figure 4: Combined 2-Panel Side-by-Side Figure (fig_multivariable_2d.png) ---
% fig4 = figure('WindowStyle', 'normal', 'Color', 'w', 'Units', 'pixels', ...
%     'Position', [80, 120, 1180, 430]);
% tl = tiledlayout(fig4, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
% 
% % Left tile: J_A convergence vs divergence
% axL = nexttile(tl, 1); hold(axL, 'on');
% semilogy(axL, 0:N_cyc_ja_axes, err_JA_axes, '-.', ...
%     'Color', blue_col, 'LineWidth', 2.8, ...
%     'DisplayName', 'Coordinate axes W = I_2 (diverges)');
% semilogy(axL, 0:N_cyc_ja_sph, err_JA_sph, '-', ...
%     'Color', red_col, 'LineWidth', 3.0, ...
%     'DisplayName', 'Isotropic 4-dir. W_{sph} (filtered y_q)');
% semilogy(axL, 0:N_cyc_ja_sph, max(err_JA_ref, 1e-16), 'k--', ...
%     'LineWidth', 2.2, ...
%     'DisplayName', 'Exact (3/2)\nabla(\Delta J_A) flow');
% set(axL, 'YScale', 'log');
% xlim(axL, [0, N_cyc_ja_sph]);
% ylim(axL, [1e-6, 10]);
% xlabel(axL, 'Outer cycle q', 'FontSize', fs);
% ylabel(axL, 'Iterate error ||y_q - x^*||', 'FontSize', fs);
% title(axL, '(a) Coupled quartic J_A(x): error vs. cycle', ...
%     'FontWeight', 'bold', 'FontSize', fs);
% apply_nsf_axes_style(axL, 'FontSize', fs, 'LegendLocation', 'northeast');
% set(axL, 'YScale', 'log');
% 
% % Right tile: J_A 2D level contours & phase trajectories
% axR = nexttile(tl, 2); hold(axR, 'on');
% contour(axR, X1g, X2g, Z_JA, contour_levels, 'LineWidth', 0.9, ...
%     'LineColor', [0.72, 0.72, 0.72], 'HandleVisibility', 'off');
% plot(axR, [-0.2, 1.2], [-0.2, 1.2], ':', 'Color', [0.45, 0.45, 0.45], ...
%     'LineWidth', 1.5, 'DisplayName', 'Diagonal x_1 = x_2');
% plot(axR, res_JA_axes_phase.Y_outer(1, :), res_JA_axes_phase.Y_outer(2, :), '-.', ...
%     'Color', blue_col, 'LineWidth', 2.8, ...
%     'DisplayName', 'W = I_2 trajectory (escapes)');
% plot(axR, res_JA_sph_phase.Y_outer(1, :), res_JA_sph_phase.Y_outer(2, :), '-', ...
%     'Color', red_col, 'LineWidth', 3.0, ...
%     'DisplayName', 'W_{sph} trajectory (converges)');
% plot(axR, x0_ja_phase(1), x0_ja_phase(2), 'ko', 'MarkerSize', 7.5, ...
%     'MarkerFaceColor', 'w', 'LineWidth', 1.8, 'DisplayName', 'Initial state x_0');
% plot(axR, 0.0, 0.0, 'p', 'Color', green_col, 'MarkerFaceColor', green_col, ...
%     'MarkerSize', 12, 'LineWidth', 1.5, 'DisplayName', 'Minimizer x^* = (0,0)^T');
% xlim(axR, [-0.18, 1.20]);
% ylim(axR, [-0.18, 1.20]);
% axis(axR, 'square');
% xlabel(axR, 'x_1', 'FontSize', fs);
% ylabel(axR, 'x_2', 'FontSize', fs);
% title(axR, '(b) Level sets & trajectories on J_A(x)', ...
%     'FontWeight', 'bold', 'FontSize', fs);
% apply_nsf_axes_style(axR, 'FontSize', fs, 'LegendLocation', 'northwest');
% 
% out_combined = fullfile(fig_dir, 'fig_multivariable_2d.png');
% exportgraphics(fig4, out_combined, 'Resolution', 300);
% fprintf('Saved -> %s\n', out_combined);
