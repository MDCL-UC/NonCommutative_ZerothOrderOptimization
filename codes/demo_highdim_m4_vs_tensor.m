% 8D coupled quartic benchmark: zeroth-order nested Heun (m=4, W_8) vs. m=2 vs. AR3.

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% 1. Problem Setup in R^8 (Coupled Uniformly Convex Quartic, J^* = 5)
n = 8;
m = 4;
N = m - 1;
J_offset = 5.0;

Q = eye(n) + 0.25 * diag(ones(n - 1, 1), 1) + 0.25 * diag(ones(n - 1, 1), -1);
A_cyc = zeros(n, n); % row r is a_r^T = (e_r - e_{r+1})^T
for r = 1:n
    r_next = mod(r, n) + 1;
    A_cyc(r, r)      =  1.0;
    A_cyc(r, r_next) = -1.0;
end
L_cyc = A_cyc.' * A_cyc; % cyclic graph Laplacian

J_8 = @(x) 0.25 * (x.' * x)^2 + 0.5 * (x.' * (Q * x))^2 ...
         + 0.25 * sum((A_cyc * x).^4) + J_offset;

xstar = zeros(n, 1);
x0    = [0.35; -0.25; 0.30; -0.20; 0.25; -0.35; 0.20; -0.30];

%% 2. Construct and Verify Exact Order-4 Isotropic Matrix W_8 in R^{8 x 80}
H8 = zeros(n, 64);
col = 0;
for idx = 0:63
    bits = bitget(idx, 1:6); % [b1 b2 b3 b4 b6 b7]
    b1 = bits(1); b2 = bits(2); b3 = bits(3);
    b4 = bits(4); b6 = bits(5); b7 = bits(6);
    b5 = mod(b1 + b2 + b3 + b4, 2);
    b8 = mod(b1 + b2 + b3 + b6 + b7, 2);
    c  = [b1; b2; b3; b4; b5; b6; b7; b8];
    col = col + 1;
    H8(:, col) = (1.0 - 2.0 * c) / sqrt(n);
end

W_8 = [eye(n), eye(n), H8]; % 8 x 80 equal-weight unit-column matrix
K_8 = size(W_8, 2);

% Verify exact order-4 spherical moments of W_8
err_m4   = 0;
err_m22  = 0;
err_m31  = 0;
err_m211 = 0;
err_m1111 = 0;
for i = 1:n
    err_m4 = max(err_m4, abs(mean(W_8(i,:).^4) - 3/(n*(n+2))));
    for j = 1:n
        if j ~= i
            err_m22 = max(err_m22, abs(mean((W_8(i,:).^2).*(W_8(j,:).^2)) - 1/(n*(n+2))));
            err_m31 = max(err_m31, abs(mean((W_8(i,:).^3).*W_8(j,:))));
            for k = (j+1):n
                if k ~= i
                    err_m211 = max(err_m211, abs(mean((W_8(i,:).^2).*W_8(j,:).*W_8(k,:))));
                    for l = (k+1):n
                        if l ~= i
                            err_m1111 = max(err_m1111, abs(mean(W_8(i,:).*W_8(j,:).*W_8(k,:).*W_8(l,:))));
                        end
                    end
                end
            end
        end
    end
end
fprintf('=== Exact Order-4 Isotropy Verification for W_8 (n = %d, K = %d) ===\n', n, K_8);
fprintf('  max |E[v_i^4] - 3/(n(n+2))|    = %.3e\n', err_m4);
fprintf('  max |E[v_i^2 v_j^2] - 1/(n(n+2))| = %.3e\n', err_m22);
fprintf('  max |odd degree-4 moments|     = %.3e\n\n', max([err_m31, err_m211, err_m1111]));

% Exact linear operator A_4(W_8) = 3 * grad(Delta J_8)(x) = A4_exact * x
A4_exact = 3.0 * (20.0 * eye(n) + 32.0 * Q + 8.0 * (Q * Q) + 12.0 * L_cyc);
eig_A4   = sort(eig(A4_exact));
fprintf('=== Linearized Iterated-Laplacian Operator A_4(W_8) ===\n');
fprintf('  lambda_min(A_4) = %.2f,  lambda_max(A_4) = %.2f\n\n', eig_A4(1), eig_A4(end));

%% 3. Verify Exact Analytical Derivatives (g, H, T3) for White-Box AR3
[g0, H0, T0] = eval_J8_derivatives(x0, Q, A_cyc);
eps_fd = 1e-6;
g_fd = zeros(n, 1);
for i = 1:n
    ei = zeros(n, 1); ei(i) = 1;
    g_fd(i) = (J_8(x0 + eps_fd*ei) - J_8(x0 - eps_fd*ei)) / (2*eps_fd);
end
H_fd = zeros(n, n);
for j = 1:n
    ej = zeros(n, 1); ej(j) = 1;
    [gp, ~, ~] = eval_J8_derivatives(x0 + eps_fd*ej, Q, A_cyc);
    [gm, ~, ~] = eval_J8_derivatives(x0 - eps_fd*ej, Q, A_cyc);
    H_fd(:, j) = (gp - gm) / (2*eps_fd);
end
T_fd = zeros(n, n, n);
for k = 1:n
    ek = zeros(n, 1); ek(k) = 1;
    [~, Hp, ~] = eval_J8_derivatives(x0 + eps_fd*ek, Q, A_cyc);
    [~, Hm, ~] = eval_J8_derivatives(x0 - eps_fd*ek, Q, A_cyc);
    T_fd(:, :, k) = (Hp - Hm) / (2*eps_fd);
end
fprintf('=== Finite-Difference Check for White-Box AR3 Oracles ===\n');
fprintf('  ||g - g_fd||_inf = %.2e,  ||H - H_fd||_inf = %.2e,  ||T - T_fd||_inf = %.2e\n\n', ...
    max(abs(g0 - g_fd)), max(abs(H0(:) - H_fd(:))), max(abs(T0(:) - T_fd(:))));

%% 4. Run Zeroth-Order Proposed Method (m = 4, W_8, J^* = 5)
alpha_m4 = 0.18;
beta_m4  = 0.02;
N_cyc_m4 = 600;

[P_m4, info_m4] = build_commutator_table(alpha_m4 * ones(1, N), beta_m4, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

t_start_m4 = tic;
res_m4 = run_noncommutative_opt(J_8, x0, P_m4, N_cyc_m4, ...
    'Directions', W_8, 'Method', 'heun');
time_m4_total = toc(t_start_m4);

err_m4_vec = vecnorm(res_m4.Y_outer - xstar, 2, 1);
t_m4_grid  = linspace(0, time_m4_total, N_cyc_m4 + 1);

% Analytical reference: x_{k+1}^{ref} = x_k^{ref} - h_eff * A4_exact * x_k^{ref}
X_ref = zeros(n, N_cyc_m4 + 1);
X_ref(:, 1) = x0;
for k = 1:N_cyc_m4
    X_ref(:, k + 1) = X_ref(:, k) - info_m4.h_eff * (A4_exact * X_ref(:, k));
end
err_ref_vec = vecnorm(X_ref - xstar, 2, 1);

%% 5. Run Zeroth-Order First-Order Baseline (m = 2, I_8, J^* = 5)
alpha_m2 = 0.08;
beta_m2  = 0.05;
N_cyc_m2 = N_cyc_m4;

[P_m2, ~] = build_commutator_table(alpha_m2, beta_m2, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

t_start_m2 = tic;
res_m2 = run_noncommutative_opt(J_8, x0, P_m2, N_cyc_m2, ...
    'Directions', eye(n), 'Method', 'heun');
time_m2_total = toc(t_start_m2);

err_m2_vec = vecnorm(res_m2.Y_outer - xstar, 2, 1);
t_m2_grid  = linspace(0, time_m2_total, N_cyc_m2 + 1);

%% 6. Run White-Box Third-Order Regularized Tensor Method (AR3, p = 3)
%  Solves min_{s in R^8} { g^T s + (1/2) s^T H s + (1/6) T[s,s,s] + (H_reg/24)||s||^4 }
%  at every outer iteration using damped Newton on the strictly convex subproblem.
H_reg    = 150.0; % >= 3*L_3 (L_3 <= 45)
N_it_ar3 = 40;

X_ar3      = zeros(n, N_it_ar3 + 1);
t_ar3_grid = zeros(1, N_it_ar3 + 1);
X_ar3(:, 1) = x0;
inner_newton_total = 0;

t_start_ar3 = tic;
for k = 1:N_it_ar3
    xk = X_ar3(:, k);
    [gk, Hk, Tk] = eval_J8_derivatives(xk, Q, A_cyc);
    [sk, n_inner] = solve_ar3_subproblem(gk, Hk, Tk, H_reg);
    inner_newton_total = inner_newton_total + n_inner;
    X_ar3(:, k + 1) = xk + sk;
    t_ar3_grid(k + 1) = toc(t_start_ar3);
end
time_ar3_total = t_ar3_grid(end);
err_ar3_vec = vecnorm(X_ar3 - xstar, 2, 1);

%% 7. Print Comprehensive Comparison Summary (Same Machine)
mem_zo_m4 = n;                 % O(n) state vector (8 floats)
mem_ar3   = n + n^2 + n^3;     % g (n) + H (n^2) + T3 (n^3) = 584 floats

fprintf('=== Higher-Dimensional (n = %d) Comparison Summary (J_8(x^*) = 5) ===\n', n);
fprintf('  Method                          | Info Needed       | Model Mem | Steps | Total Time (s) | Time/Step (ms) | Final ||x - x^*||\n');
fprintf('  -------------------------------------------------------------------------------------------------------------------------------\n');
fprintf('  ZO Nested Heun m=4 (W_8, K=80)  | Scalar J(x) only  | %4d (n)  | %5d | %14.4f | %14.4f | %.3e\n', ...
    mem_zo_m4, N_cyc_m4, time_m4_total, 1e3*time_m4_total/N_cyc_m4, err_m4_vec(end));
fprintf('  ZO First-Order m=2 (I_8, K=8)   | Scalar J(x) only  | %4d (n)  | %5d | %14.4f | %14.4f | %.3e\n', ...
    mem_zo_m4, N_cyc_m2, time_m2_total, 1e3*time_m2_total/N_cyc_m2, err_m2_vec(end));
fprintf('  White-Box AR3 Tensor (p=3)      | g, H, T3 + L_3    | %4d (n^3)| %5d | %14.4f | %14.4f | %.3e (avg %.1f Newton/it)\n\n', ...
    mem_ar3, N_it_ar3, time_ar3_total, 1e3*time_ar3_total/N_it_ar3, err_ar3_vec(end), inner_newton_total/N_it_ar3);

% Scaling comparison for memory across dimensions
fprintf('=== Model Memory Scaling (State O(n) vs. AR3 Tensor n + n^2 + n^3) ===\n');
for d_test = [2, 4, 8, 16, 32, 64]
    fprintf('  n = %2d : ZO state = %4d floats | AR3 tensors = %7d floats (ratio %.1fx)\n', ...
        d_test, d_test, d_test + d_test^2 + d_test^3, (d_test + d_test^2 + d_test^3)/d_test);
end
fprintf('\n');

%% 8. Generate Publication-Quality 2-Panel Figure (Minimum Font Size 20 pt)
fs = 20;
blue_col   = [0.00, 0.45, 0.74];
red_col    = [0.85, 0.33, 0.10];
green_col  = [0.20, 0.63, 0.17];
purple_col = [0.49, 0.18, 0.56];

fig = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 12.8, 4.8]);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% --- Left Panel: Iterate Error vs. Outer Cycle / Iteration ---
ax1 = nexttile(tl, 1); hold(ax1, 'on');
semilogy(ax1, 0:N_cyc_m2, err_m2_vec, '-.', 'Color', purple_col, 'LineWidth', 3.0, ...
    'DisplayName', 'Zeroth-order m=2 (I_8)');
semilogy(ax1, 0:N_cyc_m4, err_ref_vec, ':', 'Color', [0.25, 0.25, 0.25], 'LineWidth', 3.0, ...
    'DisplayName', 'Ref. 3\nabla(\Delta J_8)');
semilogy(ax1, 0:N_cyc_m4, err_m4_vec, '-', 'Color', red_col, 'LineWidth', 3.2, ...
    'DisplayName', 'Zeroth-order m=4 (W_8)');
semilogy(ax1, 0:N_it_ar3, err_ar3_vec, '--s', 'Color', blue_col, 'LineWidth', 3.0, ...
    'MarkerSize', 6, 'MarkerIndices', 1:5:(N_it_ar3+1), ...
    'DisplayName', 'Model-based AR3 (p=3)');

set(ax1, 'YScale', 'log');
xlim(ax1, [0, N_cyc_m4]);
ylim(ax1, [1e-5, 2]);
xlabel(ax1, 'Outer cycle / iteration k', 'FontSize', fs);
ylabel(ax1, 'Iterate error ||y_k - x^*||', 'FontSize', fs);
title(ax1, '8D coupled quartic (J^* = 5)', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax1, 'FontSize', fs, 'LegendLocation', 'east');
set(ax1, 'YScale', 'log');

% --- Right Panel: Tensor Model Storage Scaling vs. Dimension n ---
ax2 = nexttile(tl, 2); hold(ax2, 'on');
n_grid   = [2, 4, 8, 12, 16, 24, 32, 48, 64];
mem_zo   = n_grid;
mem_ar3g = n_grid + n_grid.^2 + n_grid.^3;

semilogy(ax2, n_grid, mem_ar3g, '-o', 'Color', blue_col, 'LineWidth', 3.0, ...
    'MarkerSize', 8, 'MarkerFaceColor', blue_col, ...
    'DisplayName', 'AR3 model: n + n^2 + n^3');
semilogy(ax2, n_grid, mem_zo, '-s', 'Color', red_col, 'LineWidth', 3.0, ...
    'MarkerSize', 8, 'MarkerFaceColor', red_col, ...
    'DisplayName', 'Zeroth-order Heun: n');
xline(ax2, n, '--k', 'LineWidth', 3.0, 'DisplayName', sprintf('Benchmark n = %d', n));

set(ax2, 'YScale', 'log');
xlim(ax2, [2, 64]);
xlabel(ax2, 'Problem dimension n', 'FontSize', fs);
ylabel(ax2, 'Model memory (floats)', 'FontSize', fs);
title(ax2, 'Per-step memory scaling', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax2, 'FontSize', fs, 'LegendLocation', 'east');
set(ax2, 'YScale', 'log');

out_path = fullfile(fig_dir, 'fig_highdim_m4_vs_tensor.png');
export_paper_fig(fig, out_path, 12.8, 4.8, 300);
fprintf('Saved -> %s\n', out_path);

%% Local Helper Functions
function [g, H, T] = eval_J8_derivatives(x, Q, A_cyc)
    n = numel(x);
    r2 = x.' * x;
    w  = Q * x;
    q  = x.' * w;
    ax = A_cyc * x;

    % Gradient
    g = r2 * x + 2.0 * q * w + A_cyc.' * (ax.^3);

    % Hessian
    H = r2 * eye(n) + 2.0 * (x * x.') ...
      + 2.0 * q * Q + 4.0 * (w * w.') ...
      + 3.0 * (A_cyc.' * ((ax.^2) .* A_cyc));

    % Explicit 3rd-order tensor T(i,j,k) = d^3 J_8 / (dx_i dx_j dx_k)
    T = zeros(n, n, n);
    I_n = eye(n);
    for k = 1:n
        % From (1/4)||x||^4: 2*(x_i delta_jk + x_j delta_ik + x_k delta_ij)
        T1_k = 2.0 * (x * I_n(:, k).' + I_n(:, k) * x.' + x(k) * I_n);
        % From (1/2)(x^T Q x)^2: 4*(Q_ij w_k + Q_ik w_j + Q_jk w_i)
        T2_k = 4.0 * (w(k) * Q + Q(:, k) * w.' + w * Q(:, k).');
        % From (1/4) sum (a_r^T x)^4: 6 * sum_r (a_r^T x) a_{r,k} (a_r a_r^T)
        weights_k = 6.0 * ax .* A_cyc(:, k);
        T3_k = A_cyc.' * (weights_k .* A_cyc);
        T(:, :, k) = T1_k + T2_k + T3_k;
    end
end

function [s, iters] = solve_ar3_subproblem(g, H, T, H_reg)
    % Solve strictly convex quartic subproblem via damped Newton:
    %   min_s  g^T s + 0.5 s^T H s + (1/6) T[s,s,s] + (H_reg/24)||s||^4
    n = numel(g);
    s = zeros(n, 1);
    I_n = eye(n);

    for iters = 1:50
        % Contract T[., s, s] and T[., ., s]
        Ts = zeros(n, n);
        for k = 1:n
            Ts = Ts + T(:, :, k) * s(k);
        end
        Tss = Ts * s;

        sn2 = s.' * s;
        grad_m = g + H * s + 0.5 * Tss + (H_reg / 6.0) * sn2 * s;
        if norm(grad_m) < 1e-12
            break;
        end
        hess_m = H + Ts + (H_reg / 6.0) * (sn2 * I_n + 2.0 * (s * s.'));
        % Regularize slightly if needed near s = 0
        step = -(hess_m + 1e-12 * I_n) \ grad_m;

        % Backtracking line search on model value m(s)
        m_curr = g.' * s + 0.5 * (s.' * (H * s)) + (1.0 / 6.0) * (s.' * Tss) ...
               + (H_reg / 24.0) * (sn2^2);
        tau = 1.0;
        while tau > 1e-8
            s_try = s + tau * step;
            Ts_try = zeros(n, n);
            for k = 1:n
                Ts_try = Ts_try + T(:, :, k) * s_try(k);
            end
            m_try = g.' * s_try + 0.5 * (s_try.' * (H * s_try)) ...
                  + (1.0 / 6.0) * (s_try.' * (Ts_try * s_try)) ...
                  + (H_reg / 24.0) * ((s_try.' * s_try)^2);
            if m_try <= m_curr + 1e-4 * tau * (grad_m.' * step)
                break;
            end
            tau = 0.5 * tau;
        end
        s = s + tau * step;
    end
end
