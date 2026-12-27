% Online flatness-degree estimation via Chebyshev nodes (1D and 2D).

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% 1. Precompute Chebyshev Nodes and Exact Even-Order Extractors (Sec. 6.1)
Q   = 4;             % m_max = 2*Q = 8
N_c = 2 * Q + 1;     % N_c = 9 Chebyshev zeros

theta = (2 * (1:N_c) - 1) * pi / (2 * N_c);
u     = cos(theta).';                          % N_c x 1 Chebyshev nodes

U_even = zeros(Q, Q);
for q = 1:Q
    for k = q:Q
        U_even(q, k) = ((-1)^(k - q)) * k * factorial(k + q - 1) ...
            / (factorial(k - q) * factorial(2 * q)) * (2^(2 * q));
    end
end

L_even = zeros(Q, N_c);
for q = 1:Q
    for k = q:Q
        L_even(q, :) = L_even(q, :) + (2 / N_c) * U_even(q, k) * cos(2 * k * theta);
    end
end

% Verify Lemma 6.1 (parity cancellation and exact monomial extraction)
err_const = max(abs(L_even * ones(N_c, 1)));
err_odd   = max(abs(L_even * (u .^ 3)));
err_even  = max(max(abs(L_even * (u .^ (2 * (1:Q))) - eye(Q))));
fprintf('=== Lemma 6.1 Verification (Q = %d, N_c = %d) ===\n', Q, N_c);
fprintf('  max |l_{2q}^T 1|          = %.3e\n', err_const);
fprintf('  max |l_{2q}^T u^3|        = %.3e\n', err_odd);
fprintf('  max |l_{2q}^T u^{2p}-d_qp|= %.3e\n\n', err_even);

%% 2. 1D Unknown-m Adaptive Benchmark: J(x) = (x - 1)^{m^*} + 5
m_list = [2, 4, 6, 8];
xstar_1d = 1.0;
x0_1d    = 1.18;
r_1d     = 0.15;
P_1d     = 10;
tau_1d   = 0.12 * ones(1, Q);

% Order-specific step sizes satisfying beta_m = c_beta * alpha_m^{(m+1)/3}
alpha_1d = [0.12, 0.22, 0.30, 0.38];
c_beta_1d = 0.80;
beta_1d  = c_beta_1d * (alpha_1d .^ ((m_list + 1) / 3));

P_tab_1d = cell(1, Q);
for q = 1:Q
    N_ord = m_list(q) - 1;
    P_tab_1d{q} = build_commutator_table(alpha_1d(q) * ones(1, N_ord), beta_1d(q), ...
        'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
end

N_cyc_1d = 2500;
err_1d   = zeros(length(m_list), N_cyc_1d + 1);
mhat_1d  = zeros(length(m_list), N_cyc_1d);

fprintf('=== 1D Unknown-m Adaptive Optimization (x_0 = %.2f, x^* = %.2f) ===\n', x0_1d, xstar_1d);
for idx = 1:length(m_list)
    m_true = m_list(idx);
    J_1d = @(x) (x - xstar_1d)^m_true + 5.0;

    x_curr = x0_1d;
    err_1d(idx, 1) = abs(x_curr - xstar_1d);
    m_hat = 2 * Q;

    for cyc = 1:N_cyc_1d
        if mod(cyc - 1, P_1d) == 0
            c_hat = estimate_cheb_coeffs(J_1d, x_curr, 1.0, r_1d, u, L_even);
            active = find(c_hat > tau_1d, 1, 'first');
            if isempty(active)
                m_hat = 2 * Q;
            else
                m_hat = 2 * active;
            end
        end
        mhat_1d(idx, cyc) = m_hat;
        q_idx = m_hat / 2;

        res_step = run_noncommutative_opt(J_1d, x_curr, P_tab_1d{q_idx}, 1, ...
            'Directions', 1.0, 'Method', 'heun');
        x_curr = res_step.X_outer(:, end);
        err_1d(idx, cyc + 1) = abs(x_curr - xstar_1d);
    end

    fprintf('  m^* = %d : final |x_K - x^*| = %.3e, final m_hat = %d\n', ...
        m_true, err_1d(idx, end), mhat_1d(idx, end));
end
fprintf('\n');

%% 3. 2D Unknown-m Adaptive Benchmark: J_A(x) + 3 (m^* = 4, x^* = [0; 0])
J_A = @(x) (x(1)^2 - 2.5 * x(1) * x(2) + x(2)^2)^2 + 1.75 * (x(1)^2) * (x(2)^2) + 3.0;
s2 = 1.0 / sqrt(2.0);
W_sph_2d = [1.0, 0.0,  s2,  s2;
            0.0, 1.0,  s2, -s2];

xstar_2d = [0.0; 0.0];
x0_2d    = [0.5; 0.5];
r_2d     = 0.25;
P_2d     = 20;
tau_2d   = 1e-1 * ones(1, Q);

% Order-specific probing sets in R^2 (W_sph_2d is isotropic up to order 4;
% add 8-direction stencil for m = 6, 8 if ever triggered)
theta8 = (0:7) * (pi / 8);
W_iso8 = [cos(theta8); sin(theta8)];
W_list_2d = {eye(2), W_sph_2d, W_iso8, W_iso8};

alpha_2d = [0.12, 0.14, 0.22, 0.30];
beta_2d  = [0.12, 0.20, 0.10, 0.10];
P_tab_2d = cell(1, Q);
for q = 1:Q
    N_ord = m_list(q) - 1;
    P_tab_2d{q} = build_commutator_table(alpha_2d(q) * ones(1, N_ord), beta_2d(q), ...
        'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);
end

N_cyc_2d = 2000;

% (a) Adaptive Chebyshev-threshold algorithm
err_2d_adapt  = zeros(1, N_cyc_2d + 1);
mhat_2d_adapt = zeros(1, N_cyc_2d);
x_curr = x0_2d;
err_2d_adapt(1) = norm(x_curr - xstar_2d);
m_hat = 2 * Q;
c_hat_x0 = estimate_cheb_coeffs(J_A, x0_2d, W_sph_2d, r_2d, u, L_even);

for cyc = 1:N_cyc_2d
    if mod(cyc - 1, P_2d) == 0
        c_hat = estimate_cheb_coeffs(J_A, x_curr, W_sph_2d, r_2d, u, L_even);
        active = find(c_hat > tau_2d, 1, 'first');
        if isempty(active)
            m_hat = 2 * Q;
        else
            m_hat = 2 * active;
        end
    end
    mhat_2d_adapt(cyc) = m_hat;
    q_idx = m_hat / 2;

    res_step = run_noncommutative_opt(J_A, x_curr, P_tab_2d{q_idx}, 1, ...
        'Directions', W_list_2d{q_idx}, 'Method', 'heun');
    x_curr = res_step.X_outer(:, end);
    err_2d_adapt(cyc + 1) = norm(x_curr - xstar_2d);
end

% (b) Oracle m = 4 solver with W_sph
res_2d_oracle = run_noncommutative_opt(J_A, x0_2d, P_tab_2d{2}, N_cyc_2d, ...
    'Directions', W_sph_2d, 'Method', 'heun');
err_2d_oracle = vecnorm(res_2d_oracle.Y_outer - xstar_2d, 2, 1);

% (c) Mismatched m = 2 solver with I_2
res_2d_m2 = run_noncommutative_opt(J_A, x0_2d, P_tab_2d{1}, N_cyc_2d, ...
    'Directions', eye(2), 'Method', 'heun');
err_2d_m2 = vecnorm(res_2d_m2.Y_outer - xstar_2d, 2, 1);

fprintf('=== 2D Unknown-m Benchmark J_A(x) + 3 (m^* = 4) ===\n');
fprintf('  c_hat(x_0) = [%.4f, %.4f, %.4f, %.4f]\n', c_hat_x0);
fprintf('  Adaptive final ||x_K - x^*|| = %.3e (m_hat = %d)\n', err_2d_adapt(end), mhat_2d_adapt(end));
fprintf('  Oracle m=4 final ||x_K - x^*|| = %.3e\n', err_2d_oracle(end));
fprintf('  Mismatched m=2 final ||x_K - x^*|| = %.3e\n\n', err_2d_m2(end));

%% 4. Generate Publication Figures
fs = 20;
cols = {[0.00, 0.45, 0.74], [0.85, 0.33, 0.10], [0.47, 0.67, 0.19], [0.49, 0.18, 0.56]};

% --- Figure 1: 1D Unknown-m Adaptive Optimization ---
fig1 = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 12.8, 4.8]);
tl1 = tiledlayout(fig1, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax1 = nexttile(tl1, 1); hold(ax1, 'on');
for idx = 1:length(m_list)
    semilogy(ax1, 0:N_cyc_1d, err_1d(idx, :), '-', 'Color', cols{idx}, 'LineWidth', 3, ...
        'DisplayName', sprintf('m^* = %d', m_list(idx)));
end
set(ax1, 'YScale', 'log');
xlim(ax1, [0, N_cyc_1d]);
xlabel(ax1, 'Outer cycle k', 'FontSize', fs);
ylabel(ax1, 'Iterate error |x_k - x^*|', 'FontSize', fs);
title(ax1, 'Adaptive 1D convergence (J(x^*) = 5)', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax1, 'FontSize', fs, 'LegendLocation', 'northeast');
set(ax1, 'YScale', 'log');

ax2 = nexttile(tl1, 2); hold(ax2, 'on');
for idx = 1:length(m_list)
    stairs(ax2, 1:N_cyc_1d, mhat_1d(idx, :), '-', 'Color', cols{idx}, 'LineWidth', 3, ...
        'DisplayName', sprintf('m^* = %d', m_list(idx)));
end
xlim(ax2, [1, N_cyc_1d]);
ylim(ax2, [1, 9]);
yticks(ax2, m_list);
xlabel(ax2, 'Outer cycle k', 'FontSize', fs);
ylabel(ax2, 'Estimated degree m_k', 'FontSize', fs);
title(ax2, 'Online Chebyshev degree locking', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax2, 'FontSize', fs, 'LegendLocation', 'east');

out_1d = fullfile(fig_dir, 'fig_unknown_m_1d.png');
export_paper_fig(fig1, out_1d, 12.8, 4.8, 300);
fprintf('Saved -> %s\n', out_1d);

% --- Figure 2: 2D Unknown-m Adaptive Optimization on J_A(x) + 3 ---
fig2 = figure('WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
    'Units', 'inches', 'Position', [1, 1, 12.8, 4.8]);
tl2 = tiledlayout(fig2, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax3 = nexttile(tl2, 1); hold(ax3, 'on');
semilogy(ax3, 0:N_cyc_2d, err_2d_m2, '-.', 'Color', cols{4}, 'LineWidth', 3.0, ...
    'DisplayName', 'Mismatched m = 2');
semilogy(ax3, 0:N_cyc_2d, err_2d_oracle, '--', 'Color', cols{1}, 'LineWidth', 3.0, ...
    'DisplayName', 'Known m = 4 (W_{sph})');
semilogy(ax3, 0:N_cyc_2d, err_2d_adapt, '-', 'Color', cols{2}, 'LineWidth', 3.0, ...
    'DisplayName', 'Adaptive (Chebyshev)');
set(ax3, 'YScale', 'log');
xlim(ax3, [0, N_cyc_2d]);
xlabel(ax3, 'Outer cycle k', 'FontSize', fs);
ylabel(ax3, 'Iterate error ||x_k - x^*||', 'FontSize', fs);
title(ax3, '2D J_A(x)+3: adaptive vs. fixed', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax3, 'FontSize', fs, 'LegendLocation', 'east');
set(ax3, 'YScale', 'log');

ax4 = nexttile(tl2, 2); hold(ax4, 'on');
stairs(ax4, 1:N_cyc_2d, mhat_2d_adapt, '-', 'Color', cols{2}, 'LineWidth', 3, ...
    'DisplayName', 'Estimated m_k');
yline(ax4, 4, '--k', 'LineWidth', 3.0, 'DisplayName', 'True degree m^* = 4');
xlim(ax4, [1, N_cyc_2d]);
ylim(ax4, [1, 9]);
yticks(ax4, m_list);
xlabel(ax4, 'Outer cycle k', 'FontSize', fs);
ylabel(ax4, 'Estimated degree m_k', 'FontSize', fs);
title(ax4, '2D J_A(x)+3: degree locking to m^* = 4', 'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax4, 'FontSize', fs, 'LegendLocation', 'northeast');

out_2d = fullfile(fig_dir, 'fig_unknown_m_2d_ja.png');
export_paper_fig(fig2, out_2d, 12.8, 4.8, 300);
fprintf('Saved -> %s\n', out_2d);

%% Helper Function
function c_hat = estimate_cheb_coeffs(J, x, W_id, r, u, L_even)
    [Q, N_c] = size(L_even);
    K_id = size(W_id, 2);
    c_hat = zeros(1, Q);
    for d = 1:K_id
        v = W_id(:, d);
        y = zeros(N_c, 1);
        for j = 1:N_c
            y(j) = J(x + r * u(j) * v);
        end
        for q = 1:Q
            c_hat(q) = c_hat(q) + (1 / K_id) * (L_even(q, :) * y) / (r^(2 * q));
        end
    end
end
