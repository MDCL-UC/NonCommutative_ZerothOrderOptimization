% 1D comparison on J(x) = x^4: nested Heun (m = 4) vs. AR3.

clear; clc; close all;
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir), addpath(script_dir); end

fig_dir = fullfile(script_dir, '..', 'latex', 'figures');
if ~exist(fig_dir, 'dir')
    mkdir(fig_dir);
end

%% 1. Simple Quartic Objective J(x) = x^4 (m = 4, x^* = 0)
m     = 4;
N     = m - 1;
xstar = 0.0;
x0    = 1.0;

% Black-box objective (only J is passed to our proposed algorithm)
J  = @(x) x.^4;

% Analytical derivatives required ONLY by the 3rd-order tensor method
J1 = @(x) 4  * x.^3;   % 1st derivative (gradient)
J2 = @(x) 12 * x.^2;   % 2nd derivative (Hessian)
J3 = @(x) 24 * x;      % 3rd derivative (3rd-order tensor)
L3 = 24.0;             % Exact Lipschitz constant of J^{(3)} on R (J^{(4)} = 24)

%% 2. Proposed Derivative-Free Nested Heun Parameters (m = 4, M = 33)
alpha    = 0.20;                 % Exploration step size alpha
tau_E    = alpha * ones(1, N);   % [alpha, alpha, alpha]
tau_J    = 0.05;                 % Objective Heun step size beta
N_cycles = 1000;

[P, info] = build_commutator_table(tau_E, tau_J, ...
    'Variant', 'centered', 'Symmetrize', true, 'CollapseE', true);

res = run_noncommutative_opt(J, x0, P, N_cycles, 'Method', 'heun');

%% 3. 3rd-Order Regularized Tensor Method (Solving the Subproblem at Each Step)
% Match per-iteration contraction lambda = 24 * h_eff via H > 3*L3 = 72:
lambda_target = 24.0 * info.h_eff;
H_tensor      = 24.0 * (1.0 + (1.0 / lambda_target - 1.0)^3);
assert(H_tensor >= 3.0 * L3, 'Convexity condition H >= 3*L_3 must hold.');

X_tensor = zeros(1, N_cycles + 1);
X_tensor(1) = x0;

for k = 1:N_cycles
    xk = X_tensor(k);

    % Evaluate analytical 1st, 2nd, and 3rd derivatives at x_k
    g1 = J1(xk);
    g2 = J2(xk);
    g3 = J3(xk);

    % Solve first-order optimality equation of the convex quartic subproblem:
    %   (H/6)*s^3 + (1/2)*g3*s^2 + g2*s + g1 = 0
    if abs(xk) < 1e-15
        s_step = 0.0;
    else
        r_all = roots([H_tensor / 6.0, 0.5 * g3, g2, g1]);
        % Strict convexity (H > 24) guarantees a unique real root
        real_mask = abs(imag(r_all)) < 1e-10 * max(1.0, abs(real(r_all)));
        r_real = real(r_all(real_mask));
        % Evaluate subproblem model to confirm global minimizer if needed
        model_vals = g1 .* r_real + 0.5 * g2 .* (r_real.^2) ...
                   + (1.0 / 6.0) * g3 .* (r_real.^3) + (H_tensor / 24.0) .* (r_real.^4);
        [~, idx_min] = min(model_vals);
        s_step = r_real(idx_min);
    end

    X_tensor(k + 1) = xk + s_step;
end

% Analytical closed-form verification of the tensor iterates
X_tensor_exact = x0 * ((1.0 - lambda_target) .^ (0:N_cycles));

%% 4. Diagnostics Summary
fprintf('=== Comparison on J(x) = x^4 (m = 4, x_0 = %.1f, x^* = %.1f) ===\n', x0, xstar);
fprintf('  Proposed method  : alpha = %.3f, beta = %.3f, M = %d, h_eff = %.4e\n', ...
    alpha, tau_J, info.M, info.h_eff);
fprintf('  3rd-order tensor : p = 3, L_3 = %.1f, H = %.4e (>= 3*L_3 = %.1f)\n', ...
    L3, H_tensor, 3.0 * L3);
fprintf('  Contraction rate : lambda = 24*h_eff = %.6f  (1 - lambda = %.6f)\n', ...
    lambda_target, 1.0 - lambda_target);
fprintf('  Subproblem check : max |X_tensor - X_closed_form| = %.3e\n', ...
    max(abs(X_tensor - X_tensor_exact)));
fprintf('  Trajectory match : max |X_outer  - X_tensor|      = %.3e\n', ...
    max(abs(res.X_outer - X_tensor)));
fprintf('                     max |Y_outer  - X_tensor|      = %.3e\n', ...
    max(abs(res.Y_outer - X_tensor)));
fprintf('  Final errors at k = %d:\n', N_cycles);
fprintf('    Proposed filtered |y_end - x^*| = %.3e,  J(y_end) = %.3e\n', ...
    abs(res.Y_outer(end) - xstar), J(res.Y_outer(end)));
fprintf('    Proposed cycle    |x_end - x^*| = %.3e,  J(x_end) = %.3e\n', ...
    abs(res.X_outer(end) - xstar), J(res.X_outer(end)));
fprintf('    3rd-order tensor  |x_end - x^*| = %.3e,  J(x_end) = %.3e\n', ...
    abs(X_tensor(end) - xstar), J(X_tensor(end)));

%% 5. Figure: Proposed m = 4 Method vs. 3rd-Order Tensor Method on J(x) = x^4
fs        = 14;
red_col   = [0.90, 0.08, 0.08];
green_col = [0.10, 0.72, 0.10];
cyc_axis  = 0:N_cycles;

fig = figure('WindowStyle', 'normal', 'Color', 'w', 'Units', 'pixels', ...
    'Position', [120, 120, 660, 430]);
ax = axes(fig); hold(ax, 'on');

plot(ax, cyc_axis, res.Y_outer, '-', ...
    'Color', red_col, ...
    'LineWidth', 3.2, ...
    'DisplayName', 'Proposed m = 4 (derivative-free, filtered y_k)');
plot(ax, cyc_axis, X_tensor, 'k--', ...
    'LineWidth', 2.4, ...
    'DisplayName', '3rd-order tensor method (uses J'', J'''', J^{(3)})');
yline(ax, xstar, '--', ...
    'Color', green_col, ...
    'LineWidth', 2.0, ...
    'DisplayName', 'x^* = 0');

xlim(ax, [0, N_cycles]);
ylim(ax, [-0.05, 1.05]);
xlabel(ax, 'Iteration / outer cycle k', 'FontSize', fs);
ylabel(ax, 'State', 'FontSize', fs);
title(ax, 'Comparison on J(x) = x^4: proposed m = 4 vs. 3rd-order tensor method', ...
    'FontWeight', 'bold', 'FontSize', fs);
apply_nsf_axes_style(ax, 'FontSize', fs, 'LegendLocation', 'northeast');

out_png = fullfile(fig_dir, 'fig_1d_m4_vs_tensor_x4.png');
exportgraphics(fig, out_png, 'Resolution', 300);
fprintf('  Saved comparison figure -> %s\n', out_png);
