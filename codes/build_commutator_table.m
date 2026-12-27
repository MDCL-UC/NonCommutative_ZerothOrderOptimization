function [P, info] = build_commutator_table(tau_E, tau_J, varargin)
% Build nested non-commutative switching table P = [u1, u2, tau].
%   Options: 'Variant' ('centered'|'uncentered'), 'Symmetrize' (true|false),
%            'CollapseE' (true|false).

    % Parse and validate inputs
    p = inputParser;
    addRequired(p, 'tau_E', @(v) isnumeric(v) && isvector(v) && ~isempty(v) && all(isfinite(v)) && all(v > 0));
    addRequired(p, 'tau_J', @(s) isnumeric(s) && isscalar(s) && isfinite(s) && s > 0);
    addParameter(p, 'Variant', 'centered', @(s) ischar(s) || isstring(s));
    addParameter(p, 'Symmetrize', true, @(b) islogical(b) && isscalar(b));
    addParameter(p, 'CollapseE', true, @(b) islogical(b) && isscalar(b));
    parse(p, tau_E, tau_J, varargin{:});

    tau_E      = double(p.Results.tau_E(:).');
    tau_J      = double(p.Results.tau_J);
    variant    = lower(char(p.Results.Variant));
    symmetrize = p.Results.Symmetrize;
    collapseE  = p.Results.CollapseE;
    N          = numel(tau_E);

    if ~ismember(variant, {'centered', 'uncentered'})
        error('build_commutator_table:InvalidVariant', ...
            'Variant must be ''centered'' or ''uncentered''.');
    end

    tau_J_block = tau_J;
    if symmetrize
        tau_J_block = 0.5 * tau_J;
    end

    % Base Level r = 1: first-order commutator [E_v, D_{J,v}] = -D_v J * v
    t1 = tau_E(1);
    if strcmp(variant, 'centered')
        P = [ +1,  0, 0.5 * t1;
               0, +1, tau_J_block;
              -1,  0, t1;
               0, -1, tau_J_block;
              +1,  0, 0.5 * t1 ];
    else
        P = [ +1,  0, t1;
               0, +1, tau_J_block;
              -1,  0, t1;
               0, -1, tau_J_block ];
    end

    % Recursive Levels r = 2 .. N using the true group-theoretic inverse word
    for r = 2:N
        tr = tau_E(r);
        P_inv = [-P(end:-1:1, 1), -P(end:-1:1, 2), P(end:-1:1, 3)];
        if strcmp(variant, 'centered')
            P = [ +1, 0, 0.5 * tr;
                   P;
                  -1, 0, tr;
                   P_inv;
                  +1, 0, 0.5 * tr ];
        else
            P = [ +1, 0, tr;
                   P;
                  -1, 0, tr;
                   P_inv ];
        end
    end

    % Optional antipodal symmetrization (eliminates O(tau_J^2) bias and
    % interior D_J mean-shift filter lag while keeping exact h_eff)
    if symmetrize
        if mod(N, 2) == 1
            P_partner = [-P(:, 1), -P(:, 2), P(:, 3)];
        else
            P_partner = [-P(:, 1),  P(:, 2), P(:, 3)];
        end
        P = [P; P_partner];
    end

    % Optional exact collapse of consecutive pure-E translation stages
    if collapseE
        P = collapse_pure_E_stages(P);
    end

    % Compute exact geometric and algebraic diagnostics
    M = size(P, 1);
    n_J_stages = sum(P(:, 2) ~= 0);
    s_cum = cumsum(P(:, 1) .* P(:, 3));

    info = struct();
    info.N             = N;
    info.m             = N + 1;
    info.M             = M;
    info.n_J_stages    = n_J_stages;
    info.n_evals_heun  = 2 * n_J_stages;
    info.n_evals_euler = n_J_stages;
    info.tau_E         = tau_E;
    info.tau_J         = tau_J;
    info.h_eff         = tau_J * prod(tau_E);
    info.kappa_H       = 1.0;
    info.end_shift     = s_cum(end);
    info.mean_shift    = mean([0; s_cum(1:end-1)]);
    info.max_excursion = max(abs(s_cum));
    info.variant       = variant;
    info.symmetrized   = symmetrize;
    info.collapsed     = collapseE;
end

function Pc = collapse_pure_E_stages(P)
%COLLAPSE_PURE_E_STAGES Combine adjacent pure-E translations algebraically.
    n_rows = size(P, 1);
    Pc = zeros(n_rows, 3);
    out_idx = 0;
    acc = 0.0;
    tol = 1e-15;

    for i = 1:n_rows
        if P(i, 2) == 0
            acc = acc + P(i, 1) * P(i, 3);
        else
            if abs(acc) > tol
                out_idx = out_idx + 1;
                if acc >= 0
                    Pc(out_idx, :) = [ 1, 0, acc];
                else
                    Pc(out_idx, :) = [-1, 0, -acc];
                end
                acc = 0.0;
            end
            out_idx = out_idx + 1;
            Pc(out_idx, :) = P(i, :);
        end
    end

    if abs(acc) > tol
        out_idx = out_idx + 1;
        if acc >= 0
            Pc(out_idx, :) = [ 1, 0, acc];
        else
            Pc(out_idx, :) = [-1, 0, -acc];
        end
    end

    Pc = Pc(1:out_idx, :);
end
