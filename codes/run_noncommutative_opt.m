function res = run_noncommutative_opt(J, x0, P, N_cycles, varargin)
% Run nested non-commutative Heun optimization in R^n.
%   Set 'RecordStage', false to skip optional stage-level logging.

    x0 = double(x0(:));
    n  = numel(x0);

    p = inputParser;
    addRequired(p, 'J', @(f) isa(f, 'function_handle'));
    addRequired(p, 'x0', @(v) isnumeric(v) && ~isempty(v) && all(isfinite(v)));
    addRequired(p, 'P', @(m) isnumeric(m) && size(m, 2) == 3 && size(m, 1) >= 1);
    addRequired(p, 'N_cycles', @(k) isnumeric(k) && isscalar(k) && k >= 1 && k == floor(k));
    addParameter(p, 'Directions', eye(n), @(V) isnumeric(V) && size(V, 1) == n && size(V, 2) >= 1);
    addParameter(p, 'Method', 'heun', @(s) ischar(s) || isstring(s));
    addParameter(p, 'Kahan', false, @(b) islogical(b) && isscalar(b));
    addParameter(p, 'BlowupBound', 1e8, @(b) isnumeric(b) && isscalar(b) && b > 0);
    addParameter(p, 'RecordStage', true, @(b) islogical(b) && isscalar(b));
    parse(p, J, x0, P, N_cycles, varargin{:});

    V            = double(p.Results.Directions);
    method       = lower(char(p.Results.Method));
    use_kahan    = p.Results.Kahan;
    blowup_bound = double(p.Results.BlowupBound);
    record_stage = p.Results.RecordStage;

    if ~ismember(method, {'heun', 'euler'})
        error('run_noncommutative_opt:InvalidMethod', ...
            'Method must be ''heun'' or ''euler''.');
    end

    use_heun = strcmp(method, 'heun');
    M_dir    = size(P, 1);
    K        = size(V, 2);
    M        = K * M_dir;
    T_max    = N_cycles * M;

    u1_col  = P(:, 1);
    u2_col  = P(:, 2);
    tau_col = P(:, 3);

    X_outer = zeros(n, N_cycles + 1);
    Y_outer = zeros(n, N_cycles + 1);
    X_outer(:, 1) = x0;
    Y_outer(:, 1) = x0;

    if record_stage
        X_stage = zeros(n, T_max + 1);
        X_stage(:, 1) = x0;
    else
        X_stage = [];
    end

    x     = x0;
    c_err = zeros(n, 1);

    stage_idx        = 0;
    n_evals          = 0;
    diverged         = false;
    completed_cycles = 0;

    for cyc = 1:N_cycles
        s_acc = zeros(n, 1);
        for d = 1:K
            v = V(:, d);
            for j = 1:M_dir
                s_acc = s_acc + x;
                u2  = u2_col(j);
                tau = tau_col(j);

                if u2 == 0
                    delta_x = (u1_col(j) * tau) * v;
                else
                    c1 = -u2 * J(x);
                    n_evals = n_evals + 1;
                    if use_heun
                        c2 = -u2 * J(x + (tau * c1) * v);
                        n_evals = n_evals + 1;
                        delta_x = (0.5 * tau * (c1 + c2)) * v;
                    else
                        delta_x = (tau * c1) * v;
                    end
                end

                if use_kahan
                    y_comp = delta_x - c_err;
                    t_sum  = x + y_comp;
                    c_err  = (t_sum - x) - y_comp;
                    x      = t_sum;
                else
                    x = x + delta_x;
                end

                if ~all(isfinite(x)) || norm(x) > blowup_bound
                    diverged = true;
                    break;
                end

                stage_idx = stage_idx + 1;
                if record_stage
                    X_stage(:, stage_idx + 1) = x;
                end
            end
            if diverged
                break;
            end
        end
        if diverged
            break;
        end
        completed_cycles = cyc;
        X_outer(:, cyc + 1) = x;
        Y_outer(:, cyc + 1) = s_acc / M;
    end

    if diverged
        X_outer = X_outer(:, 1:(completed_cycles + 1));
        Y_outer = Y_outer(:, 1:(completed_cycles + 1));
    end

    if record_stage
        X_stage = X_stage(:, 1:(stage_idx + 1));
        Y_stage = zeros(n, stage_idx + 1);
        Y_stage(:, 1) = x0;
        y_vis = x0;
        for l = 0:(stage_idx - 1)
            x_l = X_stage(:, l + 1);
            if (l - M) <= 0
                x_lmM = x0;
            else
                x_lmM = X_stage(:, l - M + 1);
            end
            y_vis = y_vis + (1.0 / M) * (x_l - x_lmM);
            Y_stage(:, l + 2) = y_vis;
        end
    else
        Y_stage = [];
    end

    outer_ends = (0:completed_cycles).' * M;

    res = struct();
    res.X_stage          = X_stage;
    res.Y_stage          = Y_stage;
    res.StageIndex       = (0:stage_idx).';
    res.OuterStageEnds   = outer_ends;
    res.X_outer          = X_outer;
    res.Y_outer          = Y_outer;
    res.M                = M;
    res.M_dir            = M_dir;
    res.n_dirs           = K;
    res.n_evals          = n_evals;
    res.completed_cycles = completed_cycles;
    res.diverged         = diverged;
end
