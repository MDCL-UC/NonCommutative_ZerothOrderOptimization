function fig = plot_nsf_trajectory(res, varargin)
% Plot raw and filtered optimization trajectories.

    p = inputParser;
    addRequired(p, 'res', @isstruct);
    addParameter(p, 'XStar', [], @(v) isempty(v) || isnumeric(v));
    addParameter(p, 'ZoomCycles', 0, @(k) isnumeric(k) && isscalar(k) && k >= 0);
    addParameter(p, 'Title', 'Nested non-commutative switching trajectory', @(s) ischar(s) || isstring(s));
    addParameter(p, 'FontSize', 14, @(s) isnumeric(s) && isscalar(s) && s > 0);
    addParameter(p, 'StateLabels', {}, @iscell);
    addParameter(p, 'LegendLoc', 'northeast', @(s) ischar(s) || isstring(s));
    addParameter(p, 'SavePath', '', @(s) ischar(s) || isstring(s));
    parse(p, res, varargin{:});

    xstar        = p.Results.XStar(:);
    zoom_cycles  = p.Results.ZoomCycles;
    fig_title    = char(p.Results.Title);
    fs           = p.Results.FontSize;
    state_labels = p.Results.StateLabels;
    leg_loc      = char(p.Results.LegendLoc);
    save_path    = char(p.Results.SavePath);

    n         = size(res.X_stage, 1);
    stage_idx = res.StageIndex;
    has_zoom  = (zoom_cycles > 0) && (res.completed_cycles > zoom_cycles);

    if isempty(state_labels)
        if n == 1
            state_labels = {'State'};
        else
            state_labels = arrayfun(@(i) sprintf('x_%d', i), 1:n, 'UniformOutput', false);
        end
    end

    if has_zoom
        fig_w = 1120;
        fig_h = 340 * n + 80;
    else
        fig_w = 640;
        fig_h = 320 * n + 80;
    end

    fig = figure('Color', 'w');
    if ~strcmpi(get(fig, 'WindowStyle'), 'docked')
        set(fig, 'Position', [100, 100, fig_w, fig_h]);
    end

    n_cols = 1 + double(has_zoom);
    for i = 1:n
        % Left column: full switching trajectory
        ax_full = subplot(n, n_cols, (i - 1) * n_cols + 1);
        draw_single_panel(ax_full, stage_idx, res.X_stage(i, :), res.Y_stage(i, :), ...
            get_xstar_i(xstar, i), state_labels{i}, fs, leg_loc, i == 1, fig_title, '');
        if i == n
            xlabel(ax_full, 'Switching stage index', 'FontSize', fs);
        end

        % Right column: zoomed initial cycles
        if has_zoom
            max_stage = min(numel(stage_idx), zoom_cycles * res.M + 1);
            idx_z = 1:max_stage;
            ax_zoom = subplot(n, n_cols, (i - 1) * n_cols + 2);
            zoom_title = sprintf('%s (first %d cycles)', fig_title, zoom_cycles);
            draw_single_panel(ax_zoom, stage_idx(idx_z), res.X_stage(i, idx_z), ...
                res.Y_stage(i, idx_z), get_xstar_i(xstar, i), state_labels{i}, ...
                fs, leg_loc, i == 1, zoom_title, 'zoom');
            if i == n
                xlabel(ax_zoom, 'Switching stage index', 'FontSize', fs);
            end
        end
    end

    if ~isempty(save_path)
        exportgraphics(fig, save_path, 'Resolution', 300);
    end
end

function xs = get_xstar_i(xstar, i)
    if isempty(xstar) || i > numel(xstar)
        xs = [];
    else
        xs = xstar(i);
    end
end

function draw_single_panel(ax, s_idx, x_sig, y_sig, xstar_i, y_label, fs, leg_loc, show_title, title_str, mode_str)
    hold(ax, 'on');

    n_pts = numel(s_idx);
    blue_col  = [0.00, 0.447, 0.741];
    red_col   = [0.90, 0.08,  0.08];
    green_col = [0.10, 0.72,  0.10];

    % Raw switching trajectory: dark blue line + small black dot markers.
    % For very long horizons (> 8000 points), thin marker indices to keep
    % rendering crisp and responsive while retaining full curve envelope.
    if n_pts <= 8000
        plot(ax, s_idx, x_sig, '-o', ...
            'Color', blue_col, ...
            'LineWidth', 1.5, ...
            'MarkerSize', 3.4, ...
            'MarkerEdgeColor', 'k', ...
            'MarkerFaceColor', 'k', ...
            'DisplayName', 'Switching trajectory');
    else
        m_idx = unique(round(linspace(1, n_pts, 3500)));
        plot(ax, s_idx, x_sig, '-o', ...
            'Color', blue_col, ...
            'LineWidth', 1.25, ...
            'MarkerSize', 3.0, ...
            'MarkerEdgeColor', 'k', ...
            'MarkerFaceColor', 'k', ...
            'MarkerIndices', m_idx, ...
            'DisplayName', 'Switching trajectory');
    end

    % Continuous smooth solid red filtered trajectory on top
    plot(ax, s_idx, y_sig, '-', ...
        'Color', red_col, ...
        'LineWidth', 3.0, ...
        'DisplayName', 'Filtered trajectory');

    % Green dashed minimizer line; in zoom mode fix ylim tightly on the data
    % so yline preserves a consistent 3-entry legend without stretching ylim.
    if ~isempty(xstar_i)
        yline(ax, xstar_i, '--', ...
            'Color', green_col, ...
            'LineWidth', 2.2, ...
            'DisplayName', 'x^*');
    end

    if strcmp(mode_str, 'zoom')
        y_min = min(min(x_sig), min(y_sig));
        y_max = max(max(x_sig), max(y_sig));
        span  = max(y_max - y_min, 1e-6);
        ylim(ax, [y_min - 0.08 * span, y_max + 0.08 * span]);
    end

    xlim(ax, [s_idx(1), s_idx(end)]);
    ylabel(ax, y_label, 'FontSize', fs);
    if show_title && ~isempty(title_str)
        title(ax, title_str, 'FontWeight', 'bold', 'FontSize', fs);
    end

    apply_nsf_axes_style(ax, 'FontSize', fs, 'LegendLocation', leg_loc);
end
