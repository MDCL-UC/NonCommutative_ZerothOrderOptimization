function export_paper_fig(fig, out_path, width_in, height_in, dpi)
% Export a MATLAB figure at a fixed physical size (inches), independent of screen size.
    if nargin < 5 || isempty(dpi)
        dpi = 300;
    end
    set(fig, 'WindowStyle', 'normal', 'Visible', 'off', 'Color', 'w', ...
        'Units', 'inches', 'Position', [1, 1, width_in, height_in]);
    drawnow;
    exportgraphics(fig, out_path, 'Resolution', dpi);
end
