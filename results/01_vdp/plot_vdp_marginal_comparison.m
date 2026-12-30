%% Van der Pol marginal statistics; columns: x1 mean/std, x2 mean/std.
clear; close all; clc;
dataDirectory = fileparts(mfilename('fullpath'));
d = load(fullfile(dataDirectory, 'vdp_marginal_comparison.mat'));
time = d.time(:);
fields = {'sde_mc', 'pce', 'pce_koopman', 'residual_koopman_mc'};
for k = 1:numel(fields)
    assert(isequal(size(d.(fields{k})), [numel(time), 4]));
end
set(groot, 'defaultFigureColor', 'w');
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
red = [0.647 0.059 0.082];
blue = [0.000 0.447 0.741];
green = [0.100 0.600 0.300];
black = [0.15 0.15 0.15];
labels = {'$\mu_{x_1}$', '$\sigma_{x_1}$', ...
    '$\mu_{x_2}$', '$\sigma_{x_2}$'};
fig = figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [2 2 18.4 15], 'Renderer', 'painters');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
axesHandles = gobjects(4, 1);
for j = 1:4
    axesHandles(j) = nexttile;
    plot(time, d.sde_mc(:, j), '-', 'Color', black, 'LineWidth', 2, ...
        'DisplayName', 'SDE MC'); hold on;
    plot(time, d.pce(:, j), '--', 'Color', green, 'LineWidth', 2, ...
        'DisplayName', 'PCE');
    plot(time, d.pce_koopman(:, j), ':', 'Color', blue, ...
        'LineWidth', 2.5, 'DisplayName', 'PCE--Koopman');
    plot(time, d.residual_koopman_mc(:, j), '-.', 'Color', red, ...
        'LineWidth', 2, 'DisplayName', 'Residual Koopman MC');
    ylabel(labels{j}, 'Interpreter', 'latex');
    if j >= 3, xlabel('Time (s)'); end
    xlim([time(1) time(end)]);
    if min(d.sde_mc(:, j)) < -1e-6
        y_min = min(d.sde_mc(:, j))-0.1;
    else
        y_min = 0;
    end
    ylim([y_min 1.1*max(d.sde_mc(:, j))]);
    grid on; box on;
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 14, ...
        'LineWidth', 0.65, 'TickDir', 'out', 'GridAlpha', 0.15);
end
lgd = legend(axesHandles(1), 'Orientation', 'horizontal', 'Box', 'off');
lgd.Layout.Tile = 'north';
lgd.FontName = 'Times New Roman'; lgd.FontSize = 14;
exportgraphics(fig, fullfile(dataDirectory, 'vdp_marginal_comparison.pdf'), ...
    'ContentType', 'vector');
