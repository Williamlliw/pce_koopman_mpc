%% Hopper standard deviations; run from any directory.
clear; close all; clc;
dataDirectory = fileparts(mfilename('fullpath'));
d = load(fullfile(dataDirectory, 'hopper_std_comparison.mat'));
time = d.time(:);
indices = [1 2 3 4 5 6 8 9];
names = {'$\sigma_{x_1}$', '$\sigma_{x_2}$', '$\sigma_{x_3}$', ...
    '$\sigma_{v_1}$', '$\sigma_{v_2}$', '$\sigma_{v_3}$', ...
    '$\sigma_{\phi}$', '$\sigma_{\psi}$'};
units = {'m', 'm', 'm', 'm/s', 'm/s', 'm/s', 'rad', 'rad'};
assert(size(d.true_std, 1) == numel(time) && size(d.true_std, 2) == 9);
assert(isequal(size(d.pce_koopman_std), size(d.true_std)));
assert(size(d.bilinear_mc_std, 2) == 9 && ...
    size(d.bilinear_mc_std, 1) == numel(d.bilinear_mc_time));

set(groot, 'defaultFigureColor', 'w');
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
blue = [0.000 0.447 0.741];
red = [0.647 0.059 0.082];
black = [0.15 0.15 0.15];
fig = figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [2, 2, 18.4, 9.5], 'Renderer', 'painters');
columnLeft = [0.075, 0.385, 0.695];
rowBottom = [0.705, 0.405, 0.105];
axesWidth = 0.255;
axesHeight = 0.225;
axesHandles = gobjects(8, 1);
for j = 1:8
    row = ceil(j / 3);
    column = mod(j - 1, 3) + 1;
    axesHandles(j) = axes(fig, 'Position', ...
        [columnLeft(column), rowBottom(row), axesWidth, axesHeight]);
    idx = indices(j);
    plot(time, d.true_std(:, idx), '-', 'Color', black, 'LineWidth', 1.35, ...
        'DisplayName', 'SDE MC'); hold on;
    plot(time, d.pce_koopman_std(:, idx), '--', 'Color', blue, ...
        'LineWidth', 1.35, 'DisplayName', 'PCE--Koopman');
    plot(d.bilinear_mc_time(:), d.bilinear_mc_std(:, idx), ':', ...
        'Color', red, 'LineWidth', 1.6, ...
        'DisplayName', 'Residual Koopman MC');
    ylabel([names{j} ' (' units{j} ')'], 'Interpreter', 'latex');
    if ismember(j, [6 7 8])
        xlabel('Time (s)', 'FontName', 'Times New Roman', 'FontSize', 8);
    end
    xlim([time(1) time(end)]);
    grid on; box on;
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 8, ...
        'LineWidth', 0.65, 'TickDir', 'out', 'GridAlpha', 0.15);
end
lgd = legend(axesHandles(1), 'Orientation', 'horizontal', 'Box', 'off');
lgd.Units = 'normalized';
lgd.Position = [0.20, 0.945, 0.60, 0.045];
lgd.FontName = 'Times New Roman'; lgd.FontSize = 8;
axesHandles(1).Position = [columnLeft(1), rowBottom(1), axesWidth, axesHeight];
exportgraphics(fig, fullfile(dataDirectory, 'hopper_std_comparison.pdf'), ...
    'ContentType', 'vector');
