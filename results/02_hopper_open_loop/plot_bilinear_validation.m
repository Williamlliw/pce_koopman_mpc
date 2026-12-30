%% Plot bilinear PCE--Koopman validation results
% The script expects bilinear_validation_results.mat in this directory.

clear; close all; clc;

dataDirectory = fileparts(mfilename('fullpath'));
data = load(fullfile(dataDirectory, 'bilinear_validation_results.mat'));

% Publication-style graphics settings.
set(groot, 'defaultFigureColor', 'w');
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
set(groot, 'defaultAxesFontSize', 10);
set(groot, 'defaultAxesLineWidth', 0.8);
set(groot, 'defaultLineLineWidth', 2);

time = data.time(:);
koopmanState = data.koopman_state;
pceState = data.pce_state;
monteCarloState = data.monte_carlo_state;
normalizedKoopmanState = data.normalized_koopman_state;
normalizedTrueState = data.normalized_true_state;

% Colorblind-friendly palette.
koopmanColor = [0.000, 0.447, 0.741];
pceColor = [0.100, 0.600, 0.300];
monteCarloColor = [0.647058823529412	0.0588235294117647	0.0823529411764706];

stateNames = { ...
    'Position $x_1$', 'Position $x_2$', 'Position $x_3$', ...
    'Velocity $v_1$', 'Velocity $v_2$', 'Velocity $v_3$', ...
    'Mass $m$', 'Attitude $\phi$', 'Attitude $\psi$', ...
    'Position std. $\sigma_{x_1}$', 'Position std. $\sigma_{x_2}$', ...
    'Position std. $\sigma_{x_3}$', 'Velocity std. $\sigma_{v_1}$', ...
    'Velocity std. $\sigma_{v_2}$', 'Velocity std. $\sigma_{v_3}$', ...
    'Attitude std. $\sigma_{\phi}$', 'Attitude std. $\sigma_{\psi}$'};
stateUnits = {'m', 'm', 'm', 'm/s', 'm/s', 'm/s', 'kg', 'rad', 'rad', ...
    'm', 'm', 'm', 'm/s', 'm/s', 'm/s', 'rad', 'rad'};
stateCount = numel(stateNames);

assert(size(koopmanState, 1) == stateCount && ...
    size(pceState, 1) == stateCount && ...
    size(monteCarloState, 1) == stateCount, ...
    'Validation data must contain all 17 statistical states.');

%% Figure 1: all statistical states
figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [1, 1, 18, 27]);
tiledlayout(6, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
axesHandles = gobjects(stateCount, 1);

for index = 1:stateCount
    axesHandles(index) = nexttile;
    plot(time, koopmanState(index, :), 'Color', koopmanColor, ...
        'DisplayName', 'Bilinear Koopman'); hold on;
    plot(time, pceState(index, :), '--', 'Color', pceColor, ...
        'DisplayName', 'PCE');
    plot(time, monteCarloState(index, :), ':', 'Color', monteCarloColor, ...
        'LineWidth', 1.55, 'DisplayName', 'Monte Carlo');
    grid on; box on;
    title(stateNames{index}, 'Interpreter', 'latex', 'FontWeight', 'normal');
    ylabel(stateUnits{index}, 'Interpreter', 'latex');
    if index > 14
        xlabel('Time (s)');
    end
end

figure(1);
lgd = legend(axesHandles(1), 'Orientation', 'horizontal', 'Box', 'off');
lgd.Layout.Tile = 'north';

%% Figure 2: normalized velocity comparison
figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [2, 2, 16, 13]);
tiledlayout(3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
velocityAxes = gobjects(3, 1);

for component = 1:3
    stateIndex = 3 + component;
    velocityAxes(component) = nexttile;
    plot(time, normalizedKoopmanState(stateIndex, :), ...
        'Color', koopmanColor, 'DisplayName', 'Bilinear Koopman'); hold on;
    plot(time, normalizedTrueState(stateIndex, :), '--', ...
        'Color', monteCarloColor, 'DisplayName', 'Monte Carlo mean');
    grid on; box on;
    title(sprintf('Normalized velocity $v_%d$', component), ...
        'Interpreter', 'latex', 'FontWeight', 'normal');
    ylabel('Normalized value');
    if component == 3
        xlabel('Time (s)');
    end
end

legend(velocityAxes(1), 'Location', 'northoutside', ...
    'Orientation', 'horizontal', 'Box', 'off');

%% Figure 3: mean predictions with three-sigma bounds (no PCE curves)
threeSigmaFigure = figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [2, 2, 18.4, 9.5], 'Renderer', 'painters');
tiledlayout(3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
meanYLabels = { ...
    '$x_1$ (m)', '$x_2$ (m)', '$x_3$ (m)', ...
    '$v_1$ (m/s)', '$v_2$ (m/s)', '$v_3$ (m/s)', ...
    '$m$ (kg)', '$\phi$ (rad)', '$\psi$ (rad)'};
koopmanBandColor = koopmanColor + 0.78 * (1 - koopmanColor);
monteCarloBandColor = monteCarloColor + 0.78 * (1 - monteCarloColor);
meanAxes = gobjects(9, 1);

for meanIndex = 1:9
    meanAxes(meanIndex) = nexttile;
    koopmanMean = koopmanState(meanIndex, :);
    monteCarloMean = monteCarloState(meanIndex, :);

    % Mass has no corresponding uncertainty state in the 17-state model.
    if meanIndex <= 6
        stdIndex = meanIndex + 9;
    elseif meanIndex >= 8
        stdIndex = meanIndex + 8;
    else
        stdIndex = [];
    end

    if ~isempty(stdIndex)
        koopmanStd = koopmanState(stdIndex, :);
        monteCarloStd = monteCarloState(stdIndex, :);
        koopmanUpper = koopmanMean + 3 * koopmanStd;
        koopmanLower = koopmanMean - 3 * koopmanStd;
        monteCarloUpper = monteCarloMean + 3 * monteCarloStd;
        monteCarloLower = monteCarloMean - 3 * monteCarloStd;

        fill([time; flipud(time)], ...
            [koopmanUpper(:); flipud(koopmanLower(:))], koopmanBandColor, ...
            'EdgeColor', 'none', 'FaceAlpha', 0.5, ...
            'DisplayName', 'Koopman \pm3\sigma');
        hold on;
%         plot(time, koopmanUpper, '-', 'Color', koopmanColor, ...
%             'LineWidth', 0.8, 'HandleVisibility', 'off');
%         plot(time, koopmanLower, '-', 'Color', koopmanColor, ...
%             'LineWidth', 0.8, 'HandleVisibility', 'off');
        fill([time; flipud(time)], ...
            [monteCarloUpper(:); flipud(monteCarloLower(:))], ...
            monteCarloBandColor, 'EdgeColor', 'none', 'FaceAlpha', 0.5, ...
            'DisplayName', 'Monte Carlo \pm3\sigma');
    else
        hold on;
    end

    plot(time, koopmanMean, 'Color', koopmanColor, ...
        'LineWidth', 1.1, 'DisplayName', 'Koopman mean');
    plot(time, monteCarloMean, '--', 'Color', monteCarloColor, ...
        'LineWidth', 1.1, 'DisplayName', 'Monte Carlo mean');
    grid on; box on;
    ylabel(meanYLabels{meanIndex}, 'Interpreter', 'latex', ...
        'FontName', 'Times New Roman', 'FontSize', 8);
    if meanIndex > 6
        xlabel('Time (s)', 'FontName', 'Times New Roman', 'FontSize', 8);
    end
    set(meanAxes(meanIndex), 'FontName', 'Times New Roman', ...
        'FontSize', 8, 'LineWidth', 0.65, 'TickDir', 'out', ...
        'TickLength', [0.015, 0.015], 'XLim', [0, 10], ...
        'XTick', 0:2:10, 'XMinorTick', 'on', 'YMinorTick', 'on', ...
        'GridAlpha', 0.15, 'MinorGridAlpha', 0.08);
end

threeSigmaLegend = legend(meanAxes(1), 'Location', 'northoutside', ...
    'Orientation', 'horizontal', 'Box', 'off');
threeSigmaLegend.FontName = 'Times New Roman';
threeSigmaLegend.FontSize = 7.5;
threeSigmaLegend.Layout.Tile = 'north';

% Optional vector export for manuscript inclusion.
% exportgraphics(figure(1), fullfile(dataDirectory, ...
%     'bilinear_validation_states.pdf'), 'ContentType', 'vector');
% exportgraphics(figure(2), fullfile(dataDirectory, ...
%     'bilinear_validation_normalized_velocity.pdf'), 'ContentType', 'vector');
exportgraphics(threeSigmaFigure, fullfile(dataDirectory, ...
    'bilinear_validation_three_sigma.pdf'), 'ContentType', 'vector');
exportgraphics(threeSigmaFigure, fullfile(dataDirectory, ...
    'bilinear_validation_three_sigma.tif'), 'Resolution', 600);
