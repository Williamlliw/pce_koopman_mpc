%% Plot Monte Carlo comparison: PCE--Koopman MPC vs PCE-NMPC
% The script expects pce_nmpc_koopman_monte_carlo.mat in this directory.
% It plots the pointwise empirical 95% Monte Carlo fluctuation range:
%   [2.5th sample percentile, 97.5th sample percentile].
% NaN padding from failed or early-terminated trials is ignored separately
% at each time instant.

clear; close all; clc;

dataDirectory = fileparts(mfilename('fullpath'));
matFile = fullfile(dataDirectory, 'pce_nmpc_koopman_monte_carlo.mat');
if ~isfile(matFile)
    error('MAT file not found: %s', matFile);
end
data = load(matFile);

set(groot, 'defaultFigureColor', 'w');
set(groot, 'defaultAxesFontName', 'Times New Roman');
set(groot, 'defaultTextFontName', 'Times New Roman');
set(groot, 'defaultAxesFontSize', 8.5);
set(groot, 'defaultAxesLineWidth', 0.65);
set(groot, 'defaultLineLineWidth', 1.5);

time = data.time_s(:);
inputTime = data.input_time_s(:);
printComparisonTable(data, time);

blue = [0.000, 0.447, 0.741];
orange = [0.647058823529412	0.0588235294117647	0.0823529411764706];
green = [0.100, 0.600, 0.300];
purple = [0.494, 0.184, 0.556];
constraintColor = [0.15, 0.15, 0.15];

[koopmanFigure, koopmanLayout] = plotMethod(data, 'pce_koopman_mpc', ...
    time, inputTime, blue, orange, green, purple, constraintColor, 1);
[pceNmpcFigure, pceNmpcLayout] = plotMethod(data, 'pce_nmpc', ...
    time, inputTime, blue, orange, green, purple, constraintColor, 2);

%% Figure 3: grouped solver-time frequency histogram
% Each bin is 5 ms wide. NaN padding from failed or early-terminated trials
% is removed before counting.
koopmanSolveMs = 1e3 * finiteValues(data.pce_koopman_mpc_mpc_solve_time);
pceSolveMs = 1e3 * finiteValues(data.pce_nmpc_mpc_solve_time);
allSolveMs = [koopmanSolveMs; pceSolveMs];

solverTimeFigure = figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [3, 3, 9.0, 6.8], 'Renderer', 'painters');
solverTimeAxes = axes(solverTimeFigure);
if isempty(allSolveMs)
    text(0.5, 0.5, 'No MPC solution-time data available', ...
        'HorizontalAlignment', 'center');
    axis off;
else
    binWidthMs = 5;
    upperEdge = max(binWidthMs, binWidthMs * ceil(max(allSolveMs) / binWidthMs));
    edges = 0:binWidthMs:(upperEdge + binWidthMs);
    koopmanCount = histcounts(koopmanSolveMs, edges).';
    pceCount = histcounts(pceSolveMs, edges).';
    centers = edges(1:end-1).' + binWidthMs / 2;
    colorOrder = [blue; orange];
    ax = gca;
    ax.ColorOrder = colorOrder;
    bar(centers, [koopmanCount, pceCount], 'grouped', 'BarWidth', 0.9);
    % Use a logarithmic frequency axis so low-frequency bins remain visible.
    set(ax, 'YScale', 'log');
    maxFrequency = max([koopmanCount; pceCount]);
    tickExponent = 0:ceil(log10(maxFrequency));
    frequencyTicks = 10.^tickExponent;
    set(ax, 'YTick', frequencyTicks);
    ylim(ax, [0.8, max(1.2, 1.2 * frequencyTicks(end))]);
    grid on; box on;
    xlabel('MPC solution time (ms)');
    ylabel('Frequency');
    legend({'PCE--Koopman MPC', 'PCE-NMPC'}, 'Location', 'best', 'Box', 'off');
    % Keep the 5 ms linear bins while displaying their centers on a log axis.
    positiveXMin = max(0.01 * edges(2), realmin('double'));
    set(ax, 'XScale', 'log', 'XLim', [positiveXMin, edges(end)]);
    formatAxes(ax);
end

%% Figure 1, tile 6: PCE--Koopman MPC solution-time frequency histogram
koopmanTimeAxes = nexttile(koopmanLayout, 6);
if isempty(koopmanSolveMs)
    text(0.5, 0.5, 'No PCE--Koopman MPC solution-time data available', ...
        'HorizontalAlignment', 'center');
    axis off;
else
    koopmanFineEdges = 0:1:40;
    koopmanOnlyCount = histcounts(koopmanSolveMs, koopmanFineEdges).';
    koopmanCenters = koopmanFineEdges(1:end-1).' + 0.5;
    ax = gca;
    ax.ColorOrder = blue;
    bar(koopmanCenters, koopmanOnlyCount, 'BarWidth', 0.9);
    set(ax, 'YScale', 'log');
    maxFrequency = max(koopmanOnlyCount);
    tickExponent = 0:ceil(log10(maxFrequency));
    frequencyTicks = 10.^tickExponent;
    set(ax, 'YTick', frequencyTicks);
    ylim(ax, [0.8, max(1.2, 1.2 * frequencyTicks(end))]);
    xlim(ax, [0, 40]);
    grid on; box on;
    xlabel('MPC solution time (ms)');
    ylabel('Frequency');
    formatAxes(ax);
end

exportgraphics(koopmanLayout, fullfile(dataDirectory, ...
    'pce_koopman_mpc_mc_states.pdf'), 'ContentType', 'vector');
exportgraphics(pceNmpcLayout, fullfile(dataDirectory, ...
    'pce_nmpc_mc_states.pdf'), 'ContentType', 'vector');
exportgraphics(solverTimeAxes, fullfile(dataDirectory, ...
    'solver_time_histogram.pdf'), 'ContentType', 'vector');

function [plotFigure, plotLayout] = plotMethod(data, prefix, time, inputTime, ...
        blue, orange, green, purple, constraintColor, figureNumber)
    plotFigure = figure('Color', 'w', 'Units', 'centimeters', ...
        'Position', [1.5 + 1.5 * figureNumber, 1.5, 21, 10], ...
        'Renderer', 'painters');
    plotLayout = tiledlayout(2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

    nexttile(1);
    plotBand(data, prefix, 'position', time, {blue, orange, green}, ...
        {'$x$', '$y$', '$z$'});
    yline(0, ':', 'Color', constraintColor, 'HandleVisibility', 'off');
    grid on; box on; xlabel('Time (s)'); ylabel('Position (m)');
    legend('Location', 'best', 'Interpreter', 'latex', 'Box', 'off');
    formatAxes(gca);

    nexttile(2);
    plotBand(data, prefix, 'velocity', time, {blue, orange, green}, ...
        {'$v_x$', '$v_y$', '$v_z$'});
    grid on; box on; xlabel('Time (s)'); ylabel('Velocity (m/s)');
    legend('Location', 'best', 'Interpreter', 'latex', 'Box', 'off');
    formatAxes(gca);

    nexttile(4);
    attitudeHandles = plotBand(data, prefix, 'attitude', time, {orange, green}, ...
        {'$\varphi$', '$\psi$'});
    commandHandles = plotCommandedAttitude(data, prefix, inputTime, orange, green);
    phiBoundHandle = yline(pi / 6, '--', 'Color', constraintColor, ...
        'DisplayName', 'Bounds of $\varphi$');
    yline(5 * pi / 6, '--', 'Color', constraintColor, ...
        'HandleVisibility', 'off');
    psiBoundHandle = yline(-pi / 3, ':', 'Color', constraintColor, ...
        'DisplayName', 'Bounds of $\psi$');
    yline(pi / 3, ':', 'Color', constraintColor, 'HandleVisibility', 'off');
    attitudeLimits = ylim;
    ylim([attitudeLimits(1)-0.1, attitudeLimits(2) + ...
        0.35 * diff(attitudeLimits)]);
    grid on; box on; xlabel('Time (s)'); ylabel('Attitude angle (rad)');
    attitudeAxes = gca;
    leftHandles = attitudeHandles;
    leftLabels = {'$\varphi$', '$\psi$'};
    if ~isempty(commandHandles)
        leftHandles = [leftHandles, commandHandles];
        leftLabels = [leftLabels, {'$\varphi_{\rm com}$'}];
        if numel(commandHandles) >= 2
            leftLabels{end + 1} = '$\psi_{\rm com}$';
        end
    end
    rightHandles = [phiBoundHandle, psiBoundHandle];
    rightLabels = {'Bounds of $\varphi$', 'Bounds of $\psi$'};

    % Keep all attitude and command entries in column one, and both bounds
    % in column two. White spacer entries reserve the remaining rows there.
    while numel(leftHandles) < 4
        leftHandles(end + 1) = line(attitudeAxes, nan, nan, ...
            'LineStyle', 'none', 'Marker', 'none');
        leftLabels{end + 1} = ' ';
    end
    while numel(rightHandles) < 4
        rightHandles(end + 1) = line(attitudeAxes, nan, nan, ...
            'LineStyle', 'none', 'Marker', 'none');
        rightLabels{end + 1} = ' ';
    end
    legend([leftHandles, rightHandles], [leftLabels, rightLabels], ...
        'Location', 'best', 'Interpreter', 'latex', 'Box', 'off', ...
        'NumColumns', 2, 'Orientation', 'vertical');
    formatAxes(gca);

    nexttile(5);
    plotBand(data, prefix, 'commanded_thrust', inputTime, {purple}, ...
        {'$F_{\rm com}$'});
    plotBand(data, prefix, 'actual_thrust', inputTime, {[0.50, 0.73, 0.90]}, ...
        {'$F_{\rm actual}$'});
    yline(100, '--', 'Color', constraintColor, ...
        'DisplayName', 'Bounds of thrust');
    yline(4000, '--', 'Color', constraintColor, ...
        'HandleVisibility', 'off');
    ylim([0, 4500]);
    grid on; box on; xlabel('Time (s)'); ylabel('Thrust (N)');
    legend('Location', 'best', 'Interpreter', 'latex', 'Box', 'off');
    formatAxes(gca);

    nexttile(3);
    plotBand(data, prefix, 'mass', time, {[0.20, 0.20, 0.20]}, ...
        {'$m$'});
    grid on; box on; xlabel('Time (s)'); ylabel('Mass (kg)');
    legend('Location', 'best', 'Interpreter', 'latex', 'Box', 'off');
    formatAxes(gca);

    if figureNumber == 2
        nexttile(6);
        axis off;
    end
end

function meanHandles = plotBand(data, prefix, name, x, colors, labels)
    meanValues = data.([prefix, '_', name, '_mean']);
    rawValues = data.([prefix, '_', name]);
    meanValues = normalizeSeries(meanValues, numel(x));
    meanHandles = gobjects(1, size(meanValues, 2));
    hold on;
    for i = 1:size(meanValues, 2)
        bounds = pointwisePercentileBounds(rawValues, numel(x), i, ...
            [0.025, 0.975]);
        lower = bounds(:, 1);
        upper = bounds(:, 2);
        drawBand(x, lower, upper, colors{min(i, numel(colors))});
        meanHandles(i) = plot(x, meanValues(:, i), ...
            'Color', colors{min(i, numel(colors))}, ...
            'DisplayName', labels{i});
    end
end

function bounds = pointwisePercentileBounds(raw, sampleCount, ...
        seriesIndex, probabilities)
    if ndims(raw) == 3
        values = raw(:, :, seriesIndex);
    else
        if seriesIndex ~= 1
            error('Series index %d is invalid for data with size %s.', ...
                seriesIndex, mat2str(size(raw)));
        end
        values = raw;
    end
    if size(values, 2) ~= sampleCount && size(values, 1) == sampleCount
        values = values.';
    end
    if size(values, 2) ~= sampleCount
        error('Unexpected raw data length: expected %d samples, got %s.', ...
            sampleCount, mat2str(size(values)));
    end

    bounds = nan(sampleCount, numel(probabilities));
    for sample = 1:sampleCount
        sampleValues = values(:, sample);
        sampleValues = sort(sampleValues(isfinite(sampleValues)));
        if isempty(sampleValues)
            continue;
        end
        for j = 1:numel(probabilities)
            index = 1 + probabilities(j) * (numel(sampleValues) - 1);
            lowerIndex = floor(index);
            upperIndex = ceil(index);
            bounds(sample, j) = sampleValues(lowerIndex) + ...
                (index - lowerIndex) * ...
                (sampleValues(upperIndex) - sampleValues(lowerIndex));
        end
    end
end

function drawBand(x, lower, upper, color)
    valid = isfinite(x) & isfinite(lower) & isfinite(upper);
    if any(valid)
        fill([x(valid); flipud(x(valid))], [lower(valid); flipud(upper(valid))], ...
            color, 'FaceAlpha', 0.16, 'EdgeColor', 'none', ...
            'HandleVisibility', 'off');
    end
end

function formatAxes(ax)
    set(ax, 'FontName', 'Times New Roman', 'FontSize', 8.5, ...
        'LineWidth', 0.65, 'TickDir', 'out', ...
        'TickLength', [0.015, 0.015], 'XMinorTick', 'on', ...
        'YMinorTick', 'on', 'GridAlpha', 0.15, 'MinorGridAlpha', 0.08);
    ax.XLabel.FontName = 'Times New Roman';
    ax.XLabel.FontSize = 8.5;
    ax.YLabel.FontName = 'Times New Roman';
    ax.YLabel.FontSize = 8.5;
    if ~isempty(ax.Legend) && isgraphics(ax.Legend)
        ax.Legend.FontName = 'Times New Roman';
        ax.Legend.FontSize = 7.5;
    end
end

function commandHandles = plotCommandedAttitude(data, prefix, inputTime, orange, green)
    fieldName = [prefix, '_commanded_attitude_mean'];
    commandHandles = gobjects(1, 0);
    if isfield(data, fieldName)
        commanded = normalizeSeries(data.(fieldName), numel(inputTime));
        commandHandles(1) = plot(inputTime, commanded(:, 1), '--', ...
            'Color', orange, 'DisplayName', ...
            '$\varphi_{\rm com}$');
        if size(commanded, 2) >= 2
            commandHandles(2) = plot(inputTime, commanded(:, 2), '--', ...
                'Color', green, 'DisplayName', ...
                '$\psi_{\rm com}$');
        end
    end
end

function values = normalizeSeries(values, sampleCount)
    values = squeeze(values);
    if isvector(values)
        values = values(:);
    end
    if size(values, 1) ~= sampleCount && size(values, 2) == sampleCount
        values = values.';
    end
    if size(values, 1) ~= sampleCount
        error('Unexpected data length: expected %d samples, got %s.', ...
            sampleCount, mat2str(size(values)));
    end
end

function values = finiteValues(values)
    values = values(isfinite(values));
    values = values(:);
end

function printComparisonTable(data, time)
    targetTime = 100;
    sampleTime = double(data.sample_time_s(1));
    [timeError, timeIndex] = min(abs(time - targetTime));
    if timeError > max(1e-9, sampleTime * 1e-6)
        error('No Monte Carlo sample exists at t = %.1f s.', targetTime);
    end

    prefixes = {'pce_koopman_mpc', 'pce_nmpc'};
    algorithmNames = {'PCE--Koopman MPC', 'PCE-NMPC'};
    rowCount = numel(prefixes);
    algorithmColumn = strings(rowCount, 1);
    positionColumn = strings(rowCount, 1);
    velocityColumn = strings(rowCount, 1);
    solveTimeColumn = strings(rowCount, 1);
    fuelColumn = nan(rowCount, 1);
    attitudeColumn = nan(rowCount, 1);
    heightColumn = nan(rowCount, 1);
    thrustColumn = nan(rowCount, 1);

    for methodIndex = 1:numel(prefixes)
        prefix = prefixes{methodIndex};
        positionRaw = data.([prefix, '_position']);
        velocityRaw = data.([prefix, '_velocity']);
        positionSamples = reshape(positionRaw(:, timeIndex, :), ...
            size(positionRaw, 1), size(positionRaw, 3));
        velocitySamples = reshape(velocityRaw(:, timeIndex, :), ...
            size(velocityRaw, 1), size(velocityRaw, 3));

        positionNorm = sqrt(sum(positionSamples.^2, 2));
        positionNorm(~all(isfinite(positionSamples), 2)) = NaN;
        velocityNorm = sqrt(sum(velocitySamples.^2, 2));
        velocityNorm(~all(isfinite(velocitySamples), 2)) = NaN;
        algorithmColumn(methodIndex) = algorithmNames{methodIndex};
        positionColumn(methodIndex) = meanStdText(positionNorm);
        velocityColumn(methodIndex) = meanStdText(velocityNorm);

        solveTimesMs = sort(1e3 * finiteValues(data.([prefix, '_mpc_solve_time'])));
        if isempty(solveTimesMs)
            solveTimeColumn(methodIndex) = "NaN (NaN)";
        else
            solveTimeColumn(methodIndex) = sprintf('%.3f (%.3f)', ...
                median(solveTimesMs), empiricalPercentile(solveTimesMs, 0.95));
        end

        mass = data.([prefix, '_mass']);
        fuelPerTrial = nan(size(mass, 1), 1);
        for trial = 1:size(mass, 1)
            lastIndex = find(isfinite(mass(trial, :)), 1, 'last');
            if ~isempty(lastIndex) && isfinite(mass(trial, 1))
                fuelPerTrial(trial) = mass(trial, 1) - mass(trial, lastIndex);
            end
        end
        fuel = finiteValues(fuelPerTrial);
        if ~isempty(fuel)
            fuelColumn(methodIndex) = mean(fuel);
        end

        % State samples 2:end correspond to the recorded control steps.
        attitude = data.([prefix, '_attitude']);
        attitude = attitude(:, 2:end, :);
        phi = attitude(:, :, 1);
        psi = attitude(:, :, 2);
        validAttitude = isfinite(phi) & isfinite(psi);
        attitudeViolation = phi < pi/6 | phi > 5*pi/6 | ...
            psi < -pi/3 | psi > pi/3;
        attitudeColumn(methodIndex) = violationRate(attitudeViolation, validAttitude);

        height = positionRaw(:, 2:end, 2);
        heightColumn(methodIndex) = violationRate(height <= 0, isfinite(height));

        actualThrust = data.([prefix, '_actual_thrust']);
        thrustColumn(methodIndex) = violationRate( ...
            actualThrust < 100 | actualThrust > 4000, isfinite(actualThrust));
    end

    summaryTable = table(algorithmColumn, positionColumn, velocityColumn, ...
        solveTimeColumn, fuelColumn, attitudeColumn, heightColumn, ...
        thrustColumn, 'VariableNames', {'Algorithm', 'PositionError_m', ...
        'VelocityError_m_per_s', 'SolveTime_ms', 'FuelConsumption_kg', ...
        'AttitudeViolation_pct', 'HeightViolation_pct', 'ThrustViolation_pct'});
    fprintf(['\nMonte Carlo comparison: error norms at t = %.2f s ', ...
        '(mean +/- sample std); solve time is median (95th percentile).\n', ...
        'Fuel is mean initial-to-final mass loss. Violation rates are ', ...
        'violating recorded steps / valid recorded steps (percent).\n'], ...
        time(timeIndex));
    disp(summaryTable);
end

function result = meanStdText(values)
    values = finiteValues(values);
    if isempty(values)
        result = "NaN +/- NaN";
        return;
    end
    result = sprintf('%.3f +/- %.3f', mean(values), std(values, 0));
end

function rate = violationRate(violated, valid)
    if ~any(valid(:))
        rate = NaN;
    else
        rate = 100 * nnz(violated & valid) / nnz(valid);
    end
end

function value = empiricalPercentile(sortedValues, probability)
    index = 1 + probability * (numel(sortedValues) - 1);
    lowerIndex = floor(index);
    upperIndex = ceil(index);
    value = sortedValues(lowerIndex) + (index - lowerIndex) * ...
        (sortedValues(upperIndex) - sortedValues(lowerIndex));
end
