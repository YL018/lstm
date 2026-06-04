%% Clear environment variables
warning off             % Turn off warning messages
close all               % Close all open figure windows
clear                   % Clear workspace variables
clc                     % Clear command window

%% Import data (single-column time series data)
result = xlsread('Your data.xlsx');

%% Data analysis
num_samples = length(result);  % Number of original samples
kim = 15;                      % Lag order: use the previous kim values as predictors
zim = 1;                       % Forecast horizon: predict the value zim steps ahead

%% Construct the supervised learning dataset
% Each row contains kim historical observations as inputs and one future value as output.
for i = 1: num_samples - kim - zim + 1
    res(i, :) = [reshape(result(i: i + kim - 1), 1, kim), result(i + kim + zim - 1)];
end

%% Dataset analysis
outdim = 1;                                  % The last column is the output
num_size = 0.7;                              % Proportion of the dataset used for training
num_train_s = round(num_size * size(res, 1));% Number of training samples after dataset construction
f_ = size(res, 2) - outdim;                  % Input feature dimension

%% Split the training and testing sets
P_train = res(1: num_train_s, 1: f_)';
T_train = res(1: num_train_s, f_ + 1: end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1: end, 1: f_)';
T_test = res(num_train_s + 1: end, f_ + 1: end)';
N = size(P_test, 2);

%% Data normalization
[p_train, ps_input] = mapminmax(P_train, 0, 1);
p_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

%% Transpose data to fit the model input format
p_train = p_train';
p_test = p_test';
t_train = t_train';
t_test = t_test';

%% Train the random forest model
trees = 100;                                      % Number of decision trees
leaf  = 5;                                        % Minimum leaf size
OOBPrediction = 'on';                             % Enable out-of-bag error estimation
OOBPredictorImportance = 'on';                    % Enable predictor importance calculation
Method = 'regression';                            % Regression task

net = TreeBagger(trees, p_train, t_train, ...
    'OOBPredictorImportance', OOBPredictorImportance, ...
    'Method', Method, ...
    'OOBPrediction', OOBPrediction, ...
    'MinLeafSize', leaf);

importance = net.OOBPermutedPredictorDeltaError;  % Predictor importance

%% Model prediction
t_sim1 = predict(net, p_train);
t_sim2 = predict(net, p_test);

%% Reverse normalization
T_sim1 = mapminmax('reverse', t_sim1, ps_output);
T_sim2 = mapminmax('reverse', t_sim2, ps_output);

%% Root mean square error
error1 = sqrt(sum((T_sim1' - T_train).^2) ./ M);
error2 = sqrt(sum((T_sim2' - T_test ).^2) ./ N);

%% Plot training set prediction results
figure
plot(1: M, T_train, 'r-', 1: M, T_sim1, 'b-', 'LineWidth', 1)
legend('Observed value', 'Predicted value')
xlabel('Prediction sample')
ylabel('Prediction result')
plot_title = {'Training Set Prediction Results'; ['RMSE = ' num2str(error1)]};
title(plot_title)
xlim([1, M])
grid on

%% Plot testing set prediction results
figure
plot(1: N, T_test, 'r-', 1: N, T_sim2, 'b-', 'LineWidth', 1)
legend('Observed value', 'Predicted value')
xlabel('Prediction sample')
ylabel('Prediction result')
plot_title = {'Testing Set Prediction Results'; ['RMSE = ' num2str(error2)]};
title(plot_title)
xlim([1, N])
grid on

%% Plot out-of-bag error curve
figure
plot(1: trees, oobError(net), 'b-', 'LineWidth', 1)
legend('OOB error curve')
xlabel('Number of decision trees')
ylabel('Out-of-bag error')
xlim([1, trees])
grid on

%% Plot predictor importance
figure
bar(importance)
legend('Importance')
xlabel('Feature')
ylabel('Predictor importance')

%% Calculate evaluation metrics
% R-squared
R1 = 1 - norm(T_train - T_sim1')^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test  - T_sim2')^2 / norm(T_test  - mean(T_test ))^2;

disp(['R2 of the training set: ', num2str(R1)])
disp(['R2 of the testing set: ', num2str(R2)])

% Mean absolute error
mae1 = sum(abs(T_sim1' - T_train)) ./ M;
mae2 = sum(abs(T_sim2' - T_test )) ./ N;

disp(['MAE of the training set: ', num2str(mae1)])
disp(['MAE of the testing set: ', num2str(mae2)])

% Mean bias error
mbe1 = sum(T_sim1' - T_train) ./ M;
mbe2 = sum(T_sim2' - T_test ) ./ N;

disp(['MBE of the training set: ', num2str(mbe1)])
disp(['MBE of the testing set: ', num2str(mbe2)])

% Mean absolute percentage error
mape1 = sum(abs((T_sim1' - T_train) ./ T_train)) ./ M;
mape2 = sum(abs((T_sim2' - T_test ) ./ T_test )) ./ N;

disp(['MAPE of the training set: ', num2str(mape1)])
disp(['MAPE of the testing set: ', num2str(mape2)])

%% Plot scatter diagrams
sz = 25;
c = 'b';

figure
scatter(T_train, T_sim1, sz, c)
hold on
plot(xlim, ylim, '--k')
xlabel('Observed values of the training set')
ylabel('Predicted values of the training set')
xlim([min(T_train) max(T_train)])
ylim([min(T_sim1) max(T_sim1)])
title('Predicted vs. Observed Values of the Training Set')
grid on

figure
scatter(T_test, T_sim2, sz, c)
hold on
plot(xlim, ylim, '--k')
xlabel('Observed values of the testing set')
ylabel('Predicted values of the testing set')
xlim([min(T_test) max(T_test)])
ylim([min(T_sim2) max(T_sim2)])
title('Predicted vs. Observed Values of the Testing Set')
grid on