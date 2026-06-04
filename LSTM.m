%% Clear workspace and command window
warning off             % Turn off warning messages
close all               % Close all open figure windows
clear                   % Clear variables from the workspace
clc                     % Clear the command window

%% Import data: single-column time series data
result = xlsread('Your data.xlsx');

%% Data analysis
num_samples = length(result);  % Number of original samples
kim = 15;                      % Delay step: use kim historical values as input features
zim = 1;                       % Forecast horizon: predict zim time steps ahead

%% Construct supervised learning dataset
for i = 1 : num_samples - kim - zim + 1
    res(i, :) = [reshape(result(i : i + kim - 1), 1, kim), result(i + kim + zim - 1)];
end

%% Dataset settings
outdim = 1;                            % The last column is the output
num_size = 0.7;                        % Proportion of samples used for training
num_train_s = round(num_size * size(res, 1)); % Number of training samples based on constructed dataset
f_ = size(res, 2) - outdim;            % Number of input features

% %% Manually split training and testing sets, if needed
% temp = 1 : 1 : 922;
%
% P_train = res(temp(1 : 700), 1 : 15)';
% T_train = res(temp(1 : 700), 16)';
% M = size(P_train, 2);
%
% P_test = res(temp(701 : end), 1 : 15)';
% T_test = res(temp(701 : end), 16)';
% N = size(P_test, 2);

%% Split training and testing sets
P_train = res(1 : num_train_s, 1 : f_)';
T_train = res(1 : num_train_s, f_ + 1 : end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1 : end, 1 : f_)';
T_test = res(num_train_s + 1 : end, f_ + 1 : end)';
N = size(P_test, 2);

%% Data normalization
[P_train, ps_input] = mapminmax(P_train, 0, 1);
P_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

%% Reshape data
% Reshaping the data into one-dimensional samples is one possible processing method.
% The data can also be reshaped into two-dimensional or three-dimensional forms,
% but the corresponding model structure must be adjusted accordingly.
% The input data structure should always be consistent with the input layer.
P_train = double(reshape(P_train, f_, 1, 1, M));
P_test  = double(reshape(P_test,  f_, 1, 1, N));

t_train = t_train';
t_test  = t_test';

%% Convert data format
for i = 1 : M
    p_train{i, 1} = P_train(:, :, 1, i);
end

for i = 1 : N
    p_test{i, 1} = P_test(:, :, 1, i);
end

%% Create LSTM model
layers = [
    sequenceInputLayer(f_)              % Input layer

    lstmLayer(10, 'OutputMode', 'last') % LSTM layer
    reluLayer                           % ReLU activation layer

    fullyConnectedLayer(1)              % Fully connected layer
    regressionLayer];                   % Regression layer

%% Training options
% options = trainingOptions('adam', ...       % Adam gradient descent algorithm
%     'MaxEpochs', 1200, ...                  % Maximum number of epochs
%     'InitialLearnRate', 5e-3, ...           % Initial learning rate
%     'LearnRateSchedule', 'piecewise', ...   % Learning rate schedule
%     'LearnRateDropFactor', 0.1, ...         % Learning rate drop factor
%     'LearnRateDropPeriod', 800, ...         % After 800 epochs, learning rate becomes 0.005 * 0.1
%     'Shuffle', 'every-epoch', ...           % Shuffle the dataset every epoch
%     'Plots', 'training-progress', ...       % Plot training progress
%     'Verbose', false);

options = trainingOptions('adam', ...                 % Adam optimizer
    'MaxEpochs', 300, ...                             % Maximum number of epochs
    'GradientThreshold', 1, ...                       % Gradient threshold
    'InitialLearnRate', 5e-3, ...                     % Initial learning rate
    'LearnRateSchedule', 'piecewise', ...             % Learning rate schedule
    'LearnRateDropPeriod', 250, ...                   % Adjust the learning rate after 250 epochs
    'LearnRateDropFactor', 0.1, ...                   % Learning rate drop factor
    'L2Regularization', 1e-4, ...                     % L2 regularization parameter
    'ExecutionEnvironment', 'auto', ...               % Training environment
    'Verbose', false, ...                             % Disable detailed training output
    'Plots', 'training-progress');                    % Plot training progress

%% Train the model
net = trainNetwork(p_train, t_train, layers, options);

%% Simulation and prediction
t_sim1 = predict(net, p_train);
t_sim2 = predict(net, p_test);

%% Reverse normalization
T_sim1 = mapminmax('reverse', t_sim1, ps_output);
T_sim2 = mapminmax('reverse', t_sim2, ps_output);

%% Root mean square error
error1 = sqrt(sum((T_sim1' - T_train).^2) ./ M);
error2 = sqrt(sum((T_sim2' - T_test).^2) ./ N);

%% View network architecture
analyzeNetwork(net)

%% Plot training set prediction results
figure
plot(1 : M, T_train, 'r-', 1 : M, T_sim1, 'b-', 'LineWidth', 1)
legend('Actual value', 'Predicted value')
xlabel('Prediction sample')
ylabel('Prediction result')
plot_title = {'Training Set Prediction Results'; ['RMSE = ' num2str(error1)]};
title(plot_title)
xlim([1, M])
grid on

%% Plot testing set prediction results
figure
plot(1 : N, T_test, 'r-', 1 : N, T_sim2, 'b-', 'LineWidth', 1)
legend('Actual value', 'Predicted value')
xlabel('Prediction sample')
ylabel('Prediction result')
plot_title = {'Testing Set Prediction Results'; ['RMSE = ' num2str(error2)]};
title(plot_title)
xlim([1, N])
grid on

%% Calculate evaluation metrics
% R-squared
R1 = 1 - norm(T_train - T_sim1')^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test  - T_sim2')^2 / norm(T_test  - mean(T_test))^2;

disp(['R2 of the training set: ', num2str(R1)])
disp(['R2 of the testing set: ', num2str(R2)])

% Mean absolute error
mae1 = sum(abs(T_sim1' - T_train)) ./ M;
mae2 = sum(abs(T_sim2' - T_test)) ./ N;

disp(['MAE of the training set: ', num2str(mae1)])
disp(['MAE of the testing set: ', num2str(mae2)])

% Mean bias error
mbe1 = sum(T_sim1' - T_train) ./ M;
mbe2 = sum(T_sim2' - T_test) ./ N;

disp(['MBE of the training set: ', num2str(mbe1)])
disp(['MBE of the testing set: ', num2str(mbe2)])

% Mean absolute percentage error
mape1 = sum(abs((T_sim1' - T_train) ./ T_train)) ./ M;
mape2 = sum(abs((T_sim2' - T_test) ./ T_test)) ./ N;

disp(['MAPE of the training set: ', num2str(mape1)])
disp(['MAPE of the testing set: ', num2str(mape2)])

%% Plot scatter diagrams
sz = 25;
c = 'b';

figure
scatter(T_train, T_sim1, sz, c)
hold on
plot(xlim, ylim, '--k')
xlabel('Actual values of the training set')
ylabel('Predicted values of the training set')
xlim([min(T_train) max(T_train)])
ylim([min(T_sim1) max(T_sim1)])
title('Predicted Values vs. Actual Values: Training Set')
grid on

figure
scatter(T_test, T_sim2, sz, c)
hold on
plot(xlim, ylim, '--k')
xlabel('Actual values of the testing set')
ylabel('Predicted values of the testing set')
xlim([min(T_test) max(T_test)])
ylim([min(T_sim2) max(T_sim2)])
title('Predicted Values vs. Actual Values: Testing Set')
grid on