%%  清空环境变量
warning off             
close all               
clear                   
clc                     

%%  导入数据
res = xlsread('data.xlsx');    

%%  数据分析                            
num_size = 0.7;                              
outdim = 1;                                  
num_samples = size(res, 1);                  
res = res(randperm(num_samples), :);         
num_train_s = round(num_size * num_samples); 
f_ = size(res, 2) - outdim;                  

%%  划分训练集和测试集
P_train = res(1: num_train_s, 1: f_)';
T_train = res(1: num_train_s, f_ + 1: end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1: end, 1: f_)';
T_test = res(num_train_s + 1: end, f_ + 1: end)';
N = size(P_test, 2);

%%  数据归一化
[P_train, ps_input] = mapminmax(P_train, 0, 1);
P_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

%%  数据平铺
P_train =  double(reshape(P_train, f_, 1, 1, M));
P_test  =  double(reshape(P_test , f_, 1, 1, N));

t_train = double(t_train)';
t_test  = double(t_test)' ;

%%  数据格式转换
for i = 1 : M
    p_train{i, 1} = P_train(:, :, 1, i)';
end

for i = 1 : N
    p_test{i, 1}  = P_test( :, :, 1, i)';
end


%% 设置Transformer网络结构
numChannels = 1;               
maxPosition = 32;              
numHeads = 4;      
numKeyChannels = numHeads*32;   

layers = [ 
    sequenceInputLayer(numChannels,Name="input")                          
    positionEmbeddingLayer(numChannels,maxPosition,Name="pos-emb");      
    additionLayer(2, Name="add")                                          
    selfAttentionLayer(numHeads,numKeyChannels,'AttentionMask','causal')  
    selfAttentionLayer(numHeads,numKeyChannels)                           
    indexing1dLayer("last") 
    lstmLayer(128,"OutputMode","last","Name",'LSTM')              
    reluLayer("Name", "relu_")                                  
    dropoutLayer(0.02,'Name','dropout')
    fullyConnectedLayer(numChannels)
    regressionLayer];

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph,"input","add/in2");

%% 训练参数设置
options = trainingOptions('adam', ...    
    'MaxEpochs', 500,...                 
    'MiniBatchSize', 128, ...             
    'InitialLearnRate',0.001,...       
    'GradientThreshold', 1,...           
    'Shuffle','every-epoch', ...
    'Verbose', 1);

%% 训练
[net, info] = trainNetwork(p_train, t_train, lgraph, options);

%% 损失变换曲线
figure
subplot(2,1,1)
plot(1 : length(info.TrainingLoss), info.TrainingLoss, 'LineWidth', 1.5);
title('训练损失loss', 'FontSize', 10);
legend('训练损失loss')
xlabel('迭代次数', 'FontSize', 10);
ylabel('训练损失loss', 'FontSize', 10);
xlim([1, length(info.TrainingLoss)])
grid on
subplot(2,1,2)
plot(1 : length(info.TrainingRMSE), info.TrainingRMSE,'r-', 'LineWidth', 1.5);
title('训练损失RMSE', 'FontSize', 10);
legend('训练损失RMSE')
xlabel('迭代次数', 'FontSize', 10);
ylabel('训练损失RMSE', 'FontSize', 10);
xlim([1, length(info.TrainingRMSE)])
grid on

%%  查看网络结构
analyzeNetwork(net)

%%  仿真测试
t_sim1 = predict(net, p_train); 
t_sim2 = predict(net , p_test); 
%%  数据反归一化
T_sim1 = mapminmax('reverse', t_sim1, ps_output);
T_sim2 = mapminmax('reverse', t_sim2, ps_output);

T_sim1 = double(T_sim1);
T_sim2 = double(T_sim2);

%%  均方根误差
error1 = sqrt(sum((T_sim1' - T_train).^2) ./ M);
error2 = sqrt(sum((T_sim2' - T_test ).^2) ./ N);

%%  相关指标计算
%  R2
R1 = 1 - norm(T_train' - T_sim1)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test'  - T_sim2)^2 / norm(T_test  - mean(T_test ))^2;

disp(['训练集数据的R2为：', num2str(R1)])
disp(['测试集数据的R2为：', num2str(R2)])

%均方误差 MSE
mse1 = sum((T_sim1' - T_train).^2)./M;
mse2 = sum((T_sim2' - T_test).^2)./N;

disp(['训练集数据的MSE为：', num2str(mse1)])
disp(['测试集数据的MSE为：', num2str(mse2)])
%%
%RPD 剩余预测残差
SE1=std(T_sim1'-T_train);
RPD1=std(T_train)/SE1;

SE=std(T_sim2'-T_test);
RPD2=std(T_test)/SE;

disp(['训练集数据的RPD为：', num2str(RPD1)])
disp(['测试集数据的RPD为：', num2str(RPD2)])

%  MAE
mae1 = sum(abs(T_sim1' - T_train)) ./ M ;
mae2 = sum(abs(T_sim2' - T_test )) ./ N ;

disp(['训练集数据的MAE为：', num2str(mae1)])
disp(['测试集数据的MAE为：', num2str(mae2)])

%  MApe
MAPE1 = mean(abs((T_train - T_sim1')./T_train));
MAPE2 = mean(abs((T_test - T_sim2')./T_test));
disp(['训练集的MAPE为：  ',num2str(MAPE1)])
disp(['测试集的MAPE为：  ',num2str(MAPE2)])

%  MBE
mbe1 = sum(T_sim1' - T_train) ./ M ;
mbe2 = sum(T_sim2' - T_test ) ./ N ;

disp(['训练集数据的MBE为：', num2str(mbe1)])
disp(['测试集数据的MBE为：', num2str(mbe2)])

% RMSE
rmse1 =sqrt(sumsqr(T_sim1' - T_train)/ M);
rmse2 = sqrt(sumsqr(T_sim2' - T_test ) / N) ;

disp(['训练集数据的RMSE为：', num2str(rmse1)])
disp(['测试集数据的RMSE为：', num2str(rmse2)])


%%  绘图
figure
plot(1: M, T_train, 'r-', 1: M, T_sim1, 'b-', 'LineWidth', 1)
legend('真实值', 'Transformer-LSTM预测值')
xlabel('预测样本')
ylabel('预测结果')
string = {'训练集预测结果对比'; ['RMSE=' num2str(error1)]};
title(string)
grid

figure
plot(1: N, T_test, 'r-', 1: N, T_sim2, 'b-', 'LineWidth', 1)
legend('真实值', 'Transformer-LSTM预测值')
xlabel('预测样本')
ylabel('预测结果')
string = {'测试集预测结果对比'; ['RMSE=' num2str(error2)]};
title(string)
grid

%% 测试集结果
figure;
ploterrhist(T_test'-T_sim2,'误差直方图');

%% 计算残差
residuals =T_sim2' - T_test;
figure
plot(1: N, residuals, 'b-*', 'LineWidth', 1)
legend('测试集残差')
xlabel('预测样本')
ylabel('预测结果')
xlim([1, N])
grid

%  绘制散点图
sz = 25;
c = 'b';

figure
scatter(T_train, T_sim1, sz, c)
hold on
plot(xlim, ylim, '--k')
xlabel('训练集真实值');
ylabel('训练集预测值');
xlim([min(T_train) max(T_train)])
ylim([min(T_sim1) max(T_sim1)])
title('训练集预测值 vs. 训练集真实值')

figure
scatter(T_test, T_sim2, sz, c)
hold on
plot(xlim, ylim, '--k')
xlabel('测试集真实值');
ylabel('测试集预测值');
xlim([min(T_test) max(T_test)])
ylim([min(T_sim2) max(T_sim2)])
title('测试集预测值 vs. 测试集真实值')