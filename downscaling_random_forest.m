clc;
clear;
close all;
% The model runs and iterates over feature subsets until it finds
% models that satisfy the target performance conditions (repeats
% until 2 models meeting the criteria are found)

% Set the file path and name
excelFileName = 'precmon-c';
data = xlsread(excelFileName);

% Initialize an empty cell array to store the model information
modelInfo = {};
% Initialize an empty cell array to store the feature importance
featureImportance1 = {};
featureImportance2 = {};
% Initialize an empty cell array to store the rank one information
rankOneInfo = {};





Ytrn = zeros(17818,2);
Ytst = zeros(4454,2);


% RF parameters for regression
Method = 'Bag';
%LSBoost
%Bag
% Set the percentage for the test data
testPercentage = 0.2;

% Initialize the maximum KGE to a very small value
maxKGE = -Inf;
% Initialize the best model, train, and test data
bestModel = [];
bestTrain = [];
bestTest = [];

% Initialize a flag to indicate whether the desired conditions are met
desiredConditionsMet = false;

% Initialize the iteration counter
iter = 1;

% Initialize a counter for the number of models found
modelCount = 0;

% Start a timer
tic;

while modelCount < 1
 % Randomly permute the rows
 permutation = randperm(size(data, 1));
 data = data(permutation, :);

 % Split data into training and testing sets with the selected
 % percentage,randomly
 numTestRows = round(testPercentage * size(data,1));
 train = data(numTestRows + 1:end, :);
 test = data(1:numTestRows, :);

 % Extract the input features (X) and target variable (Y) from the train data
 X_trn = train(:, 2:7);
 Y_trn = train(:, 8);

 X_tst = test(:, 2:7);
 Y_tst = test(:, 8);

 %% Create RF model
  hyperparamOptimizationOptions = struct('MaxObjectiveEvaluations', 100,...
     'UseParallel', true, 'Optimizer', 'bayesopt', 'ShowPlots', false);
  
  rfModel = fitrensemble(X_trn,Y_trn,...
    'Learners','Tree',...
    'Method', Method,...
    'OptimizeHyperparameters',{'NumlearningCycles','MinLeafSize', 'MaxNumSplits'},...
    'HyperparameterOptimizationOptions', hyperparamOptimizationOptions);
  

 %% Predict the labels for the train set
 Y_trnhat = predict(rfModel, X_trn);

 % Calculate KGE for train data
 r_train = corr(Y_trn, Y_trnhat); % Pearson correlation coefficient
 alpha_train = std(Y_trnhat) / std(Y_trn); % relative variability
 beta_train = mean(Y_trnhat) / mean(Y_trn); % bias ratio
 KGE_train = 1 - sqrt((r_train - 1)^2 + (alpha_train - 1)^2 + (beta_train - 1)^2);

 % Predict the labels for the test set
 Y_tsthat = predict(rfModel, X_tst);

 % Calculate KGE for test data
 r_test = corr(Y_tst, Y_tsthat); % Pearson correlation coefficient
 alpha_test = std(Y_tsthat) / std(Y_tst); % relative variability
 beta_test = mean(Y_tsthat) / mean(Y_tst); % bias ratio
 KGE_test = 1 - sqrt((r_test - 1)^2 + (alpha_test - 1)^2 + (beta_test - 1)^2);

 fprintf('Iteration %d:KGE (train) = %f, KGE (test) = %f\n', iter,KGE_train, KGE_test);

 %% If the current KGE is higher than the maximum KGE
 
 if KGE_train > 0.6 && ((KGE_train-KGE_test)/(KGE_train))<0.25

  % Save the model, train, and test data of this iteration
  modelCount = modelCount + 1;
  save(['model', num2str(modelCount), '.mat'], 'rfModel', 'train', 'test');

  % Calculate feature importance

  importance2 = oobPermutedPredictorImportance(rfModel);
  % Save the feature importance in an Excel file

  xlswrite(['feature_importance2', num2str(modelCount), '.xlsx'], importance2);

   % Calculate NSE, MSE, and NMSE for training data
 NSE_train = 1 - sum((Y_trn - Y_trnhat).^2) ./ sum((Y_trn - mean(Y_trn)).^2);
 MSE_train = mean((Y_trn - Y_trnhat).^2);
 NMSE_train = MSE_train ./ var(Y_trn);
 % Calculate R-squared for training data
 residuals_train = Y_trn - Y_trnhat;
 SSTot_train = sum((Y_trn - mean(Y_trn)).^2);
 SSRes_train = sum(residuals_train.^2);
 R_sq_train = 1 - SSRes_train / SSTot_train;

% Taylor-trn

% Calculate the standard deviation of observations and predictions
std_obs_trn = std(Y_trn);
std_pred_trn = std(Y_trnhat);

% Calculate the Pearson correlation coefficient
corr_coef_trn = corr(Y_trn, Y_trnhat);

% Taylor Skill Score using the formula you provided
tss_trn = (2*(1+corr_coef_trn))/(((std_pred_trn/std_obs_trn)+(std_obs_trn/std_pred_trn))^2);


%% Calculate NSE, MSE, and NMSE for test data

 NSE_test = 1 - sum((Y_tst - Y_tsthat).^2) ./ sum((Y_tst - mean(Y_tst)).^2);
 MSE_test = mean((Y_tst - Y_tsthat).^2);
 NMSE_test = MSE_test ./ var(Y_tst);
 % Calculate R-squared for test data
 residuals_test = Y_tst - Y_tsthat;
 SSTot_test = sum((Y_tst - mean(Y_tst)).^2);
 SSRes_test = sum(residuals_test.^2);
 R_sq_test = 1 - SSRes_test / SSTot_test;

% Taylor-tst

% Calculate the standard deviation of observations and predictions
std_obs_tst = std(Y_tst);
std_pred_tst = std(Y_tsthat);

% Calculate the Pearson correlation coefficient
corr_coef_tst = corr(Y_tst, Y_tsthat);

% Taylor Skill Score using the formula you provided
tss_tst = (2*(1+corr_coef_tst))/(((std_pred_tst/std_obs_tst)+(std_obs_tst/std_pred_tst))^2);

% Append the model information to the cell array
 modelInfo = [modelInfo; modelCount, KGE_train, KGE_test, ...
 R_sq_train, R_sq_test,...
 tss_trn, tss_tst,...
 NSE_train, NSE_test, ...
 MSE_train, MSE_test, ...
 NMSE_train, NMSE_test];
 


  
 
 else
  % Increment the iteration counter
  iter = iter + 1;
 end
end

% Stop the timer and display the elapsed time
toc;
%% Write the cell array to an Excel file
writecell(modelInfo, 'modelInfo.xlsx');


%% saving workspace 
save('workspace-precmon-c.mat');
