%% =========================================================================
%% FICHIER : section2_2_architecture_entrainement.m
%% TP4 - Section 2.2 : Implémenter et entraîner un CNN
%% =========================================================================

clear; close all; clc;

% Chargement des donnees preparees si elles ne sont pas en memoire
if ~exist('XTr', 'var')
    load donnees_divisees.mat;
end

% 1. Definition de l'architecture du CNN
layers = [
    imageInputLayer([28 28 1], 'Name', 'entree')
    
    convolution2dLayer(5, 8, 'Name', 'conv_1')
    batchNormalizationLayer('Name', 'bn_1')
    reluLayer('Name', 'relu_1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_1')
    
    convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'conv_2')
    batchNormalizationLayer('Name', 'bn_2')
    reluLayer('Name', 'relu_2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_2')
    
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv_3')
    batchNormalizationLayer('Name', 'bn_3')
    reluLayer('Name', 'relu_3')
    
    fullyConnectedLayer(10, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

% Verification des dimensions et parametres (permet de completer le tableau Q.6)
analyzeNetwork(layers);

% 2. Options d'apprentissage
rng(1);
options = trainingOptions('sgdm', ...
    'MaxEpochs', 5, ...
    'ValidationData', {XVal, yVal}, ...
    'ValidationFrequency', 50, ...
    'Plots', 'training-progress');

% 3. Lancement de l'entrainement
disp('Debut de l''entrainement du modele...');
model = trainNetwork(XTr, yTr, layers, options);

% 4. Sauvegarde du modele
save('mon_modele.mat', 'model');
disp('Modele entraine sauvegarde dans "mon_modele.mat".');