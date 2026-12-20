%% =========================================================================
%% FICHIER : section2_5_questions_reflexion.m
%% TP4 - Section 2.5 : Questions de réflexion
%% =========================================================================

clear; close all; clc;

% Chargement des variables necessaires
if ~exist('model', 'var'), load mon_modele.mat; end
if ~exist('XTest', 'var'), load donnees_divisees.mat; end

%% --- [2.5 Q.2] Suppression des couches de pooling ---
% Sans pooling, la taille spatiale finale avant FC reste 24x24 (28-4 par conv_1, conv_2 & 3 sont 'same')
entreesSansPool = 24 * 24 * 32;
paramFCsansPool = (entreesSansPool + 1) * 10;
fprintf('[2.5 Q.2] Sans pooling :\n');
fprintf('  Nombre d''entrees a la couche FC : %d\n', entreesSansPool);
fprintf('  Nombre de parametres FC          : %d\n\n', paramFCsansPool);

%% --- [2.5 Q.3] Robustesse au decalage (Equivariance / Invariance) ---
idx = 5; 
I = XTest(:,:,:,idx);
Id = circshift(I, [0 5]); % Decalage de 5 pixels vers la droite

[classe, scores] = classify(model, Id);
fprintf('[2.5 Q.3] Test de decalage horizontal (5 pixels) :\n');
fprintf('  Classe reelle : %s | Classe predite : %s (Confiance : %.1f %%)\n\n', ...
        char(yTest(idx)), char(classe), 100 * max(scores));

%% --- [2.5 Q.4] Doubler le nombre de filtres de conv_1 (de 8 a 16) ---
paramConv1 = (5 * 5 * 1 + 1) * 16;
paramConv2 = (3 * 3 * 16 + 1) * 16;
paramFC    = (6 * 6 * 32 + 1) * 10;
fprintf('[2.5 Q.4] Nombre de parametres si conv_1 a 16 filtres :\n');
fprintf('  Parametres conv_1 : %d\n', paramConv1);
fprintf('  Parametres conv_2 : %d\n', paramConv2);
fprintf('  Parametres FC     : %d\n\n', paramFC);

%% --- [2.5 Q.5] Impact de la Batch Normalization (test sur 2 epoques) ---
disp('[2.5 Q.5] Comparaison Avec / Sans Batch Normalization (2 epoques)...');

% Architecture de base
layers = model.Layers;

% Options d'apprentissage rapides (2 epoques)
options2 = trainingOptions('sgdm', ...
    'MaxEpochs', 2, ...
    'ValidationData', {XVal, yVal}, ...
    'ValidationFrequency', 50, ...
    'Plots', 'none', ...
    'Verbose', false);

% Modele AVEC Batch Normalization
rng(1);
disp('  -> Entrainement AVEC Batch Normalization...');
netBN = trainNetwork(XTr, yTr, layers, options2);
predBN = classify(netBN, XTest);
fprintf('     Exactitude test AVEC BN : %.2f %%\n', mean(predBN == yTest) * 100);

% Modele SANS Batch Normalization (suppression des couches 3, 7 et 11)
layersSansBN = layers;
layersSansBN([3, 7, 11]) = [];

rng(1);
disp('  -> Entrainement SANS Batch Normalization...');
netSansBN = trainNetwork(XTr, yTr, layersSansBN, options2);
predSansBN = classify(netSansBN, XTest);
fprintf('     Exactitude test SANS BN : %.2f %%\n', mean(predSansBN == yTest) * 100);