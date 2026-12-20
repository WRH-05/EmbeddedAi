%% =========================================================================
%% FICHIER : section2_1_jeu_de_donnees.m
%% TP4 - Section 2.1 : Jeu de donnees MNIST
%% =========================================================================

clear; close all; clc;

% 1. Chargement des donnees
load TP4data.mat;

% Conversion des etiquettes en donnees categorielles
yTrain = categorical(yTrain(:)); 
yTest  = categorical(yTest(:));

% 2. Affichage de 20 chiffres aleatoires
ch = randperm(60000, 20);
figure('Name', '20 Exemples du jeu d''entrainement');
for j = 1:20
    subplot(4, 5, j); 
    imshow(XTrain(:,:,:,ch(j))); 
    title(char(yTrain(ch(j))));
end

% 3. Partitionnement des donnees (6000 validation, 54000 entrainement)
rng(1);
p = randperm(60000);
XVal = XTrain(:,:,:, p(1:6000));     
yVal = yTrain(p(1:6000));
XTr  = XTrain(:,:,:, p(6001:end));  
yTr  = yTrain(p(6001:end));

% 4. Question 2.1 - Q.1 : Dimensions et plage de valeurs
disp('--- [2.1 Q.1] Dimensions des matrices ---');
fprintf('XTrain : %s\n', mat2str(size(XTrain)));
fprintf('XTest  : %s\n', mat2str(size(XTest)));
fprintf('XTr    : %s\n', mat2str(size(XTr)));
fprintf('XVal   : %s\n', mat2str(size(XVal)));

disp('--- [2.1 Q.1] Type et plage des pixels ---');
fprintf('Classe : %s\n', class(XTrain));
fprintf('Valeur minimale : %f | maximale : %f\n', min(XTrain(:)), max(XTrain(:)));

% Sauvegarde des ensembles prepares pour les scripts suivants
save('donnees_divisees.mat', 'XTr', 'yTr', 'XVal', 'yVal', 'XTest', 'yTest');
disp('Donnees decoupees sauvegardees dans "donnees_divisees.mat".');