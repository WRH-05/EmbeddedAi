%% =========================================================================
%% FICHIER : section2_4_visualisation_couches.m
%% TP4 - Section 2.4 : Visualisation des couches cachées (Corrigé)
%% =========================================================================

clear; close all; clc;

% Chargement du modele et des donnees
if ~exist('model', 'var'), load mon_modele.mat; end
if ~exist('XTest', 'var'), load donnees_divisees.mat; end

%% --- [2.4 Q.1] Visualisation des filtres : conv_1 ET conv_3 ---

% 1. Filtres de la PREMIERE couche de convolution (conv_1 -> Couche 2)
filters_conv1 = model.Layers(2).Weights; % Taille: 5x5x1x8
figure('Name', '2.4 Q.1 - 4 Premiers filtres de conv_1 (Couche 2)');
for i = 1:4
    subplot(2, 2, i);
    imshow(filters_conv1(:,:,1,i), []);
    title(sprintf('Filtre %d (conv\\_1)', i));
end

% 2. Filtres de la DERNIERE couche de convolution (conv_3 -> Couche 10)
filters_conv3 = model.Layers(10).Weights; % Taille: 3x3x16x32
figure('Name', '2.4 Q.1 - 4 Premiers filtres de conv_3 (Couche 10)');
for i = 1:4
    subplot(2, 2, i);
    % On affiche le 1er canal d'entree de chacun des 4 premiers filtres
    imshow(filters_conv3(:,:,1,i), []); 
    title(sprintf('Filtre %d (conv\\_3 - canal 1)', i));
end

%% --- [2.4 Q.2] Convolutions brutes et reproduction manuelle ---

% Selection d'une image test aleatoire
m = size(XTest, 4);
rp = randperm(m, 1);
image = double(XTest(:,:,:,rp));

% 1. Convolutions 2D brutes avec les 8 filtres de conv_1
Img_flt = zeros(size(image,1), size(image,2), size(filters_conv1,4));
for i = 1:size(filters_conv1, 4)
    Img_flt(:,:,i) = conv2(image, filters_conv1(:,:,1,i), 'same');
end
figure('Name', '2.4 Q.2 - Convolutions 2D brutes (conv2)');
montage(mat2gray(Img_flt));
title('Convolutions brutes des 8 filtres de conv\_1 (sans biais ni centrage)');

% 2. Reproduction manuelle exacte de la 1ere carte de conv_1 (Q.2.c)
k = 1;
image_k = double(XTest(:,:,:,k));
L1 = model.Layers(1);

if isprop(L1, 'Mean')
    mu = L1.Mean; 
else
    mu = L1.AverageImage; 
end

Inrm = image_k - double(mu); % Etape 1 : soustraction de la moyenne
Wk = model.Layers(2).Weights(:,:,1,1);
bk = model.Layers(2).Bias(1);

% Etape 2 : convolution avec rotation 180° pour matcher le noyau MATLAB + biais
carte = conv2(Inrm, rot90(double(Wk), 2), 'valid') + double(bk);

% Verification de l'ecart avec activations()
ref = activations(model, XTest(:,:,:,k), 'conv_1');
ecart = max(max(abs(carte - double(ref(:,:,1)))));
fprintf('[2.4 Q.2c] Ecart maximal entre carte manuelle et activations = %g\n\n', ecart);

%% --- [2.4 Q.4 & Q.5] Cartes de caracteristiques (activations) ---
% Affiche automatiquement conv_1, conv_2 et conv_3 pour completer le tableau Q.5

clear featureMaps;
image_activations = XTest(:,:,:,rp);
couches = {'conv_1', 'conv_2', 'conv_3'};

for idx = 1:numel(couches)
    nomCouche = couches{idx};
    featureMaps = activations(model, image_activations, nomCouche);
    
    figure('Name', ['2.4 - Activations de ' nomCouche]);
    montage(mat2gray(featureMaps));
    title(sprintf('Cartes de caracteristiques de la couche %s', nomCouche));
    
    fprintf('[2.4 Q.5] Couche %s -> Dimensions des cartes : %s\n', ...
            nomCouche, mat2str(size(featureMaps)));
end