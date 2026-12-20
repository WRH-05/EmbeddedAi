%% =========================================================================
%% FICHIER : section2_3_evaluation_test.m
%% TP4 - Section 2.3 : Évaluer la précision sur l'ensemble de test
%% =========================================================================

clear; close all; clc;

% Chargement du modele et des donnees de test si necessaire
if ~exist('model', 'var'), load mon_modele.mat; end
if ~exist('XTest', 'var'), load donnees_divisees.mat; end

%% --- [2.3 Q.1] Exactitude globale sur le jeu de test ---
Pred = classify(model, XTest);
accTest = mean(double(Pred == yTest)) * 100;
fprintf('\nExactitude du modele sur le jeu de test : %.2f %%\n\n', accTest);

%% --- [2.3 Q.2] Visualisation de prédictions et d'erreurs ---
% Affichage de 20 predictions aleatoires
rp = randperm(10000, 20);
figure('Name', '20 Predictions aleatoires');
for j = 1:20
    subplot(4, 5, j); 
    imshow(XTest(:,:,:,rp(j))); 
    title(char(Pred(rp(j))));
end

% Affichage d'exemples mal classes (jusqu'a 10 erreurs)
idx = find(Pred ~= yTest);
figure('Name', 'Erreurs de classification');
for j = 1:min(10, numel(idx))
    subplot(2, 5, j); 
    imshow(XTest(:,:,:,idx(j)));
    title(sprintf('Vrai %s / Pred %s', char(yTest(idx(j))), char(Pred(idx(j)))));
end

%% --- [2.3 Q.3] Matrice de confusion ---
C = accumarray([double(yTest), double(Pred)], 1, [10 10]);

figure('Name', 'Matrice de confusion');
imagesc(C);
colorbar;
axis image;

set(gca, 'XTick', 1:10, 'XTickLabel', 0:9, ...
         'YTick', 1:10, 'YTickLabel', 0:9);
xlabel('Classe predite');
ylabel('Classe reelle');
title('Matrice de confusion');

% Affichage des nombres dans chaque case
for i = 1:10
    for j = 1:10
        if C(i,j) > max(C(:))/2
            couleur = 'k';
        else
            couleur = 'w';
        end
        text(j, i, num2str(C(i,j)), ...
            'HorizontalAlignment', 'center', ...
            'Color', couleur, ...
            'FontSize', 10, ...
            'FontWeight', 'bold');
    end
end

exactitudeMatrice = 100 * trace(C) / sum(C(:));
fprintf('Exactitude verifiee avec la matrice : %.2f %%\n', exactitudeMatrice);