%% 2.1 - Jeu de donnees
clear; close all; clc
load TP4data.mat
yTrain = categorical(yTrain(:)); yTest = categorical(yTest(:));
ch = randperm(60000,20);
for j = 1:20
 subplot(4,5,j); imshow(XTrain(:,:,:,ch(j))); title(char(yTrain(ch(j))));
end
rng(1)
p = randperm(60000);
XVal = XTrain(:,:,:,p(1:6000)); yVal = yTrain(p(1:6000));
XTr = XTrain(:,:,:,p(6001:end)); yTr = yTrain(p(6001:end));
%% Verification supplementaire
size(XTrain), size(XTest), size(XTr), size(XVal)
class(XTrain), min(XTrain(:)), max(XTrain(:))
%% 2.2 - Architecture
layers = [imageInputLayer([28 28 1])
 convolution2dLayer(5,8)
 batchNormalizationLayer
 reluLayer
 maxPooling2dLayer(2,'Stride',2)
 convolution2dLayer(3,16,'Padding','same')
 batchNormalizationLayer
 reluLayer
 maxPooling2dLayer(2,'Stride',2)
 convolution2dLayer(3,32,'Padding','same')
 batchNormalizationLayer
 reluLayer
 fullyConnectedLayer(10)
 softmaxLayer
 classificationLayer];
analyzeNetwork(layers)
%% Entrainement
rng(1)
options = trainingOptions('sgdm', ...
 'MaxEpochs',5, ...
 'ValidationData',{XVal,yVal}, ...
 'ValidationFrequency',50, ...
 'Plots','training-progress');
model = trainNetwork(XTr,yTr,layers,options);
save('mon_modele.mat','model'); % sauvegarde activee
%% 2.3 Q1
Pred = classify(model,XTest);
fprintf('\nExactitude du modele : %f\n',mean(double(Pred == yTest))*100);
%% 2.3 Q2
rp = randperm(10000,20);
figure; % ajout pour conserver la figure precedente
for j = 1:20
 subplot(4,5,j); imshow(XTest(:,:,:,rp(j))); title(char(Pred(rp(j))))
end
idx = find(Pred ~= yTest);
figure;
for j = 1:min(10,numel(idx)) % protection si moins de 10 erreurs
 subplot(2,5,j); imshow(XTest(:,:,:,idx(j)));
 title(sprintf('Vrai %s / Pred %s',char(yTest(idx(j))),char(Pred(idx(j)))));
end

%% 2.3 Q3 - Matrice de confusion

Pred = classify(model,XTest);

C = accumarray([double(yTest) double(Pred)],1,[10 10]);

figure;
imagesc(C);
colorbar;
axis image;

set(gca,'XTick',1:10,'XTickLabel',0:9, ...
'YTick',1:10,'YTickLabel',0:9);

xlabel('Classe predite');
ylabel('Classe reelle');
title('Matrice de confusion');

% Affichage des valeurs dans les carres
for i = 1:10
for j = 1:10

if C(i,j) > max(C(:))/2
couleur = 'k';
else
couleur = 'w';
end

text(j,i,num2str(C(i,j)), ...
'HorizontalAlignment','center', ...
'Color',couleur, ...
'FontSize',10, ...
'FontWeight','bold');
end
end

% Calcul de l'exactitude
Exactitude = 100*trace(C)/sum(C(:));

fprintf('Exactitude : %.2f %%\n',Exactitude);
%% 2.4 Q1 - changer 2 en 10 puis relancer
NCouche=10;
clear filters image Img_flt
m=size(XTest,4);
rp=randperm(m,1);
image=double(XTest(:,:,:,rp));
filters=model.Layers(NCouche).Weights;
figure;
subplot(2,2,1); imshow(filters(:,:,1,1),[]); title('Filtre 1');
subplot(2,2,2); imshow(filters(:,:,1,2),[]); title('Filtre 2');
subplot(2,2,3); imshow(filters(:,:,1,3),[]); title('Filtre 3');
subplot(2,2,4); imshow(filters(:,:,1,4),[]); title('Filtre 4');
%% 2.4 Q2 - convolution brute (choisir NCouche=2 avant)
Img_flt=zeros(size(image,1),size(image,2),size(filters,4));
for i=1:size(filters,4)
 Img_flt(:,:,i)=conv2(image,filters(:,:,1,i),'same');
end
figure; montage(mat2gray(Img_flt))
%% 2.4 Q2c - carte manuelle
k=1;
image=double(XTest(:,:,:,k));
L1=model.Layers(1);
if isprop(L1,'Mean'), mu=L1.Mean; else, mu=L1.AverageImage; end
Inrm=image-double(mu);
Wk=model.Layers(2).Weights(:,:,1,1);
bk=model.Layers(2).Bias(1);
carte=conv2(Inrm,rot90(double(Wk),2),'valid')+double(bk); % completion corrigee
ref=activations(model,XTest(:,:,:,k),'conv_1');
ecart=max(max(abs(carte-double(ref(:,:,1)))));
fprintf('Ecart maximal = %g\n',ecart);
%% 2.4 Q4-Q5 - changer conv_1 en conv_2 puis conv_3
clc
clear featureMaps image
m=size(XTest,4);
rp=randperm(m,1);
image=XTest(:,:,:,rp);
Couche='conv_1';
featureMaps=activations(model,image,Couche);
figure; montage(mat2gray(featureMaps));
title(sprintf('Cartes de caracteristiques de la couche %s',Couche));
size(featureMaps) % ajout
%% 2.5 Q1-Q2 - calculs supplementaires
entreesSansPool=24*24*32
paramFCsansPool=(entreesSansPool+1)*10
%% 2.5 Q3
idx=5; I=XTest(:,:,:,idx);
Id=circshift(I,[0 5]);
[classe,scores]=classify(model,Id);
fprintf('Vrai : %s | Pred : %s (%.0f %%)\n',char(yTest(idx)),char(classe),100*max(scores));
%% 2.5 Q4 - calculs supplementaires
paramConv1=(5*5*1+1)*16
paramConv2=(3*3*16+1)*16
paramFC=(6*6*32+1)*10
%% 2.5 Q5 - proposition supplementaire
opt2=options; opt2.MaxEpochs=2;
rng(1); netBN=trainNetwork(XTr,yTr,layers,opt2);
layersSansBN=layers; layersSansBN([3 7 11])=[];
rng(1); netSansBN=trainNetwork(XTr,yTr,layersSansBN,opt2);