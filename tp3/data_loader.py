"""
data_loader.py - Module de chargement central des données et des poids
"""
import os
import scipy.io
import numpy as np

# Vérification de la présence des fichiers
for f in ['TP3data1.mat', 'TP3poids.mat']:
    if not os.path.exists(f):
        raise FileNotFoundError(f"Le fichier '{f}' est introuvable. Placez-le dans le même dossier !")

# 1. Chargement des données d'apprentissage (X et y)
data = scipy.io.loadmat('tp3/TP3data1.mat')
X = data['X']        # Dimensions : (5000, 400)
y = data['y']        # Dimensions : (5000, 1)

# 2. Chargement des poids entraînés (Theta1 et Theta2)
weights = scipy.io.loadmat('tp3/TP3poids.mat')
Theta1 = weights['Theta1']  # Dimensions : (25, 401)
Theta2 = weights['Theta2']  # Dimensions : (10, 26)

# 3. Vectorisation des paramètres en 1D (nn_params)
nn_params = np.concatenate([Theta1.flatten(), Theta2.flatten()])

# 4. Constantes globales du réseau
INPUT_LAYER_SIZE = 400      # 20x20 pixels
HIDDEN_LAYER_SIZE = 25     # 25 neurones cachés
NUM_LABELS = 10            # 10 classes (chiffres 1 à 10, où 10 correspond au 0)
M = X.shape[0]              # 5000 exemples