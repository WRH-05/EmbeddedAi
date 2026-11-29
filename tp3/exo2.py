import numpy as np
import scipy.io

# -------------------------------------------------------------
# Chargement des poids entraînés et vérification des dimensions
# -------------------------------------------------------------
weights = scipy.io.loadmat('tp3/TP3poids.mat')
Theta1 = weights['Theta1']  # Poids couche 1 -> couche 2
Theta2 = weights['Theta2']  # Poids couche 2 -> couche 3

print(f"Dimensions de Theta1 : {Theta1.shape}")  # (25, 401)
print(f"Dimensions de Theta2 : {Theta2.shape}")  # (10, 26)

# Dérouler (flatten) les paramètres en un seul vecteur 1D
nn_params = np.concatenate([Theta1.flatten(), Theta2.flatten()])
print(f"Taille totale de nn_params : {nn_params.shape[0]}")  # 10285