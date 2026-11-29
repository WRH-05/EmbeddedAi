import numpy as np
import scipy.io
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# 1. Chargement des données
# -------------------------------------------------------------
data = scipy.io.loadmat('tp3/TP3data.mat')
X = data['X']        # (5000, 400)
y = data['y']        # (5000, 1)

m, n = X.shape
size_couche_entree = 400
size_couche_cachee = 25
num_labels = 10

print(f"X shape: {X.shape}, y shape: {y.shape}")

# -------------------------------------------------------------
# 2. Fonction d'affichage traceData (100 images aléatoires)
# -------------------------------------------------------------
def traceData(X_data, nrows=10, ncols=10):
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols, nrows))
    plt.subplots_adjust(wspace=0, hspace=0)
    
    # Sélectionner 100 exemples au hasard
    rand_indices = np.random.permutation(X_data.shape[0])[:nrows * ncols]
    
    for idx, ax in enumerate(axes.flat):
        # order='F' respecte l'organisation mémoire colonne par colonne de MATLAB
        img = X_data[rand_indices[idx], :].reshape(20, 20, order='F')
        ax.imshow(img, cmap='gray')
        ax.axis('off')
    plt.show()

# Affichage d'une grille 10x10 de chiffres
traceData(X, nrows=10, ncols=10)