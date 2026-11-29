"""
sec2_1_and_2_2_display_data.py - Section 2.1 & 2.2 : Affichage des données
"""
import numpy as np
import matplotlib.pyplot as plt
from data_loader import X, y

def traceData(X_subset, nrows=10, ncols=10, show=True):
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols, nrows))
    plt.subplots_adjust(wspace=0, hspace=0)
    
    indices = np.random.permutation(X_subset.shape[0])[:nrows * ncols]
    
    for idx, ax in enumerate(axes.flat):
        # order='F' pour correspondre à l'encodage colonne de MATLAB
        img = X_subset[indices[idx], :].reshape(20, 20, order='F')
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        
    fig.suptitle("Section 2.2 : 100 exemples aléatoires de chiffres", fontsize=14, y=0.92)
    if show:
        plt.show()

def run(show_plots=True):
    print("=" * 60)
    print("SECTION 2.1 & 2.2 : JEU DE DONNÉES ET AFFICHAGE")
    print("=" * 60)
    print(f"-> Taille de la matrice X : {X.shape} (5000 exemples de 400 pixels)")
    print(f"-> Taille du vecteur y    : {y.shape} (5000 étiquettes de 1 à 10)")
    traceData(X, nrows=10, ncols=10, show=show_plots)

if __name__ == '__main__':
    run(show_plots=True)