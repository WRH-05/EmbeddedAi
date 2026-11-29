"""
sec2_5_hidden_layer.py - Section 2.5 : Visualisation de la couche cachée
"""
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import matplotlib.pyplot as plt
from data_loader import Theta1

def run(show_plots=True):
    print("=" * 60)
    print("SECTION 2.5 : VISUALISATION DE LA COUCHE CACHÉE")
    print("=" * 60)
    
    Theta1_sans_biais = Theta1[:, 1:]
    
    # Q.1 : 1ère et 5ème unité cachée
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(Theta1_sans_biais[0, :].reshape(20, 20, order='F'), cmap='gray')
    axes[0].set_title("1ère unité cachée")
    axes[0].axis('off')
    
    axes[1].imshow(Theta1_sans_biais[4, :].reshape(20, 20, order='F'), cmap='gray')
    axes[1].set_title("5ème unité cachée")
    axes[1].axis('off')
    fig.suptitle("Section 2.5 Q.1", fontsize=12)
    if show_plots:
        plt.savefig(r"D:/Documents/TP USTHB/tp_embedded_ai/tp3/outputs/03_unites_1_et_5.png")
        plt.show()

    # Q.2 : Les 25 unités cachées (5x5)
    fig, axes = plt.subplots(5, 5, figsize=(6, 6))
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    
    for i, ax in enumerate(axes.flat):
        img = Theta1_sans_biais[i, :].reshape(20, 20, order='F')
        ax.imshow(img, cmap='gray')
        ax.axis('off')
        
    fig.suptitle("Section 2.5 Q.2 : Les 25 unités de la couche cachée", fontsize=13)
    if show_plots:
        plt.savefig(r"D:/Documents/TP USTHB/tp_embedded_ai/tp3/outputs/04_25_unites.png")
        plt.show()
    print("-> Visualisations générées avec succès.")

if __name__ == '__main__':
    run(show_plots=True)