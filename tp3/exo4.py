import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from load_weights import get_weights
from tp3.exo2 import Theta1

# Exclusion de la colonne de biais (première colonne)
Theta1_no_bias = Theta1[:, 1:]  # (25, 400)

# -------------------------------------------------------------
# Q.1 : Visualisation de la 1ère et de la 5ème unité cachée
# -------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(6, 3))

axes[0].imshow(Theta1_no_bias[0, :].reshape(20, 20, order='F'), cmap='gray')
axes[0].set_title("1ère unité cachée")
axes[0].axis('off')

axes[1].imshow(Theta1_no_bias[4, :].reshape(20, 20, order='F'), cmap='gray')
axes[1].set_title("5ème unité cachée")
axes[1].axis('off')
plt.show()

# -------------------------------------------------------------
# Q.2 : Visualisation de l'ensemble des 25 unités cachées (5x5)
# -------------------------------------------------------------
fig, axes = plt.subplots(5, 5, figsize=(6, 6))
plt.subplots_adjust(wspace=0.1, hspace=0.1)

for i, ax in enumerate(axes.flat):
    img = Theta1_no_bias[i, :].reshape(20, 20, order='F')
    ax.imshow(img, cmap='gray')
    ax.axis('off')

plt.suptitle("Représentations des 25 unités de la couche cachée", fontsize=12)
plt.show()