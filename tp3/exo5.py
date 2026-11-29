import numpy as np
import scipy.io
import matplotlib.pyplot as plt

from tp3.exo3 import sigmoid
from tp3.exo2 import Theta1, Theta2
from tp3.load_weights import get_weights

nn_params, Theta1, Theta2 = get_weights()

# -------------------------------------------------------------
# 1. Fonction predict
# -------------------------------------------------------------
def predict(Theta1, Theta2, X):
    m = X.shape[0]
    
    # Couche 1 -> 2
    a1 = np.hstack([np.ones((m, 1)), X])
    h1 = sigmoid(a1.dot(Theta1.T))
    
    # Couche 2 -> 3
    a2 = np.hstack([np.ones((m, 1)), h1])
    h2 = sigmoid(a2.dot(Theta2.T))
    
    # np.argmax retourne de 0 à 9, on ajoute 1 pour correspondre aux labels de 1 à 10
    return (np.argmax(h2, axis=1) + 1).reshape(-1, 1)

# -------------------------------------------------------------
# Q.1 : Calcul de la précision sur l'ensemble d'apprentissage
# -------------------------------------------------------------
pred = predict(Theta1, Theta2, X)
accuracy = np.mean(pred == y) * 100.0
print(f"Q.1 -> Précision du réseau de neurones : {accuracy:.2f}%")

# -------------------------------------------------------------
# Q.2 : Test et visualisation d'un chiffre aléatoire
# -------------------------------------------------------------
idx = np.random.randint(0, X.shape[0])
X_sample = X[idx:idx+1, :]

# Label 10 = chiffre 0, d'où l'usage du modulo 10
vrai_chiffre = int(y[idx, 0] % 10)
pred_chiffre = int(predict(Theta1, Theta2, X_sample)[0, 0] % 10)

plt.figure(figsize=(2.5, 2.5))
plt.imshow(X_sample.reshape(20, 20, order='F'), cmap='gray')
plt.title(f"Vrai: {vrai_chiffre} | Prédit: {pred_chiffre}")
plt.axis('off')
plt.show()

print(f"Prédiction : {pred_chiffre} (Label réel : {vrai_chiffre})")