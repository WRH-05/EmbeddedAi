"""
sec2_6_prediction.py - Section 2.6 : Prédiction et Précision
"""
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import numpy as np
import matplotlib.pyplot as plt
from data_loader import X, y, Theta1, Theta2
from sec2_4_feedforward_and_cost import sigmoid

def predict(T1, T2, X_mat):
    m = X_mat.shape[0]
    a1 = np.hstack([np.ones((m, 1)), X_mat])
    h1 = sigmoid(a1.dot(T1.T))
    a2 = np.hstack([np.ones((m, 1)), h1])
    h2 = sigmoid(a2.dot(T2.T))
    return (np.argmax(h2, axis=1) + 1).reshape(-1, 1)

def run(show_plots=True):
    print("=" * 60)
    print("SECTION 2.6 : PRÉDICTION ET PRÉCISION")
    print("=" * 60)
    
    predictions = predict(Theta1, Theta2, X)
    precision = np.mean(predictions == y) * 100.0
    print(f"Q.1 -> Précision sur l'ensemble d'apprentissage : {precision:.2f}%")
    print("       (Valeur attendue : ~97.52%)")
    
    idx = np.random.randint(0, X.shape[0])
    X_single = X[idx:idx+1, :]
    
    vrai_chiffre = int(y[idx, 0] % 10)
    pred_chiffre = int(predict(Theta1, Theta2, X_single)[0, 0] % 10)
    
    print(f"Q.2 -> Exemple aléatoire index {idx} :")
    print(f"       Prédiction du réseau : {pred_chiffre} | Vrai chiffre : {vrai_chiffre}")
    
    if show_plots:
        plt.figure(figsize=(2.5, 2.5))
        plt.imshow(X_single.reshape(20, 20, order='F'), cmap='gray')
        plt.title(f"Prédit : {pred_chiffre} (Vrai : {vrai_chiffre})")
        plt.axis('off')
        plt.savefig(r"D:/Documents/TP USTHB/tp_embedded_ai/tp3/outputs/05_prediction.png")
        plt.show()

if __name__ == '__main__':
    run(show_plots=True)