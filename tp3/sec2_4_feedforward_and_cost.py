"""
sec2_4_feedforward_and_cost.py - Section 2.4 : Propagation avant et Coût
"""
import numpy as np
import matplotlib.pyplot as plt
from data_loader import X, y, Theta1, Theta2, nn_params, INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE, NUM_LABELS

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def nnCost(params, input_layer_size, hidden_layer_size, num_labels, X_mat, y_vec, lambda_=0.0):
    m = X_mat.shape[0]
    
    # 1. Extraction et redimensionnement de Theta1 et Theta2
    cutoff = hidden_layer_size * (input_layer_size + 1)
    T1 = params[:cutoff].reshape(hidden_layer_size, input_layer_size + 1)
    T2 = params[cutoff:].reshape(num_labels, hidden_layer_size + 1)
    
    # 2. Recodage One-Hot de y (labels 1 à 10)
    y_matrix = (y_vec.reshape(-1, 1) == np.arange(1, num_labels + 1)).astype(float)
    
    # 3. Propagation Avant (Feedforward)
    a1 = np.hstack([np.ones((m, 1)), X_mat])     # (m, 401)
    z2 = a1.dot(T1.T)                             # (m, 25)
    a2 = sigmoid(z2)                              # (m, 25)
    
    a2 = np.hstack([np.ones((m, 1)), a2])         # (m, 26)
    z3 = a2.dot(T2.T)                             # (m, 10)
    a3 = sigmoid(z3)                              # (m, 10)
    h = a3
    
    # 4. Coût non-régularisé
    J = -(1.0 / m) * np.sum(y_matrix * np.log(h) + (1.0 - y_matrix) * np.log(1.0 - h))
    
    # 5. Terme de régularisation (on exclut la colonne 0 correspondant au biais)
    reg = (lambda_ / (2.0 * m)) * (np.sum(np.square(T1[:, 1:])) + np.sum(np.square(T2[:, 1:])))
    
    return J + reg

def run(show_plots=True):
    print("=" * 60)
    print("SECTION 2.4 : PROPAGATION AVANT ET FONCTION DE COÛT")
    print("=" * 60)
    
    # Tracé de la sigmoïde (Q.1)
    if show_plots:
        x_vals = np.linspace(-10, 10, 200)
        plt.figure(figsize=(6, 3))
        plt.plot(x_vals, sigmoid(x_vals), 'b-', linewidth=2)
        plt.title("Section 2.4 Q.1 : Fonction Sigmoïde sur [-10, 10]")
        plt.xlabel("x")
        plt.ylabel("sigmoid(x)")
        plt.grid(True)
        plt.show()

    # Q.2 : Coût initial avec les poids fournis (lambda = 0)
    J_init = nnCost(nn_params, INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE, NUM_LABELS, X, y, lambda_=0.0)
    print(f"Q.2 -> Coût avec paramètres initiaux (lambda = 0) : {J_init:.6f}")
    print("       (Valeur attendue : ~0.287629)")

    # Q.3 : Coût avec tous les paramètres à 1 et à 0
    params_ones = np.ones_like(nn_params)
    J_ones = nnCost(params_ones, INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE, NUM_LABELS, X, y, lambda_=0.0)
    print(f"Q.3 -> Coût avec tous les poids = 1              : {J_ones:.6f}")

    params_zeros = np.zeros_like(nn_params)
    J_zeros = nnCost(params_zeros, INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE, NUM_LABELS, X, y, lambda_=0.0)
    print(f"Q.3 -> Coût avec tous les poids = 0              : {J_zeros:.6f}")
    print("       (Valeur théorique exacte : 10 * ln(2) ~= 6.931472)")

if __name__ == '__main__':
    run(show_plots=True)