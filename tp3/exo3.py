import numpy as np
import scipy.io
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# 1. Fonction Sigmoïde
# -------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# Q.1 : Tracer sigmoid(x) pour x in [-10, 10]
x_vals = np.linspace(-10, 10, 200)
plt.figure(figsize=(6, 3.5))
plt.plot(x_vals, sigmoid(x_vals), 'b-', linewidth=2)
plt.title("Fonction Sigmoïde sur [-10, 10]")
plt.xlabel("x")
plt.ylabel("sigmoid(x)")
plt.grid(True)
plt.show()

# -------------------------------------------------------------
# 2. Fonction de Coût nnCost
# -------------------------------------------------------------
def nnCost(nn_params, size_couche_entree, size_couche_cachee, num_labels, X, y, lambda_=0.0):
    m = X.shape[0]
    
    # Reconstitution des matrices Theta1 et Theta2
    idx_sep = size_couche_cachee * (size_couche_entree + 1)
    Theta1 = nn_params[:idx_sep].reshape(size_couche_cachee, size_couche_entree + 1)
    Theta2 = nn_params[idx_sep:].reshape(num_labels, size_couche_cachee + 1)
    
    # Encodage binaire (One-Hot) de y : labels de 1 à 10
    y_matrix = (y.reshape(-1, 1) == np.arange(1, num_labels + 1)).astype(float)
    
    # Propagation Avant (Forward Propagation)
    a1 = np.hstack([np.ones((m, 1)), X])             # (m, 401)
    z2 = a1.dot(Theta1.T)                             # (m, 25)
    a2 = sigmoid(z2)                                  # (m, 25)
    a2 = np.hstack([np.ones((m, 1)), a2])             # (m, 26)
    z3 = a2.dot(Theta2.T)                             # (m, 10)
    a3 = sigmoid(z3)                                  # (m, 10)
    h = a3
    
    # Coût sans régularisation
    J = -(1.0 / m) * np.sum(y_matrix * np.log(h) + (1.0 - y_matrix) * np.log(1.0 - h))
    
    # Terme de régularisation (on ignore la colonne 0 correspondant au biais)
    reg = (lambda_ / (2.0 * m)) * (np.sum(np.square(Theta1[:, 1:])) + np.sum(np.square(Theta2[:, 1:])))
    
    return J + reg

# -------------------------------------------------------------
# 3. Tests des Coûts (Q.2 et Q.3)
# -------------------------------------------------------------
# Q.2 : Coût avec les paramètres initiaux (lambda = 0)
J = nnCost(nn_params, 400, 25, 10, X, y, lambda_=0.0)
print(f"Q.2 -> Coût aux paramètres initiaux (lambda=0) : {J:.6f}")

# Q.3a : Coût si tous les poids = 1
params_ones = np.ones_like(nn_params)
J_ones = nnCost(params_ones, 400, 25, 10, X, y, lambda_=0.0)
print(f"Q.3 -> Coût si (Theta1, Theta2) = tous des 1   : {J_ones:.6f}")

# Q.3b : Coût si tous les poids = 0
params_zeros = np.zeros_like(nn_params)
J_zeros = nnCost(params_zeros, 400, 25, 10, X, y, lambda_=0.0)
print(f"Q.3 -> Coût si (Theta1, Theta2) = tous des 0   : {J_zeros:.6f}")