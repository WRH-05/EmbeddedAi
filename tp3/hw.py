# -------------------------------------------------------------
# HomeWork Q.1 : Coût avec régularisation lambda = 1 et lambda = 3
# -------------------------------------------------------------
J_lambda_1 = nnCost(nn_params, 400, 25, 10, X, y, lambda_=1.0)
print(f"Coût avec régularisation (lambda = 1.0) : {J_lambda_1:.6f}")

J_lambda_3 = nnCost(nn_params, 400, 25, 10, X, y, lambda_=3.0)
print(f"Coût avec régularisation (lambda = 3.0) : {J_lambda_3:.6f}")

# -------------------------------------------------------------
# HomeWork Q.2 : Précision du modèle
# -------------------------------------------------------------
precision_hw = np.mean(predict(Theta1, Theta2, X) == y) * 100.0
print(f"Précision du modèle : {precision_hw:.2f}%")