"""
sec3_homework.py - Section 3 : HomeWork (Coût régularisé)
"""
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import numpy as np
from data_loader import X, y, Theta1, Theta2, nn_params, INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE, NUM_LABELS
from sec2_4_feedforward_and_cost import nnCost
from sec2_6_prediction import predict

def run():
    print("=" * 60)
    print("SECTION 3 : HOMEWORK (RÉGULARISATION)")
    print("=" * 60)
    
    J_l1 = nnCost(nn_params, INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE, NUM_LABELS, X, y, lambda_=1.0)
    print(f"Q.1 -> Coût avec régularisation (lambda = 1.0) : {J_l1:.6f}")
    print("       (Valeur attendue : ~0.383770)")
    
    J_l3 = nnCost(nn_params, INPUT_LAYER_SIZE, HIDDEN_LAYER_SIZE, NUM_LABELS, X, y, lambda_=3.0)
    print(f"Q.1 -> Coût avec régularisation (lambda = 3.0) : {J_l3:.6f}")
    
    precision = np.mean(predict(Theta1, Theta2, X) == y) * 100.0
    print(f"Q.2 -> Précision du modèle                      : {precision:.2f}%")

if __name__ == '__main__':
    run()