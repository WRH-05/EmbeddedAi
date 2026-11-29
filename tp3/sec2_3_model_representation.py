"""
sec2_3_model_representation.py - Section 2.3 : Dimensions du modèle
"""
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from data_loader import Theta1, Theta2, nn_params

def run():
    print("=" * 60)
    print("SECTION 2.3 : REPRÉSENTATION DU MODÈLE ET POIDS")
    print("=" * 60)
    print(f"Dimensions de Theta1       : {Theta1.shape} -> (25 neurones cachés, 400 entrées + 1 biais)")
    print(f"Dimensions de Theta2       : {Theta2.shape} -> (10 neurones de sortie, 25 entrées + 1 biais)")
    print(f"Taille totale de nn_params : {nn_params.shape[0]} valeurs")
    print("\nSchéma du réseau :")
    print("  Couche d'entrée  : 400 neurones (+1 biais)")
    print("  Couche cachée    : 25 neurones (+1 biais)")
    print("  Couche de sortie : 10 neurones (classes 1 à 10)")

if __name__ == '__main__':
    run()