"""
data_loader.py - Module de chargement robuste avec auto-détection des fichiers
"""
import sys
import os
import scipy.io
import numpy as np

# 1. Gestion des chemins dans sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)

for path in [CURRENT_DIR, PARENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

# 2. Fonction de recherche intelligente de fichiers
def find_file(candidate_names, search_dirs):
    for directory in search_dirs:
        if not os.path.isdir(directory):
            continue
        # Recherche exacte
        for name in candidate_names:
            full_path = os.path.join(directory, name)
            if os.path.isfile(full_path):
                return full_path
        # Recherche insensible à la casse (ex: tp3data.mat vs TP3DATA.mat)
        for f in os.listdir(directory):
            for name in candidate_names:
                if f.lower() == name.lower():
                    return os.path.join(directory, f)
    return None

search_locations = [CURRENT_DIR, PARENT_DIR, os.getcwd()]

DATA_CANDIDATES = ['TP3data1.mat', 'TP3data.mat', 'tp3data1.mat', 'tp3data.mat', 'data.mat']
WEIGHTS_CANDIDATES = ['TP3poids.mat', 'tp3poids.mat', 'poids.mat', 'weights.mat']

data_file_path = find_file(DATA_CANDIDATES, search_locations)
weights_file_path = find_file(WEIGHTS_CANDIDATES, search_locations)

# 3. Diagnostic détaillé si un fichier manque encore
if not data_file_path:
    print("\n" + "!" * 70)
    print("ERREUR : Impossible de trouver le fichier de données (.mat) !")
    print(f"Fichiers actuellement présents dans '{CURRENT_DIR}' :")
    print(" ->", os.listdir(CURRENT_DIR))
    if os.path.exists(PARENT_DIR):
        print(f"Fichiers dans le dossier parent '{PARENT_DIR}' :")
        print(" ->", os.listdir(PARENT_DIR))
    print("!" * 70 + "\n")
    raise FileNotFoundError("Fichier de données introuvable. Vérifiez où est placé TP3data.mat / TP3data1.mat.")

if not weights_file_path:
    raise FileNotFoundError("Fichier des poids introuvable. Vérifiez où est placé TP3poids.mat.")

print(f"[OK] Fichier de données trouvé : {data_file_path}")
print(f"[OK] Fichier des poids trouvé   : {weights_file_path}")

# 4. Chargement des données
data = scipy.io.loadmat(data_file_path)
x_key = 'X' if 'X' in data else 'x'
y_key = 'y' if 'y' in data else 'Y'
X = data[x_key]        # (5000, 400)
y = data[y_key]        # (5000, 1)

# 5. Chargement des poids
weights = scipy.io.loadmat(weights_file_path)
t1_key = 'Theta1' if 'Theta1' in weights else 'theta1'
t2_key = 'Theta2' if 'Theta2' in weights else 'theta2'
Theta1 = weights[t1_key]  # (25, 401)
Theta2 = weights[t2_key]  # (10, 26)

# 6. Constantes et déroulage de paramètres
nn_params = np.concatenate([Theta1.flatten(), Theta2.flatten()])
INPUT_LAYER_SIZE = 400
HIDDEN_LAYER_SIZE = 25
NUM_LABELS = 10
M = X.shape[0]