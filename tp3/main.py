"""
main.py - Exécuteur principal du TP
"""
import os
import sys
import os

os.makedirs(r"D:\Documents\TP USTHB\tp_embedded_ai\tp3\outputs", exist_ok=True)
# 1. Ajout du dossier courant (tp3) et de son parent à sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)

for path in [CURRENT_DIR, PARENT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

# 2. Imports directs des modules de sections
import sec2_1_and_2_2_display_data
import sec2_3_model_representation
import sec2_4_feedforward_and_cost
import sec2_5_hidden_layer
import sec2_6_prediction
import sec3_homework

def main():
    print("\n" + "#" * 65)
    print("    LANCEMENT COMPLET DU TP N°3 : RÉSEAU DE NEURONES")
    print("#" * 65 + "\n")
    
    SHOW_PLOTS = True
    
    sec2_1_and_2_2_display_data.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    sec2_3_model_representation.run()
    print("\n")
    
    sec2_4_feedforward_and_cost.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    sec2_5_hidden_layer.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    sec2_6_prediction.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    sec3_homework.run()
    print("\n" + "#" * 65)
    print("    FIN DE L'EXÉCUTION DU TP AVEC SUCCÈS")
    print("#" * 65 + "\n")

if __name__ == '__main__':
    main()