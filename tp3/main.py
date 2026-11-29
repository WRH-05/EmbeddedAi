"""
main.py - Exécuteur principal du TP
Lance toutes les sections séquentiellement.
"""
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
    
    # true pour afficher les graphiques matplotlib au fur et à mesure
    SHOW_PLOTS = True
    
    # Section 2.1 & 2.2
    sec2_1_and_2_2_display_data.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    # Section 2.3
    sec2_3_model_representation.run()
    print("\n")
    
    # Section 2.4
    sec2_4_feedforward_and_cost.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    # Section 2.5
    sec2_5_hidden_layer.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    # Section 2.6
    sec2_6_prediction.run(show_plots=SHOW_PLOTS)
    print("\n")
    
    # Section 3
    sec3_homework.run()
    print("\n" + "#" * 65)
    print("    FIN DE L'EXÉCUTION DU TP")
    print("#" * 65 + "\n")

if __name__ == '__main__':
    main()