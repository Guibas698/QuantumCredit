# Consolidação da Etapa 06

Avaliação interna reservada, com configurações fixadas na seleção.

                  model variant       AP    Brier     n
           quantum_only     raw 0.023180 0.014746 14234
           quantum_only sigmoid 0.023180 0.014724 14234
          hybrid_static     raw 0.035728 0.014655 14234
          hybrid_static sigmoid 0.035728 0.014623 14234
            rbf_control     raw 0.034945 0.014663 14234
            rbf_control sigmoid 0.034945 0.014638 14234
     polynomial_control     raw 0.034969 0.014657 14234
     polynomial_control sigmoid 0.034969 0.014629 14234
exact_classical_control     raw 0.035038 0.014658 14234
exact_classical_control sigmoid 0.035038 0.014626 14234
        no_entanglement     raw 0.035169 0.014656 14234
        no_entanglement sigmoid 0.035169 0.014626 14234
            pca_control     raw 0.035440 0.014674 14234
            pca_control sigmoid 0.035440 0.014638 14234
         qubit_ablation     raw 0.035637 0.014657 14234
         qubit_ablation sigmoid 0.035637 0.014627 14234
                  dummy     raw 0.014964 0.014761 14234
                  dummy sigmoid 0.014964 0.014741 14234
               logistic     raw 0.035183 0.014658 14234
               logistic sigmoid 0.035183 0.014628 14234
                xgboost     raw 0.032354 0.014672 14234
                xgboost sigmoid 0.032354 0.014639 14234

As diferenças observadas nesta reserva têm interpretação descritiva.