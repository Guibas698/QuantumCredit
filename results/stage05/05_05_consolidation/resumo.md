# Etapa 05 — Baselines em TRAIN

- dummy: 1/1 configurações válidas na busca. Selecionada: {"strategy": "prior"}.
- logistic: 44/48 configurações válidas na busca. Selecionada: {"C": 1, "class_weight": null, "l1_ratio": 0}.
- xgboost: 160/160 configurações válidas na busca. Selecionada: {"colsample_bytree": 0.7, "gamma": 0, "learning_rate": 0.1, "max_depth": 2, "min_child_weight": 15, "n_estimators": 150, "reg_alpha": 1, "reg_lambda": 5, "scale_pos_weight": 1, "subsample": 0.7}.

A tabela compara os baselines já selecionados na avaliação interna reservada.
   model            variant       AP    Brier     n
   dummy     assessment_raw 0.014964 0.014761 14234
   dummy assessment_sigmoid 0.014964 0.014741 14234
logistic     assessment_raw 0.035183 0.014658 14234
logistic assessment_sigmoid 0.035183 0.014628 14234
 xgboost     assessment_raw 0.032354 0.014672 14234
 xgboost assessment_sigmoid 0.032354 0.014639 14234

Sensibilidade por tamanho e semente na seleção de Q4.
   model scale  runs  AP_mean    AP_sd  Brier_mean     Brier_sd
   dummy  full     1 0.014304      NaN    0.014114          NaN
   dummy 25000     5 0.014304 0.000000    0.014108 5.055580e-06
   dummy 50000     5 0.014304 0.000000    0.014111 2.764899e-06
logistic  full     1 0.035718      NaN    0.014015          NaN
logistic 25000     5 0.033191 0.001420    0.014025 2.275762e-05
logistic 50000     5 0.034367 0.000430    0.014020 6.872502e-06
 xgboost  full     5 0.034459 0.000245    0.014003 6.490669e-07
 xgboost 25000     5 0.030863 0.001584    0.014035 1.844698e-05
 xgboost 50000     5 0.032138 0.001650    0.014020 1.295330e-05

Os desvios resumem variação entre execuções. As sementes não são réplicas populacionais independentes. A calibração foi fixada antes da avaliação.
- dummy: diferença de Brier após a sigmoide -1.98552e-05.
- logistic: diferença de Brier após a sigmoide -2.9523e-05.
- xgboost: diferença de Brier após a sigmoide -3.29394e-05.