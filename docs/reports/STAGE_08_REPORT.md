# QuantumCredit — Relatório Científico Consolidado da Etapa 08 (`STAGE_08_REPORT.md`)

- **Estado Global da Consolidação:** `COMPLETE`
- **Manifesto Congelado (`SHA-256`):** `c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f`
- **Protocolo e Emenda:** `v1.1` + Emenda Estatística `v1.2` (duas famílias Holm de 16 testes a `α = 0,025`; margens `δ_AP = 0.0021637807535738363`, `δ_Brier = 0.0000108321018820131`)

## 0. Estado Operacional e Lacunas Identificadas

```text
Nenhuma lacuna: todos os 11 pacotes anteriores estão COMPLETE.
```

## 1. Respostas Objetivas às Perguntas de Pesquisa

- **RQ1_informacao_preditiva_quantica:** Em OOT 2018Q2-Q4 (desenho controlado v1.2), M3 vs M1 classificou-se como 'superioridade_com_nao_inferioridade' (sucesso=True) e M4 vs M2 como 'superioridade_com_nao_inferioridade' (sucesso=True). Especificidade conjunta frente a RBF (C6='nao_inferioridade_em_ambas'), polinomial (C7='nao_inferioridade_em_ambas') e sem emaranhamento (C8='superioridade_com_nao_inferioridade'): não atendida.
- **RQ2_degradacao_temporal:** Comparando métricas normalizadas pela prevalência (AP/prevalência e Brier Skill Score) entre OOS 2016, OOT 2018Q2-Q4 e OOU 2019Q1-Q4, o BSS relativo à climatologia da própria coorte torna-se negativo em OOU 2019Q2-Q4. Nesses trimestres, o modelo apresenta erro quadrático médio superior ao da previsão constante pela prevalência da coorte. A comparação temporal da AP considera a prevalência de cada coorte.
- **RQ3_adaptacao_reduz_degradacao:** Na coorte confirmatória OOT 2018Q2-Q4, a adaptação causal suavizada E2 obteve C1 (M2 vs M1) = 'superioridade_com_nao_inferioridade' (sucesso=True) e C2 (M4 vs M3) = 'superioridade_com_nao_inferioridade' (sucesso=True).
- **RQ4_interacao_adaptacao_quantica:** O contraste de interação fatorial C5 = (M4 - M3) - (M2 - M1) classificou-se como 'inferioridade' (ΔAP orientado = 0.000198, p_Holm = 0.2079; ΔBrier orientado = -0.00001116, p_Holm = 0.0080).
- **RQ5_custo_computacional:** Soma dos tempos de parede dos pacotes modulares no Google Colab: 51355.55 s; pico máximo de memória RSS: 1720.3 MiB, com extração analítica statevector em CPU para 6 qubits (64 amplitudes) sem recalcular circuitos durante as 2.000 réplicas de bootstrap.

## 2. Inferência Confirmatória Principal (`F1` · `OOT 2018Q2–Q4` · Desenho `controlled_` · Probabilidades Originais)

```text
                                   contraste           metrica  estimativa_orientada  ic95_inf  ic95_sup  margem_v1_2  p_bruto_superioridade  p_holm_superioridade  rejeita_H0_superioridade  p_bruto_nao_inferioridade  p_holm_nao_inferioridade  rejeita_H0_nao_inferioridade                  categoria_conjunta  sucesso_confirmatorio
              C1_adaptacao_classica_M2_vs_M1 average_precision              0.000113  0.000019  0.000183     0.002164               0.013993              0.125937                     False                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
              C1_adaptacao_classica_M2_vs_M1       brier_score              0.000045  0.000043  0.000047     0.000011               0.000500              0.007996                      True                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
               C2_adaptacao_hibrida_M4_vs_M3 average_precision              0.000311  0.000101  0.000508     0.002164               0.005997              0.059970                     False                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
               C2_adaptacao_hibrida_M4_vs_M3       brier_score              0.000034  0.000032  0.000036     0.000011               0.000500              0.007996                      True                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
          C3_representacao_estatica_M3_vs_M1 average_precision             -0.000201 -0.000447  0.000036     0.002164               0.107946              0.647676                     False                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
          C3_representacao_estatica_M3_vs_M1       brier_score              0.000015  0.000013  0.000018     0.000011               0.000500              0.007996                      True                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
        C4_representacao_adaptativa_M4_vs_M2 average_precision             -0.000004 -0.000248  0.000238     0.002164               0.977511              1.000000                     False                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
        C4_representacao_adaptativa_M4_vs_M2       brier_score              0.000004  0.000002  0.000006     0.000011               0.000500              0.007996                      True                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
                C5_interacao_(M4-M3)-(M2-M1) average_precision              0.000198  0.000025  0.000374     0.002164               0.025987              0.207896                     False                   0.000500                  0.007996                          True                       inferioridade                  False
                C5_interacao_(M4-M3)-(M2-M1)       brier_score             -0.000011 -0.000013 -0.000010     0.000011               0.000500              0.007996                      True                   0.653673                  0.653673                         False                       inferioridade                  False
             C6_especificidade_M4_vs_R4a_RBF average_precision             -0.000032 -0.000387  0.000267     0.002164               0.840080              1.000000                     False                   0.000500                  0.007996                          True          nao_inferioridade_em_ambas                  False
             C6_especificidade_M4_vs_R4a_RBF       brier_score             -0.000001 -0.000004  0.000001     0.000011               0.249375              1.000000                     False                   0.000500                  0.007996                          True          nao_inferioridade_em_ambas                  False
            C7_especificidade_M4_vs_R5a_Poly average_precision             -0.000005 -0.000352  0.000354     0.002164               0.978511              1.000000                     False                   0.000500                  0.007996                          True          nao_inferioridade_em_ambas                  False
            C7_especificidade_M4_vs_R5a_Poly       brier_score              0.000001 -0.000002  0.000004     0.000011               0.448776              1.000000                     False                   0.000500                  0.007996                          True          nao_inferioridade_em_ambas                  False
C8_especificidade_M4_vs_R7a_SemEmaranhamento average_precision              0.000327 -0.000005  0.000609     0.002164               0.038981              0.272864                     False                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
C8_especificidade_M4_vs_R7a_SemEmaranhamento       brier_score              0.000005  0.000002  0.000007     0.000011               0.000500              0.007996                      True                   0.000500                  0.007996                          True superioridade_com_nao_inferioridade                   True
```

## 3. Desempenho na Coorte Confirmatória `OOT 2018Q2–Q4` (`full`, Semente `202603`, `raw`)

```text
         model       AP  roc_auc    Brier  log_loss  ap_lift_over_prevalence  f1_at_train_threshold
 controlled_M1 0.033472 0.708986 0.013538  0.070097                 2.427639               0.065917
 controlled_M3 0.033270 0.708511 0.013523  0.069874                 2.413025               0.063479
 controlled_R2 0.028377 0.676683 0.013561  0.071143                 2.058116               0.050794
controlled_R3s 0.013947 0.520139 0.013604  0.072974                 1.011583               0.016085
controlled_R4s 0.033372 0.706281 0.013518  0.069780                 2.420393               0.062813
controlled_R5s 0.033354 0.707801 0.013535  0.069948                 2.419118               0.065903
controlled_R6s 0.032880 0.705912 0.013524  0.069955                 2.384703               0.063046
controlled_R7s 0.032740 0.706205 0.013536  0.070037                 2.374552               0.059784
            M1 0.033470 0.708943 0.013541  0.070127                 2.427519               0.065764
            M3 0.033465 0.708899 0.013523  0.069912                 2.427126               0.061240
            R0 0.013788 0.500000 0.013603  0.072969                 1.000000               0.027200
           R1s 0.032280 0.703071 0.013500  0.069458                 2.341229               0.067407
            R2 0.028373 0.676660 0.013562  0.071148                 2.057814               0.050800
           R3s 0.014054 0.522353 0.013601  0.072882                 1.019289               0.019333
           R4s 0.033470 0.709710 0.013500  0.069694                 2.427535               0.059655
           R5s 0.033354 0.707801 0.013535  0.069948                 2.419118               0.065903
           R6s 0.032908 0.706050 0.013526  0.069972                 2.386741               0.062249
           R7s 0.032947 0.706375 0.013534  0.070076                 2.389620               0.061627
         M3_4q 0.033447 0.708913 0.013529  0.070020                 2.425833               0.061519
   M1_enriched 0.033345 0.708468 0.013532  0.069954                 2.418479               0.066064
 controlled_M2 0.033585 0.709854 0.013493  0.069254                 2.435838               0.069291
 controlled_M4 0.033581 0.709870 0.013489  0.069181                 2.435580               0.068089
controlled_R4a 0.033613 0.708220 0.013488  0.069165                 2.437884               0.067775
controlled_R5a 0.033586 0.709569 0.013490  0.069153                 2.435913               0.070432
controlled_R7a 0.033254 0.709174 0.013494  0.069235                 2.411829               0.065482
controlled_R6a 0.033048 0.707421 0.013494  0.069304                 2.396903               0.066769
controlled_R3a 0.014524 0.533580 0.013602  0.072888                 1.053398               0.021345
            M2 0.033630 0.710220 0.013482  0.069000                 2.439125               0.070330
            M4 0.033641 0.709834 0.013490  0.069223                 2.439932               0.066088
           R1a 0.032713 0.706676 0.013481  0.068994                 2.372641               0.069332
           R3a 0.014148 0.524478 0.013601  0.072874                 1.026138               0.021483
           R4a 0.033771 0.710189 0.013476  0.068969                 2.449375               0.070857
           R5a 0.033718 0.710439 0.013479  0.068923                 2.445541               0.071914
           R6a 0.033215 0.708705 0.013483  0.069040                 2.409036               0.068094
           R7a 0.033503 0.710000 0.013481  0.069008                 2.429888               0.068307
         M2_E0 0.033472 0.708986 0.013538  0.070097                 2.427639               0.065917
         M2_E1 0.033470 0.710708 0.013476  0.068855                 2.427509               0.070657
         M2_E3 0.033563 0.709795 0.013491  0.069212                 2.434251               0.069963
         M4_E0 0.033270 0.708511 0.013523  0.069874                 2.413025               0.063479
         M4_E1 0.033555 0.711260 0.013475  0.068830                 2.433668               0.072866
         M4_E3 0.033610 0.709882 0.013487  0.069135                 2.437708               0.068129
         M4lin 0.033405 0.709453 0.013489  0.069187                 2.422820               0.068677
         M4ang 0.033467 0.708952 0.013525  0.069884                 2.427303               0.063121
```

## 4. Família Exploratória Homologada da Etapa 07.5 e Controles do `q4_lock.json` (Separada de `F1`)

```text
                     model       AP  roc_auc    Brier  log_loss
        explore_04_classic 0.033677 0.708588 0.013479  0.068991
       explore_05_original 0.032229 0.704246 0.013493  0.069380
         explore_06_hybrid 0.031819 0.701371 0.013501  0.069563
         explore_07_hybrid 0.032407 0.704387 0.013490  0.069425
         explore_04_hybrid 0.033574 0.707790 0.013481  0.069030
           explore_04_trig 0.033689 0.708342 0.013476  0.068914
explore_05_matched_derived 0.032576 0.704525 0.013496  0.069544
 explore_05_matched_hybrid 0.032602 0.704133 0.013495  0.069545
   explore_05_matched_trig 0.032389 0.704291 0.013494  0.069460
        explore_06_classic 0.030422 0.695996 0.013536  0.069742
 explore_06_matched_hybrid 0.031192 0.697703 0.013506  0.069599
explore_06_classic_same_hp 0.031480 0.701755 0.013512  0.069634
        explore_07_classic 0.032104 0.703362 0.013493  0.069504
 explore_07_matched_hybrid 0.032402 0.705179 0.013490  0.069444
explore_07_classic_same_hp 0.032252 0.702986 0.013492  0.069468
```

## 5. Sensibilidade Complementar a Ruído Quântico Kraus e Shots Finitos (Escala Reduzida)

```text
       coorte  qubits             canal  nivel_ruido  shots  pureza_media_tr_rho2  variancia_media_observaveis  desvio_medio_observaveis_l2_vs_ideal  AP_hibrido  Brier_hibrido  AP_classico_M2_mesma_amostra  Brier_classico_M2_mesma_amostra  delta_AP_hibrido_menos_M2  melhoria_Brier_hibrido_vs_M2
OOT_2018Q2_Q4       4         noiseless        0.000      0              1.000000                     0.089048                              0.000000    0.042677       0.015269                      0.052813                         0.015174                  -0.010136                     -0.000094
OOT_2018Q2_Q4       4      depolarizing        0.005      0              0.838709                     0.077662                              0.054424    0.043939       0.015254                      0.052813                         0.015174                  -0.008873                     -0.000079
OOT_2018Q2_Q4       4      depolarizing        0.010      0              0.705839                     0.067820                              0.104907    0.045181       0.015241                      0.052813                         0.015174                  -0.007632                     -0.000067
OOT_2018Q2_Q4       4      depolarizing        0.030      0              0.369571                     0.039937                              0.273142    0.048699       0.015208                      0.052813                         0.015174                  -0.004114                     -0.000034
OOT_2018Q2_Q4       4      depolarizing        0.050      0              0.212055                     0.023957                              0.398648    0.050812       0.015190                      0.052813                         0.015174                  -0.002001                     -0.000016
OOT_2018Q2_Q4       4     phase_damping        0.005      0              0.946394                     0.087104                              0.011224    0.043214       0.015264                      0.052813                         0.015174                  -0.009599                     -0.000089
OOT_2018Q2_Q4       4     phase_damping        0.010      0              0.896226                     0.085233                              0.022257    0.043631       0.015259                      0.052813                         0.015174                  -0.009182                     -0.000085
OOT_2018Q2_Q4       4     phase_damping        0.030      0              0.725612                     0.078430                              0.064539    0.044898       0.015242                      0.052813                         0.015174                  -0.007915                     -0.000068
OOT_2018Q2_Q4       4     phase_damping        0.050      0              0.594289                     0.072600                              0.103988    0.046551       0.015228                      0.052813                         0.015174                  -0.006262                     -0.000054
OOT_2018Q2_Q4       4 amplitude_damping        0.005      0              0.890345                     0.079520                              0.048666    0.043615       0.015262                      0.052813                         0.015174                  -0.009198                     -0.000088
OOT_2018Q2_Q4       4 amplitude_damping        0.010      0              0.795559                     0.071195                              0.094631    0.044069       0.015256                      0.052813                         0.015174                  -0.008744                     -0.000082
OOT_2018Q2_Q4       4 amplitude_damping        0.030      0              0.527683                     0.046994                              0.255577    0.046629       0.015245                      0.052813                         0.015174                  -0.006184                     -0.000070
OOT_2018Q2_Q4       4 amplitude_damping        0.050      0              0.376041                     0.032478                              0.387906    0.047976       0.015243                      0.052813                         0.015174                  -0.004836                     -0.000069
OOT_2018Q2_Q4       4      finite_shots        0.000    256              1.000000                     0.092758                              0.148190    0.043368       0.015267                      0.052813                         0.015174                  -0.009444                     -0.000092
OOT_2018Q2_Q4       4      finite_shots        0.000   1024              1.000000                     0.089722                              0.074630    0.042929       0.015271                      0.052813                         0.015174                  -0.009884                     -0.000097
OOT_2018Q2_Q4       4      finite_shots        0.000   4096              1.000000                     0.089161                              0.037252    0.042668       0.015271                      0.052813                         0.015174                  -0.010144                     -0.000096
OOU_2019Q1_Q4       4         noiseless        0.000      0              1.000000                     0.085099                              0.000000    0.061173       0.048526                      0.063898                         0.048441                  -0.002725                     -0.000085
OOU_2019Q1_Q4       4      depolarizing        0.005      0              0.839483                     0.073750                              0.054413    0.061684       0.048518                      0.063898                         0.048441                  -0.002214                     -0.000077
OOU_2019Q1_Q4       4      depolarizing        0.010      0              0.707142                     0.063992                              0.104929    0.061395       0.048511                      0.063898                         0.048441                  -0.002502                     -0.000070
OOU_2019Q1_Q4       4      depolarizing        0.030      0              0.371567                     0.036722                              0.273611    0.062704       0.048488                      0.063898                         0.048441                  -0.001194                     -0.000047
OOU_2019Q1_Q4       4      depolarizing        0.050      0              0.213798                     0.021478                              0.399866    0.062894       0.048470                      0.063898                         0.048441                  -0.001004                     -0.000029
OOU_2019Q1_Q4       4     phase_damping        0.005      0              0.945766                     0.082829                              0.011821    0.061353       0.048524                      0.063898                         0.048441                  -0.002545                     -0.000083
OOU_2019Q1_Q4       4     phase_damping        0.010      0              0.895040                     0.080651                              0.023438    0.060659       0.048522                      0.063898                         0.048441                  -0.003239                     -0.000081
OOU_2019Q1_Q4       4     phase_damping        0.030      0              0.722762                     0.072795                              0.067931    0.060853       0.048515                      0.063898                         0.048441                  -0.003045                     -0.000074
OOU_2019Q1_Q4       4     phase_damping        0.050      0              0.590459                     0.066156                              0.109409    0.061248       0.048509                      0.063898                         0.048441                  -0.002650                     -0.000068
OOU_2019Q1_Q4       4 amplitude_damping        0.005      0              0.896545                     0.077191                              0.047079    0.061745       0.048510                      0.063898                         0.048441                  -0.002153                     -0.000069
OOU_2019Q1_Q4       4 amplitude_damping        0.010      0              0.806461                     0.070205                              0.091988    0.062288       0.048494                      0.063898                         0.048441                  -0.001609                     -0.000053
OOU_2019Q1_Q4       4 amplitude_damping        0.030      0              0.547627                     0.049383                              0.252984    0.063037       0.048438                      0.063898                         0.048441                  -0.000861                      0.000003
OOU_2019Q1_Q4       4 amplitude_damping        0.050      0              0.397104                     0.036394                              0.390290    0.064021       0.048388                      0.063898                         0.048441                   0.000123                      0.000053
OOU_2019Q1_Q4       4      finite_shots        0.000    256              1.000000                     0.089071                              0.147974    0.060573       0.048538                      0.063898                         0.048441                  -0.003324                     -0.000097
```

## 6. Custos Computacionais e Assinaturas `SHA-256` dos Pacotes Importados

```text
                           task                                           archive   status                                                           sha256  wall_seconds  peak_rss_mib
           08_01_final_training            QuantumCredit_08_01_final_training.zip COMPLETE 681c881595b305021b244e9de746fb1c293d39a5b760d2f2997653c47d55a83e     5993.2709        381.09
        08_02_oos_retrospective         QuantumCredit_08_02_oos_retrospective.zip COMPLETE 763212e94d70f24f775bd78d8410a3a13ce77433504e9d531c6bf280abc69bf1    11103.4972        963.99
               08_03_oot_static                QuantumCredit_08_03_oot_static.zip COMPLETE dc424f19bc999e0107e4657b68e53c1f9e8e1baf2e82dd39269f128f25d8bb6e     5117.3445        921.10
             08_04_oot_adaptive              QuantumCredit_08_04_oot_adaptive.zip COMPLETE 71a0171a463359af63e18cf16e3583f5fb7c9f9f93514324b7e90d3d4ff1aed8     4440.5623        921.89
               08_05_oou_static                QuantumCredit_08_05_oou_static.zip COMPLETE a5e234102b897471cc02f4a0b16ea733619df4d378e92b89f2aeeaac0ce3a86e       16.8311        432.41
             08_06_oou_adaptive              QuantumCredit_08_06_oou_adaptive.zip COMPLETE a6a22bd0c47180602574f0e0fe8e01bfcffac4da2da288ca48499279c210aab5     6926.6517       1055.85
      08_07_adaptation_ablation       QuantumCredit_08_07_adaptation_ablation.zip COMPLETE 31790c1d237c1c1d4aed4d5d22155317707692ac72c4d1f329496ef36abe7591     4268.9654       1071.25
08_08_delayed_supervised_update QuantumCredit_08_08_delayed_supervised_update.zip COMPLETE 9ad49f63477043fcbc172cb35ffa8fc0efa0f17e838478c3fd343aee23b599ef     1484.3802       1328.15
    08_09_statistical_inference     QuantumCredit_08_09_statistical_inference.zip COMPLETE 6592d45237f9fa8eac1d256b8318f3e2ce52da8f95616f7bd15ee444e52bab10     7174.3892       1048.71
          08_11_exploratory_075           QuantumCredit_08_11_exploratory_075.zip complete f2fec9b73a3fbe7c83109e1b43e4a18dca4cf76a9f6ef48604eafa60bdcdf944     2566.2463       1720.29
08_12_quantum_noise_sensitivity QuantumCredit_08_12_quantum_noise_sensitivity.zip COMPLETE 923107cd674380e889d005954b4bc92168691edff669784bf5ea8bf210b1e139     2263.4153        265.19
```

## 7. Divulgação Metodológica e Limitações

- **Simetria do otimizador e fila de recuperação:** Na família confirmatória (`controlled_*`), todos os modelos usam `LogisticRegression(C=0.1, l1_ratio=0, solver='lbfgs', max_iter=1500, tol=1e-4)` com rejeição estrita de `ConvergenceWarning`. Nos modelos SAGA (`l1_ratio > 0`), falhas no orçamento inicial `1500` são encaminhadas simetricamente à fila separada de recuperação (`5000` e `15000` iterações) com `tol=1e-4` preservado e timeout de processo configurável.
- **Integridade estatística em execuções parciais:** Ausência de significância estatística é classificada como `inconclusivo`, jamais como equivalência. Em consolidações parciais, famílias com modelos ausentes são bloqueadas integralmente sem reduzir o número de testes de Holm-Bonferroni.
- **Escopo físico e causal:** Todos os circuitos foram simulados classicamente em CPU; mudanças em `OOU` (2019→2020) não são atribuídas causalmente à pandemia nem tratadas isoladamente como prova de *concept drift*; a atualização supervisionada defasada (`2018Q1 → 2019Q3–Q4`) não dispõe de desfechos de 2020.
