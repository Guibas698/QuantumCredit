# Etapa 07 · Adaptação temporal em TRAIN

Etapas 01–07 homologadas (7/10). A auditoria da conversa principal conferiu os 11 manifestos da Etapa 07, as assinaturas dos dez relatórios, as divisões e o registro integral das margens. Próxima tarefa autorizada: 07.5 exploratória, somente em TRAIN. Etapa 08 aguarda decisão própria.

| Notebook | Pergunta / entrega | Avaliação |
|---|---|---|
| 07.01 | M2, adaptação dos atributos contínuos | Seleção conjunta de alpha e regularização, métricas complementares de M1 e dummy |
| 07.02 | M4, adaptação conjunta do ramo clássico e da codificação angular | Sistemas otimizados e comparação em condições iguais |
| 07.03–07.06 | R4a, R5a, R6a e R7a | RBF, polinômios, equivalente clássico de uma camada e circuito sem emaranhamento |
| 07.07 | R3a | Representação quântica isolada |
| 07.08 | R1a | Até 24 combinações, benchmark de dispositivo, referência estática na CPU |
| 07.09 | Ablação da adaptação | E0, E1, E2, adaptação por ramo e sensibilidade E3 separada |
| 07.10 | Atualização supervisionada defasada | Validação controlada de datas, ordenação e recalibração |
| 07.11 | Consolidação | Dez ZIPs, proveniência comum, métricas e contrastes orientados |

Cada notebook exporta um ZIP com manifesto SHA-256, relatório e resumo. Nos experimentos com busca, o relatório inclui parâmetros, falhas e custos por tentativa, hashes e momentos efetivos por grupo, probabilidades avaliadas em agregado e estabilidade nas amostras do protocolo. As predições individuais e os caches de características ficam privados.

A consolidação exporta métricas originais e calibradas, seis contrastes e a interação fatorial nos desenhos otimizado e controlado. Valores positivos de diferença orientada favorecem o primeiro termo para AP e Brier. A 07.11 reconcilia AP e Brier dos três baselines antes de incorporar as métricas complementares. A configuração fixa do contraste controlado e as regras completas constam na [emenda operacional](../STAGE_07_ADAPTATION_AMENDMENT.md).

**Resultados medidos no Colab** — 07.01, 07.02, 07.03, 07.04, 07.05, 07.06, 07.07, 07.08, 07.09 e 07.10 conferidas e arquivadas. A 07.11 foi executada localmente em 02/12/2026 com os dez ZIPs originais do Colab. O manifesto, as 44 linhas de métricas e as 28 linhas de contrastes foram conferidos. Homologação registrada em 02/12/2026.

Validação local da revisão a2788c4 — 90 testes aprovados. Os onze notebooks passaram pela validação de estrutura e compilação das células. Um ensaio pequeno percorreu seleção de alpha, calibração, avaliação, exportação do ZIP e releitura com verificação de hashes.

## 07.02 · M4 híbrido adaptativo

Reserva interna de 14.234 contratos. 132/144 configurações válidas e 10/10 ajustes de estabilidade completos. Alpha 0,50, C=0,1, elastic net com fração L1 de 0,25, sem pesos de classe. AP 0,03601028, Brier original 0,01464905 e calibrado 0,01461711. Custo registrado de 9.513,93 s em CPU. [ZIP da execução](../../resultados_experimentos_colab/07_etapa_adaptativa/QuantumCredit_07_hybrid_adaptive.zip).

## Seleção registrada nas execuções

| Modelo | Válidas / tentativas | AP máxima na seleção | Alpha | Parâmetros selecionados |
|---|---:|---:|---:|---|
| classical_adaptive | 132/144 | 0.035768118 | 0.75 | {'C': 100, 'class_weight': None, 'l1_ratio': 0} |
| exact_classical_adaptive | 132/144 | 0.035970418 | 0.75 | {'C': 100, 'class_weight': None, 'l1_ratio': 0} |
| hybrid_adaptive | 132/144 | 0.036085549 | 0.5 | {'C': 0.1, 'class_weight': None, 'l1_ratio': 0.25} |
| no_entanglement_adaptive | 132/144 | 0.035737477 | 0.75 | {'C': 0.1, 'class_weight': None, 'l1_ratio': 1} |
| polynomial_adaptive | 132/144 | 0.035744580 | 0.75 | {'C': 0.1, 'class_weight': None, 'l1_ratio': 0} |
| quantum_only_adaptive | 90/144 | 0.019089224 | 0.25 | {'C': 0.001, 'class_weight': None, 'l1_ratio': 0} |
| rbf_adaptive | 132/144 | 0.035389661 | 0.75 | {'C': 0.01, 'class_weight': None, 'l1_ratio': 0.25} |
| xgboost_adaptive | 24/24 | 0.034621262 | 0.5 | {'colsample_bytree': 1, 'gamma': 0, 'learning_rate': 0.1, 'max_depth': 2, 'min_child_weight': 5, 'n_estimators': 300, 'reg_alpha': 0.1, 'reg_lambda': 15, 'scale_pos_weight': 1, 'subsample': 0.7} |

E1 híbrido na reserva interna: AP 0,036141269 e Brier 0,014644627. Essa observação motivou a exploração 07.5.
