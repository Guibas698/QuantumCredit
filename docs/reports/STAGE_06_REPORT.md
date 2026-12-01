# Etapa 06 — Protocolo de execução e consolidação

Os oito experimentos e a consolidação 06.09 foram executados no Colab. Os hashes dos oito relatórios, as referências clássicas e as tabelas foram conferidos: 22 combinações de modelo e calibração e 104 registros de escala e semente. A conversa principal homologou a etapa com ressalvas documentais em 01/12/2026.

| Notebook | Representação | Dimensão depois do mapa |
|---|---|---|
| 06.01 · R3s | Apenas QFM_NC_2L | 11 |
| 06.02 · M3 | Clássico + QFM_NC_2L | d + 11 |
| 06.03 · R4s | Clássico + RBF | d + 11 |
| 06.04 · R5s | Clássico + polinômios | d + 11 |
| 06.05 · R6s | Clássico + equivalente trigonométrico exato do circuito legado de uma camada | d + 11 |
| 06.06 · R7s | Clássico + circuito produto sem CNOT | d + 11 |
| 06.07 · R2 | Componentes principais estáticos | 6 |
| 06.08 · Ablação M3 | Clássico + QFM_NC_2L com quatro qubits | d + 7 |
| 06.09 | Consolidação dos oito ZIPs e referências clássicas arquivadas | Sem ajuste |

O valor d é medido em cada ajuste do pré-processador. O circuito principal tem seis qubits, 30 portas e 11 observáveis. A ablação de quatro qubits mantém a construção com 20 portas e sete observáveis. A execução utiliza o simulador analítico NumPy congelado, em CPU, com lotes de 256. A conta Colab paga pode oferecer GPUs diferentes; estes notebooks usam o backend estático em CPU. O tempo do mapa inclui suas transformações em treino e nos grupos transformados, separado do tempo total de extração e cache.

Usar a revisão fixada nos notebooks. Cada representação testa as mesmas 48 combinações e usa a tolerância **de seleção** do relatório logístico, a mesma elegibilidade e os mesmos desempates. O treino usa Q1–Q3. O grupo de seleção define os parâmetros. A sigmoide é ajustada no grupo de calibração. A avaliação reservada produz medidas originais e calibradas. As margens confirmatórias de todo o Q4 têm finalidade inferencial distinta.

Os cache privados comparam hashes de código, configuração, dependências e contratos ordenados, por representação, semente e fold. Os checkpoints retomam tentativas concluídas e guardam erros. Para retomar depois de perder a VM, ativar o Drive no início. Para a análise de escala, usar a configuração selecionada nas dez amostras naturais da Etapa 05. Na escala integral, repetir apenas quando o mapa RBF ou o estimador selecionado tiver componente aleatório. O limiar de F1 usa predições fora da amostra em três folds internos ao desenvolvimento, cada um com pré-processamento e representação próprios. A avaliação reporta também AUC, log loss, calibração, Brier skill, lift, precisão, recall e indicadores de distribuição.

Os ZIPs contêm agregados, custos, hashes e tentativas. O relatório final e as tabelas de comparação e estabilidade são gerados no ZIP da 06.09. Nenhum resultado externo foi consultado. A conversa principal autorizou a Etapa 07.

## Resultado interno da 06.01

R3s usou 11 observáveis e selecionou L2 com C=0,001 e sem ponderação. Dos 48 ajustes, 30 convergiram; os dez ajustes de estabilidade terminaram. Na reserva de 14.234 contratos (213 positivos), AP foi 0,023180; Brier passou de 0,014746 para 0,014724 após calibração. Tempo medido de 2.293,65 s em CPU. [Manifesto](../../results/stage06/06_01_quantum_only/manifest.json).

## Resultado interno da 06.02

M3 combinou 27 atributos clássicos e 11 observáveis. A busca selecionou L1 com C=0,1 e sem ponderação. Houve quatro falhas por convergência em 48 configurações; os 14 ajustes de estabilidade terminaram. Na mesma reserva de 14.234 contratos, a AP foi 0,035728 e o Brier passou de 0,014655 a 0,014623 após calibração. As diferenças sobre a logística são descritivas. [Manifesto](../../results/stage06/06_02_hybrid_static/manifest.json).

## Resultado interno da 06.04

O controle polinomial selecionou L2, C=0,1, sem pesos de classe. Na reserva de 14.234 contratos, AP 0,034969 e Brier calibrado 0,014629. O híbrido estático obteve AP 0,035728 e Brier calibrado 0,014623 na mesma divisão. Comparação descritiva. [Manifesto](../../results/stage06/06_04_polynomial_control/manifest.json).

## Resultado interno da 06.06

R7s usou seis qubits, 18 portas e 11 observáveis sem CNOT. R7s e M3 selecionaram L1, C=0,1 e sem pesos de classe. Na reserva de 14.234 contratos (213 positivos), R7s obteve AP 0,035169 e Brier calibrado 0,01462619; M3 obteve 0,035728 e 0,01462286. Diferenças descritivas em TRAIN. [Manifesto](../../results/stage06/06_06_no_entanglement/manifest.json).

## Resultado interno da 06.03

Controle RBF validado em TRAIN, 44/48 configurações válidas e 14/14 ajustes de estabilidade. Na reserva interna, AP 0.034945 e Brier calibrado 0.01463819. [Manifesto](../../results/stage06/06_03_rbf_control/manifest.json).

## Resultado interno da 06.07

O controle PCA usou seis componentes, L2 e C=100, sem pesos de classe. Todos os 48 ajustes da busca e dez de estabilidade concluíram. Na reserva de 14.234 contratos, a AP foi 0,035440 e o Brier passou de 0,01467432 a 0,01463809 após calibração. [Manifesto](../../results/stage06/06_07_pca_control/manifest.json).

## Resultado interno da 06.05

O controle clássico exato do circuito legado de uma camada selecionou L2, C=1, sem pesos de classe. Quatro dos 48 ajustes atingiram o limite de iterações e os dez ajustes de estabilidade concluíram. Na reserva interna de 14.234 contratos, AP 0,035038 e Brier calibrado 0,01462643. [Manifesto](../../results/stage06/06_05_exact_classical_control/manifest.json).

## Resultado interno da 06.08

A ablação com quatro qubits e o híbrido de seis qubits selecionaram L1 com C=0,1 e sem pesos de classe. Na mesma reserva de 14.234 contratos, a ablação obteve AP 0,035637 e Brier calibrado 0,01462683. O híbrido de seis qubits obteve AP 0,035728 e Brier calibrado 0,01462286. Comparação descritiva em TRAIN. [Manifesto](../../results/stage06/06_08_qubit_ablation/manifest.json).

## Consolidação conferida

Na reserva de TRAIN com 14.234 contratos e 213 positivos, o híbrido de seis qubits obteve a maior AP (0,035728) e o menor Brier calibrado (0,01462286) entre os 11 modelos comparados. Contra a logística clássica, a diferença em AP foi +0,000544 e em Brier calibrado foi −0,00000554. A ablação de quatro qubits ficou próxima (AP 0,035637). As diferenças são descritivas nesta reserva; nenhum teste confirmatório externo foi executado.

[Tabela comparativa](../../results/stage06/06_09_consolidation/comparacao.csv) · [Estabilidade](../../results/stage06/06_09_consolidation/estabilidade.csv) · [Manifesto](../../results/stage06/06_09_consolidation/manifest.json)

## Auditoria da homologação

Os oito ZIPs individuais passaram pela conferência dos três hashes de cada manifesto. Os cinco hashes da consolidação também conferem. Custos medidos em CPU, com simulação analítica NumPy nos circuitos.

| Experimento | Válidas | Inválidas | C | Fração L1 | Tempo total (s) | Pico RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| quantum_only | 30 | 18 | 0.001 | 0 | 2293.65 | 828.33 |
| hybrid_static | 44 | 4 | 0.1 | 1 | 3440.25 | 912.09 |
| rbf_control | 44 | 4 | 0.01 | 0.75 | 4135.39 | 905.80 |
| polynomial_control | 44 | 4 | 0.1 | 0 | 3057.48 | 945.70 |
| exact_classical_control | 44 | 4 | 1 | 0 | 3369.48 | 856.19 |
| no_entanglement | 44 | 4 | 0.1 | 1 | 3467.03 | 895.41 |
| pca_control | 48 | 0 | 100 | 0 | 59.43 | 754.80 |
| qubit_ablation | 44 | 4 | 0.1 | 1 | 3186.79 | 894.89 |

Nenhuma configuração selecionada aplicou pesos de classe. M3 selecionou L1 na busca ampliada, enquanto o protocolo originalmente especificava L2. O ganho relativo de aproximadamente 1,55% em AP sobre M1 é descritivo. A tabela da 06.09 contém AP e Brier para todos os modelos. Os três baselines clássicos têm campos complementares ausentes nessa exportação. As rotinas 07.01, 07.08 e 07.11 recompõem e reconciliam essas medidas na mesma reserva. [Emenda operacional](../STAGE_07_ADAPTATION_AMENDMENT.md).
