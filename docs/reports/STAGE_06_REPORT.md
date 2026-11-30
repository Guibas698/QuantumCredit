# Etapa 06 — Protocolo de execução e consolidação

A infraestrutura está preparada para o Colab. Os testes locais usam uma base pequena de verificação. As métricas reais de TRAIN virão dos oito experimentos e da consolidação 06.09.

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

Os ZIPs contêm agregados, custos, hashes e tentativas. O relatório final e as tabelas de comparação e estabilidade são gerados no ZIP da 06.09. Nenhum resultado externo foi consultado. A Etapa 07 depende de autorização própria.
