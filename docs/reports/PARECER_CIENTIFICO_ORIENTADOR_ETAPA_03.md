# Parecer Científico Aprofundado — Etapa 03 (`QuantumCredit`)
### Documento de Consolidação Metodológica e Subsídio para Reunião de Orientação Acadêmica

- **Projeto:** *QuantumCredit — Avaliação Adaptativa de Risco de Crédito com Aprendizado de Máquina Clássico e Quântico*
- **Repositório e Revisão Auditada:** [`Guibas698/QuantumCredit`](https://github.com/Guibas698/QuantumCredit) · Branch `main` (`commit 46c3a1f`, validação executada sobre `70f5e6a`, semente global `202603`)
- **Base Empírica Executada na Etapa 03:** Notebook [03_protocol_validation.ipynb](../../notebooks/03_protocol_validation.ipynb) executado integralmente em Google Colab (`VM High-RAM 51 GiB`, `8 vCPUs`, `NVIDIA Tesla T4`, Python `3.13.16`, PennyLane `0.45.1`, scikit-learn `1.6.1`, XGBoost `3.4.1`)
- **Parecer Síntese da Etapa 03:** **`PROTOCOLO CONSOLIDADO E VALIDADO EM ESCALA REAL (25k / 50k / 191k)`** *(Pronto para congelamento formal e início dos experimentos definitivos na Etapa 04)*

---

## 1. Papel Científico da Etapa 03: De Piloto Exploratório a Protocolo Pré-Registrado

Após a Etapa 02 comprovar a viabilidade empírica do segmento **`FM12 Red`** (`1.473.200` financiamentos hipotecários da Freddie Mac, *Credit Score* $< 730$, janela de inadimplência de 12 meses), a **Etapa 03** cumpriu o papel equivalente a um **pré-registro metodológico rigoroso (*registered report*)** antes de tocar nos desfechos das coortes de avaliação definitiva (`OOS`, `OOT` e `OOU`).

Três vulnerabilidades clássicas da literatura recente de *Quantum Machine Learning* (QML) aplicado a finanças foram enfrentadas e resolvidas matematicamente nesta etapa:
1. **Circuitos quânticos algebricamente redutíveis a polinômios clássicos triviais** (e cegos ao sinal das variáveis financeiras);
2. **Adaptação sob *dataset shift* contaminada por vazamento temporal de rótulos** (ignorando o prazo de maturação de 12 meses de um contrato de crédito) ou por **recentragem irrestrita** que apaga sinais macroeconômicos reais (como um choque de juros de $+100\text{ bps}$);
3. **Ausência de controles clássicos iso-dimensionais e de pipelines estritamente intra-*fold***, que frequentemente inflam resultados em amostras pequenas.

> [!IMPORTANT]
> **Blindagem estrita dos conjuntos de teste:** Toda a verificação matemática e computacional desta Etapa 03 (`03.7`) utilizou **exclusivamente contratos da partição `TRAIN` (safra 2016)**. Os conjuntos `OOS` (2016), `OOT` (2018) e `OOU` (2019→2020) **não foram sequer carregados em memória** no notebook `03_protocol_validation.ipynb`. Registra-se com transparência que apenas suas estatísticas descritivas agregadas haviam sido inspecionadas na auditoria da Etapa 02 (`02.1`–`02.3`), sem qualquer treino ou seleção de hiperparâmetros sobre eles.

---

## 2. Demonstração Matemática de *Dequantization* do Circuito de 1 Camada e Nova Arquitetura `QFM_NC_2L` (`03.2`)

### 2.1. Prova algébrica e confirmação numérica para o circuito legado de 1 camada

Na Etapa 02, o circuito inicial de 1 camada aplicava $|\psi_{\text{1L}}(\theta)\rangle = \text{CNOT}_{n-2,n-1}\cdots\text{CNOT}_{0,1}\big(\bigotimes_{j=0}^{n-1} R_Y(\theta_j)|0\rangle\big)$ seguido da leitura de $\langle Z_i\rangle$ e $\langle Z_i Z_{i+1}\rangle$. Demonstramos analiticamente no quadro de Heisenberg (via conjugação de Clifford $\text{CNOT}_{c,t}^\dagger Z_t \text{CNOT}_{c,t} = Z_c Z_t$ e cancelamento $Z_j^2 = I$) que esse circuito colapsa em forma fechada elementar:

$$\mathbb{E}[Z_i] = \prod_{j=0}^{i} \cos(\theta_j), \qquad \mathbb{E}[Z_i Z_{i+1}] = \cos(\theta_{i+1})$$

A execução no Google Colab ([equivalencia_classica_1L.csv](../../results/stage03/protocol_validation/equivalencia_classica_1L.csv)) sobre `1.024` contratos reais de `TRAIN` confirmou a identidade com **erro absoluto máximo de $6{,}66 \times 10^{-16}$** (precisão de máquina `float64`) tanto em `4` quanto em `6` qubits, além de **diferença zero (`0,0`) entre $\phi(\theta)$ e $\phi(-\theta)$**. Do ponto de vista financeiro, uma representação estritamente par ($\cos(-\theta) = \cos(\theta)$) é **cega ao sinal** do desvio padronizado: trata um proponente $1{,}5\sigma$ *acima* da média de *Credit Score* de modo idêntico a um proponente $1{,}5\sigma$ *abaixo* da média! Esse polinômio exato foi retido no protocolo como o controle clássico obrigatório **`R6`**.

### 2.2. Arquitetura proposta: `QFM_NC_2L` (Não Comutativa, Sensível ao Sinal e Sem Fases Invisíveis)

Para superar a paridade par e a comutatividade trivial mantendo **exatamente o mesmo orçamento dimensional de saída ($2n - 1$ observáveis medidos em base única $Z$)**, projetamos em [src/stage03.py](../../src/stage03.py) a arquitetura **`QFM_NC_2L`**:

1. **Quebra de simetria de paridade:** $\bigotimes_{i=0}^{n-1} R_Y\!\left(\theta_i + \frac{\pi}{4}\right)|0\rangle^{\otimes n}$ — como $\cos(\theta + \pi/4) = \frac{1}{\sqrt{2}}(\cos\theta - \sin\theta)$, injeta simultaneamente harmônicos pares e ímpares;
2. **1º Anel de Emaranhamento (`CNOT` circular):** acopla $(i, (i+1)\bmod n)$;
3. **Fase cruzada entre fatores financeiros adjacentes:** $\bigotimes_{i=0}^{n-1} R_Z(\theta_{(i+1)\bmod n})$;
4. **Re-uploading não comutativo:** $\bigotimes_{i=0}^{n-1} R_X(\theta_i)$ — como $[R_Z, R_X] \neq 0$, converte as fases relativas acumuladas pelas portas `CNOT + RZ` diretamente em amplitudes mensuráveis na base $Z$ (**evitando o erro recorrente de inserir portas `RZ` finais cujas fases desaparecem na medição em $Z$**);
5. **2º Anel Deslocado de Emaranhamento:** acopla $((i+1)\bmod n, (i+2)\bmod n)$ antes de medir $(\langle Z_0\rangle,\dots,\langle Z_{n-1}\rangle, \langle Z_0 Z_1\rangle,\dots,\langle Z_{n-2}Z_{n-1}\rangle)$.

### 2.3. Diagnóstico empírico de sensibilidade por componente ([sensibilidade_arquitetura_nc.csv](../../results/stage03/protocol_validation/sensibilidade_arquitetura_nc.csv))

| Qubits (`n`) | Dimensão ($2n-1$) | Posto Centrado | Variância PCA Retida | Correlação Máx. $\|\rho_{ij}\|$ | Variância Média Observáveis | Quebra de Sinal $\|\phi(\theta)-\phi(-\theta)\|_2$ | Impacto `CNOT` ($L_2$) | Impacto Fase `RZ` ($L_2$) | Impacto Misturador `RX` ($L_2$) | Erro PennyLane vs. NumPy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4q`** | 7 | **7 / 7** | 57,11% | 0,5599 | 0,0831 | 1,0189 | 1,3439 | **0,6449** | 1,3773 | $1{,}11\times 10^{-16}$ |
| **`6q` *(Principal)*** | **11** | **11 / 11** | **72,46%** | **0,4865** | **0,0568** | **1,0078** | **1,7071** | **0,6880** | **1,3489** | $2{,}22\times 10^{-16}$ |
| **`8q`** | 15 | **15 / 15** | 81,43% | 0,6706 | 0,0487 | 1,1160 | 2,0062 | 0,8132 | 1,4173 | $1{,}11\times 10^{-16}$ |

> [!TIP]
> **Por que `6 qubits` é o ponto ótimo empírico:** Em relação ao circuito de 2 camadas da Etapa 02 (cuja correlação máxima entre observáveis chegava a `0,922`), o `QFM_NC_2L` em **`6 qubits`** reduziu a colinearidade máxima pela metade (**`0,4865`** — menor até que em `4q` e `8q`!), preservou `72,46%` da variância original e comprovou que **todos os componentes estruturais (`bias π/4`, `CNOT`, `RZ` e `RX`) alteram substancialmente os observáveis** ($\|\Delta\phi\|_2 \in [0{,}69;\, 1{,}71]$). Já `8 qubits` elevou a colinearidade para `0,6706` e reduziu a variância média dos observáveis (`0,0487`), sinalizando início de concentração de medida no espaço de Hilbert.

---

## 3. Codificação Angular Adaptativa Suavizada e Causalmente Restrita (`03.1`)

Em *credit scoring*, recentrar cegamente as covariáveis a cada novo trimestre ($\alpha = 1$ em `E1`, análogo ingênuo de *AdaBN*/*Test-Time Normalization*) produz um efeito colateral perigoso: se o Federal Reserve eleva os juros hipotecários em $+100\text{ bps}$, subtrair integralmente a nova média faz um financiamento contratado a `5,0%` em 2018 parecer estatisticamente idêntico a um financiamento contratado a `4,0%` em 2016, **destruindo informação financeira real sobre o peso da prestação na renda**. Por outro lado, manter parâmetros totalmente estáticos (`E0`, $\alpha = 0$) empurra os ângulos $\theta = 2\arctan(z)$ para zonas de menor derivada angular $\kappa(z) = 2/(1+z^2)$.

Formulamos então a **Codificação Angular Adaptativa Suavizada em Região de Confiança (`E2`)**, estimada exclusivamente sobre covariáveis históricas de períodos estritamente anteriores ($\mathcal{H}_{<t}$, sem consultar nenhum rótulo futuro):

$$\delta_\mu = \operatorname{clip}\!\left(\frac{\hat{\mu}_{\mathcal{H}} - \mu_0}{\sigma_0},\; -\Delta_{\max},\; +\Delta_{\max}\right), \qquad \mu_{\text{eff}}(\alpha) = \mu_0 + \alpha\,\sigma_0 \odot \delta_\mu$$

$$\rho_\sigma = \operatorname{clip}\!\left(\frac{\hat{\sigma}_{\mathcal{H}}}{\sigma_0},\; \frac{1}{r_{\max}},\; r_{\max}\right), \qquad \sigma_{\text{eff}}(\alpha) = \sigma_0 \odot \exp\!\big(\alpha \ln \rho_\sigma\big), \qquad \theta^{(\alpha)}(u) = 2\arctan\!\left(\frac{u - \mu_{\text{eff}}(\alpha)}{s\,\sigma_{\text{eff}}(\alpha)}\right)$$

com $\Delta_{\max} = 1{,}5$, $r_{\max} = 1{,}5$, $s = 1{,}0$ e $\alpha \in \{0{,}25;\, 0{,}50;\, 0{,}75\}$ selecionado exclusivamente dentro de `TRAIN`.

### Diagnóstico interno medido em `TRAIN` (`2016Q1–Q3 → 2016Q4`, [diagnostico_codificacao_adaptativa.csv](../../results/stage03/protocol_validation/diagnostico_codificacao_adaptativa.csv))

Mesmo dentro de um único ano estacionário (`2016`), o teste empírico em `6 qubits` revelou por que o amortecimento `E2` é indispensável:
- **Recentragem irrestrita (`E1`, $\alpha = 1{,}0$):** provocou deslocamento médio de **`0,3410`** no vetor quântico de observáveis (`1,97×` maior que `E2`), aumentou ligeiramente a cauda acima de $2\sigma$ (`3,92%` vs. `3,87%` estático) e reduziu o gradiente angular médio (`1,3491`).
- **Adaptação suavizada (`E2`, $\alpha = 0{,}5$):** conteve a perturbação da representação pela metade (**`0,1730`**), obteve a **menor fração de excursões extremas $|z| > 2\sigma$ (`3,84%`)** e preservou o gradiente angular efetivo (`1,3564` vs. `1,3606` estático).

*(Distinção conceitual registrada no protocolo: adaptar $\theta(X_t)$ altera apenas a geometria das características de entrada sob covariate shift; jamais substitui a recalibração probabilística do intercepto quando a taxa base condicional $P(Y=1 \mid X)$ muda).*

---

## 4. Desenho Experimental Fatorial $2 \times 2$, Controles Rigorosos e Protocolo Temporal (`03.3`–`03.6`)

### 4.1. Matriz fatorial principal e controles clássicos/quânticos enxutos

Todos os modelos serão treinados e avaliados **nos mesmos contratos, mesmos *folds* internos (com `Imputer`, `OneHotEncoder`, `StandardScaler`, `PCA` e `Encoder` ajustados estritamente intra-*fold*) e mesma grade de regularização**:

- **Fatorial $2 \times 2$ Central:**
  - **`M1` (Clássico Estático `E0`)** vs. **`M2` (Clássico Adaptativo Causal `E2`)** — `27` variáveis pós-codificação;
  - **`M3` (Híbrido Estático `[Clássico, QFM_NC_2L]` `E0`)** vs. **`M4` (Híbrido Adaptativo Causal `[Clássico, QFM_NC_2L]` `E2`)** — `27 + 11 = 38` variáveis em `6q`.
- **Controles Científicos Essenciais (`R0`–`R7`):**
  - `R0`: `DummyClassifier` (*prior* histórico de `TRAIN`);
  - `R1`: `XGBoost` (estático e adaptativo `E2`, referência forte em dados tabulares);
  - `R2`: `PCA 6d` linear puro; `R3`: `QFM_NC_2L 11d` isolado (sem ramo clássico);
  - **`R4` (`Clássico + RBFSampler 11d`)** e **`R5` (`Clássico + Polinomial/Trigonométrico 11d`)**: controles clássicos não lineares com **exatamente as mesmas `38` dimensões** de `M3`/`M4`;
  - **`R6` (`Clássico + Equivalente Exato 1L`)**: isola o ganho da arquitetura não comutativa frente ao circuito legado;
  - **`R7` (`Clássico + QFM_NC_Prod` sem `CNOT`)**: mesmas portas `RY, RZ, RX` sem emaranhamento, isolando estritamente o papel do **emaranhamento quântico**.

### 4.2. Linha do tempo causal e regras contra vazamento temporal (`03.5`)

```mermaid
flowchart LR
    TR["TRAIN 2016Q1-Q4 (N=263.029)\nDesfechos 12m fecham Dez/2017\nDisponivel Abr/2018 (1T lag)"] --> OOS["OOS 2016 (N=263.513)\nReferencia retrospectiva\ncontemporanea"]
    TR --> OOT1["OOT 2018Q1 (N=99.054)\nSensibilidade lag zero\n(H = TRAIN 2016Q4)"]
    TR --> OOTM["OOT 2018Q2-Q4 (N=321.083)\nAVALIACAO PROSPECTIVA PRINCIPAL\n(E2 usa trimestre anterior q-1)"]
    OOTM --> OOU["OOU 2019Q1-Q4 (N=526.521)\nRegime de choque 2019-2020\n(E2 usa trimestre anterior q-1)"]
    OOT1 -. "Desfechos 18Q1 maduros em Jul/2019\n(Experimento complementar supervisionado)" .-> OOUL["OOU 2019Q3-Q4\nRecalibracao defasada pre-crise\n(Sem rotulos de 2020)"]
```

- **Separação rigorosa de regimes:** (i) avaliação estática (`E0`); (ii) adaptação causal prospectiva individual usando apenas o trimestre anterior $q-1$ (`E2` — **protocolo principal**); (iii) variante transdutiva em lote contemporâneo (`E3`, reportada apenas em tabela separada de sensibilidade); e (iv) atualização supervisionada complementar com desfechos maduros (`TRAIN 2016 + OOT 2018Q1 → OOU 2019Q3–Q4`, registrando explicitamente que **não contém desfechos da crise de 2020**).
- **Métricas co-primárias e inferência pareada (`03.6`):** **`Average Precision` (`AP`)** e **`Brier Score`**, acompanhados de `ROC-AUC`, `Log Loss`, `Calibration Intercept`, `Calibration Slope` e `Brier Skill Score`, avaliados por **bootstrap pareado estratificado por `(trimestre × DFlag)` ($B = 2.000$ réplicas)** dentro de cada coorte com correção de **Holm-Bonferroni** ($\alpha_{\text{FWER}} = 0{,}05$). Múltiplas sementes (`5` sementes) medem apenas estabilidade algorítmica e jamais são tratadas como populações independentes.

---

## 5. Verificação Real de Escala no Google Colab (`03.7`) — Viabilidade Plena até `191.072` Contratos!

Na Etapa 02, os tempos para `50.000` exemplos eram apenas projeções lineares a partir de `2.048` contratos. Na Tarefa `03.7`, executamos diretamente no Google Colab a transformação quântica real sobre **`25.000`**, **`50.000`** e **todo o conjunto de desenvolvimento de `TRAIN` (`191.072` contratos)** ([benchmark_escala_25k_50k.csv](../../results/stage03/protocol_validation/benchmark_escala_25k_50k.csv)):

| Arquitetura | Qubits | Portas | Saídas | Contratos Reais Medidos (`TRAIN`) | Tempo Medido no Colab (s) | Custo / 1.000 Ex. (s) | Pico de RAM RSS (MiB) | Variância Média Observáveis | Colunas Constantes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QFM_1L_Legacy` | 4 | 7 | 7 | 25.000 / 50.000 | 0,59 s / 1,16 s | 0,023 s | 911,3 | 0,1929 | 0 |
| **`QFM_NC_2L` *(Ablação)*** | **4** | **20** | **7** | **25.000 / 50.000** | **1,00 s / 1,86 s** | **0,037 s** | **911,2** | **0,0826** | **0** |
| `QFM_1L_Legacy` | 6 | 11 | 11 | 25.000 / 50.000 | 1,18 s / 2,31 s | 0,046 s | 956,2 | 0,1719 | 0 |
| **`QFM_NC_2L` *(Principal)*** | **6** | **30** | **11** | **25.000** | **1,85 s** | **0,074 s** | **911,6** | **0,0554** | **0** |
| **`QFM_NC_2L` *(Principal)*** | **6** | **30** | **11** | **50.000** | **3,71 s** | **0,074 s** | **911,7** | **0,0553** | **0** |
| **`QFM_NC_2L` *(Dev Inteiro)*** | **6** | **30** | **11** | **`191.072` *(100% dev)*** | **`14,20 s`** | **0,074 s** | **`940,2`** | **0,0556** | **0** |
| `QFM_NC_2L` *(Descartada)* | 8 | 40 | 15 | 25.000 / 50.000 | 5,14 s / 10,17 s | 0,204 s | 956,5 | 0,0479 | 0 |

![Benchmark empírico de escala no Colab (25k e 50k contratos) e variância média dos observáveis por número de qubits](../../results/stage03/protocol_validation/benchmark_escala_stage03.png)

> [!NOTE]
> **Eliminação definitiva do gargalo amostral:** Graças à vetorização analítica em *statevector* CPU ($2^6 = 64$ amplitudes complexas cabendo em cache L1), `QFM_NC_2L (6q)` processa **`~13.460 contratos por segundo`** com menos de **`1 GiB` de RAM**. Isso permite eliminar o gargalo de apenas `25` positivos enfrentado no piloto da Etapa 02: na Etapa 04 poderemos treinar os modelos híbridos sobre **`25.000` (`~288` defaults)**, **`50.000` (`~576` defaults)** e até sobre **todo o conjunto natural de `TRAIN` (`191.072` no dev / `263.029` no treino integral, com `3.032` defaults naturais)** sem qualquer limitação artificial de positivos!

---

## 6. Critérios Pré-Definidos para Resultados Positivos ou Negativos e Pontos de Homologação

Para blindar a tese/artigo contra viés de confirmação (*publication bias*), a Seção 15 de [EXPERIMENTAL_PROTOCOL.md](../EXPERIMENTAL_PROTOCOL.md) fixa previamente o significado científico de **qualquer desfecho empírico** nas Etapas 04+:
1. **Se `M4 > M3` e `M4 > R4 (RBF)` (IC 95% > 0):** evidência favorável à representação híbrida adaptativa causal no recorte hipotecário estudado (sem extrapolar para supremacia/vantagem quântica assintótica);
2. **Se `M4 ≈ R4 (RBF) > M1`:** demonstra que a expansão não linear adaptativa melhora a transferência temporal, mas que um kernel clássico `RBF` iso-dimensional captura o mesmo ganho — resultado metodológico forte de *benchmarking* crítico em QML;
3. **Se `E2 > E1`, mesmo com `E2 ≈ E0`:** comprova empiricamente que recentragem irrestrita destrói informação macroeconômica em crédito;
4. **Se `M1` / `XGBoost` superarem todos os híbridos:** delimita com precisão estatística em larga escala (`1,47M` contratos) a suficiência de modelos tabulares clássicos frente a embeddings quânticos reduzidos por `PCA`.

### Pontos para validação final com o Orientador (Congelamento `03.9` → Etapa 04)
1. **Aprovação do congelamento da arquitetura `QFM_NC_2L (6 qubits)`** como configuração híbrida principal (com `4 qubits` como ablação compacta e exclusão de `8 qubits` da grade fatorial principal pelos dados medidos de colinearidade e concentração).
2. **Inclusão do treino em escala completa (`TRAIN` integral, `~14–19 s` de extração quântica)** ao lado de `25k` e `50k` contratos naturais, aproveitando o excelente desempenho computacional medido no Colab.
3. **Acordo sobre a taxonomia de interpretação dos 4 cenários de resultados (positivos, empatados com RBF ou negativos)** como contribuição científica válida independentemente da direção do efeito.
