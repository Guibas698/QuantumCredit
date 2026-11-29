# Parecer Científico Aprofundado — Etapa 02 (`QuantumCredit`)
### Documento de Análise Crítica e Subsídio para Reunião de Orientação Acadêmica

- **Projeto:** *QuantumCredit — Avaliação Adaptativa de Risco de Crédito com Aprendizado de Máquina Clássico e Quântico*
- **Repositório e Revisão Auditada:** [`Guibas698/QuantumCredit`](https://github.com/Guibas698/QuantumCredit) · Branch `main` (`commit 732aafa`, semente global `202602`)
- **Base Empírica Executada:** `5/5` notebooks executados integralmente em Google Colab (`NVIDIA Tesla T4`, Python `3.13`, PennyLane `0.45.1`, scikit-learn `1.6.1`, XGBoost `3.4.1`)
- **Parecer Síntese da Etapa 02:** **`VIÁVEL COM RESSALVAS METODOLÓGICAS DEFINIDAS`** *(Todos os 5 critérios de continuidade `G1`–`G5` atendidos)*

---

## 1. Escopo e Posicionamento Científico da Etapa 02

Antes de fixar a arquitetura definitiva do artigo/pesquisa, esta Etapa 02 submeteu o problema a uma bateria de **falsificabilidade empírica e higiene metodológica** sobre dados hipotecários reais de larga escala: o repositório **Freddie Mac — FM DataV2**, segmento **`FM12 Red`** (*Fixed-Rate Mortgages*, *Credit Score* $< 730$, janela de inadimplência de 12 meses segundo critério IFRS 9 / Basileia de 3+ prestações em atraso), curado por Mushava & Murray (*Data in Brief*, 2024, `PMC11220865`, DOI `10.17632/bzr2rxttvz.3`).

> [!IMPORTANT]
> **Princípio de rigor adotado:** Todos os experimentos preditivos desta etapa (`02.4` e `02.5`) foram conduzidos **exclusivamente dentro da partição `TRAIN` (safra 2016)**, mantendo os conjuntos `OOS` (2016), `OOT` (2018) e `OOU` (2019/COVID-19) completamente intocados para evitar seleção de hiperparâmetros ou arquiteturas sobre os dados de teste finais. Não se assumiu vantagem quântica *a priori*.

---

## 2. Achados Estruturais de Dados, Governança Ética e Prevenção de *Target Leakage*

A varredura integral dos **1.473.200 contratos** e das **1.517 colunas distintas** (`~2,2 bilhões` de células auditadas em blocos de memória controlada, pico de RAM `< 910 MiB`) revelou três fatos estruturais decisivos para a validade interna do estudo:

1. **Independência estrita entre partições:** Confirmaram-se `0` registros duplicados internos e **interseção rigorosamente nula (`0` contratos compartilhados via `Loanref`)** entre todos os pares de partições (`TRAIN`, `OOS`, `OOT` e `OOU`), sem nenhum valor ausente na variável-alvo `DFlag`.
2. **Descoberta de vetor real de *target leakage* pós-concessão em `OOU`:** Enquanto `TRAIN`, `OOS` e `OOT` possuem exatamente `1.468` colunas, identificou-se que o arquivo `OutOfUniverse/oouandoot_12_red.sas7bdat` (`OOU`) contém **`1.517` colunas** (+49 variáveis). Dessas, **47 colunas são indicadores `servicer_*`** (administrador do contrato registrado na *última atividade* do financiamento). No mercado hipotecário norte-americano, créditos em deterioração são frequentemente transferidos para *special servicers*; os próprios autores do dataset removeram `servicer_*` de `TRAIN/OOS/OOT` citando risco de vazamento pós-originação, mas deixaram-nas residualmente em `OOU`. Nosso pipeline isolou e bloqueou essas 47 variáveis (Classe B), além de `Orgination_year` e `Loanref` (Classe C).
3. **Mitigação de risco discriminatório (*redlining*) e esparsidade:** Das `1.468` variáveis originais, **`1.385` são dummies geográficas** (`893` códigos postais de 3 dígitos, `438` regiões metropolitanas MSA e `54` estados/territórios), acompanhadas de `49` instituições vendedoras (`seller_*`) e `43` a `83` colunas inteiramente constantes por partição. Além de inviabilizarem o condicionamento numérico de reduções dimensionais para circuitos quânticos pequenos, proxies geográficos finos carregam forte correlação demográfica e racial (*redlining*). Retiveram-se **28 atributos comprovadamente disponíveis no ato da concessão (Classe A)**: os **8 atributos financeiros clássicos** (`Credit_Score`, `Debt_to_income`, `OLoan_to_value`, `CLoan_to_value`, `Original_amount`, `OEIR`, `Mortgage_Insurance`, `Loan_term`) e **20 atributos estruturais da operação** (unidades, proponente único, finalidade, primeiro imóvel, ocupação, canal e tipo de propriedade).

![Distribuição de classes e qualidade dos atributos financeiros em TRAIN](../../results/stage02/dataset/distribuicao_classes_e_qualidade.png)

---

## 3. Decomposição dos Regimes de *Dataset Shift* (`2016 → 2018 → 2019/COVID-19`)

O cruzamento entre os quantis das covariáveis de concessão (`02.2`) e a decomposição trimestral das taxas de inadimplência (`02.3`) revelou uma propriedade científica particularmente rica para o artigo: **as transições `TRAIN → OOT` e `OOT → OOU` representam dois mecanismos matemáticos distintos de mudança de distribuição**.

### 3.1. Evidência empírica comparada entre safras

| Indicador Auditado | `TRAIN` (2016) | `OOS` (2016) | `OOT` (2018) | `OOU` (2019 → 2020) | Interpretação Econômica e Estatística |
|---|---:|---:|---:|---:|---|
| **Contratos (`N`)** | 263.029 | 263.513 | 420.137 | 526.521 | Expansão volumétrica do segmento *Credit Score* $< 730$ |
| **Inadimplentes (`DFlag = 1`)** | 3.032 (**1,15%**) | 3.066 (**1,16%**) | 5.745 (**1,37%**) | 26.062 (**4,95%**) | Estabilidade em 2016, alta moderada em 2018 e choque em 2020 |
| **Razão `IR` ($N_0 / N_1$)** | 85,75 | 84,95 | 72,13 | 19,20 | Queda abrupta de 4,5× no desbalanceamento sob COVID-19 |
| **Taxa Efetiva `OEIR` (p01 / p50 / p99)** | 2,75 / **3,88** / 5,00% | 2,75 / **3,88** / 5,00% | 3,75 / **4,88** / 6,00% | 3,13 / **4,38** / 5,88% | **+100 bps** na mediana em 2018 (aperto monetário do Fed) |
| **`Debt_to_income` (mediana / % nulos)** | 37% / **8,14%** | 37% / **8,19%** | 39% / **1,75%** | 38% / **0,13%** | Queda de 65× nos nulos de DTI após fim gradual do programa HARP |
| **`CLoan_to_value` (mediana / p99)** | 80% / **103%** | 80% / **103%** | 80% / **97%** | 80% / **97%** | Desaparecimento de refinanciamentos *underwater* ($>100\%$) pós-2016 |
| **`Credit_Score` (p01 / mediana / máx)** | 606 / 699 / 729 | 605 / 699 / 729 | 622 / 699 / 729 | 624 / 701 / 729 | Cauda inferior mais restritiva em 2018–2019 |
| **`Original_amount` (mediana)** | \$204.000 | \$204.000 | \$194.000 | \$214.000 | Contração por juros em 2018; valorização imobiliária em 2019 |

### 3.2. Dois regimes distintos: *Covariate Shift* vs. *Exogenous Concept Drift*

1. **Transição `2016 (TRAIN)` → `2018 (OOT)` — Predominância de *Covariate Shift* ($P_{2018}(X) \neq P_{2016}(X)$):**
   - O ciclo de alta de juros do Federal Reserve deslocou a mediana de `OEIR` de `3,875%` para `4,875%` (o 1º percentil de 2018, `3,750%`, situa-se praticamente sobre a mediana de 2016!).
   - Em um *Quantum Feature Map* parametrizado por padronização estática no treino, $\theta_i(x) = 2\arctan((z_i - \mu_{2016})/\sigma_{2016})$, um deslocamento sistemático de $+1\sigma$ a $+2\sigma$ empurra os ângulos de rotação para regiões de saturação trigonométrica. Isso torna a transição `2016 → 2018` um laboratório ideal para testar **adaptação não supervisionada de covariáveis** (re-centragem/alinhamento de $X_t$ no instante da concessão, sem exigir rótulos futuros).
2. **Transição `2018 (OOT)` → `2019 (OOU)` — Choque Exógeno em *Concept Drift* ($P(Y \mid X)$):**
   - Os contratos originados em `2019` apresentavam, no momento da concessão, indicadores de risco iguais ou **melhores** que os de `2018` (`Credit_Score` mediano `701` vs. `699`, juros menores `4,38%` vs. `4,88%`, `DTI` `38%` vs. `39%`).
   - A curva trimestral comprova essa tese de forma cristalina: em **`2019Q1`** (acompanhamento encerrado em `31/03/2020`, imediatamente antes de a pandemia gerar 3 meses consecutivos de atraso), a inadimplência foi de **`1,3711%`** — virtualmente idêntica a todo o ano de 2018 (`1,33%–1,39%`). Já nas coortes cujas janelas de 12 meses atravessaram 2020, o default saltou para **`3,9210%` (`2019Q2`)**, **`6,2753%` (`2019Q3`)** e **`6,6009%` (`2019Q4`)** (~**4,8×** o risco pré-pandemia).
   - **Consequência teórica:** Nenhum método puramente não supervisionado baseado apenas em $P(X_{2019})$ poderia antecipar a ruptura de `2019Q2–Q4`, pois o choque ocorreu na probabilidade condicional $P(Y \mid X)$ após a originação.

![Evolução trimestral da inadimplência em 12 meses nas quatro partições](../../results/stage02/temporal/linha_do_tempo_coortes.png)

### 3.3. Restrição de maturação de rótulos (`Cenário B`)

```mermaid
flowchart LR
    T16["TRAIN / OOS (2016Q1–Q4)<br/>Concessão: 2016 | Desfecho 12m até: Dez/2017"] --> GAP["Safra 2017 Omitida pelos Autores<br/>(Zero sobreposição de janelas)"]
    GAP --> OOT18["OOT (2018Q1–Q4)<br/>2018Q1 matura em Abr/2019 (Jul/2019 c/ lag)<br/>2018Q4 só matura em Jan/2020"]
    OOT18 --> OOU19["OOU (2019Q1–Q4)<br/>Acompanhamento em 2020 (Choque COVID-19)<br/>1,37% -> 3,92% -> 6,28% -> 6,60%"]
```

Como o desfecho binário de 12 meses de um trimestre $q$ só se encerra ao término de $q + 4$ (disponível em $q + 5$ sem lag administrativo, ou $q + 6$ com 1 trimestre de consolidação de *servicing*) e a safra `2017` foi omitida pelos autores em `FM DataV2` para evitar sobreposição de janelas, o dataset enquadra-se rigorosamente no **Cenário B**: **avaliação temporal prospectiva plenamente viável (`2016 → 2018 → 2019`), porém adaptação supervisionada restrita às opções metodológicas sem vazamento submetidas na Seção 6**.

---

## 4. Análise do Piloto de Machine Learning Clássico (`02.4`)

Avaliado na divisão cronológica interna de `TRAIN` (`2016Q1–Q3` com `191.072` contratos para desenvolvimento → `2016Q4` com `71.957` contratos e `1.037` defaults = `1,4411%` como validação natural):

| Regime de Treino (`n`, positivos) | Modelo | `Average Precision` (Ganho vs. Dummy) | `ROC-AUC` | `Brier Score` | `Log Loss` | Limiar OOF | `Recall` (OOF) | `F1` (OOF) | `F1` (Limiar 0,50) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural (`2.000`, 23 pos.) | `M0_Dummy` | 0,0144 (1,00×) | 0,5000 | 0,01421 | 0,0758 | 0,5000 | 0,00% | 0,0000 | 0,0000 |
| Natural (`2.000`, 23 pos.) | `M1_LogReg` | 0,0276 (1,91×) | 0,6365 | 0,01424 | 0,0775 | 0,0739 | 4,15% | 0,0466 | 0,0000 |
| Natural (`2.000`, 23 pos.) | `M2_XGBoost` | 0,0238 (1,65×) | 0,6228 | 0,01441 | 0,0814 | 0,2437 | 0,29% | 0,0055 | 0,0000 |
| Natural (`5.000`, 53 pos.) | `M1_LogReg` | 0,0279 (1,94×) | 0,6588 | 0,01419 | 0,0753 | 0,0366 | 10,41% | 0,0599 | 0,0000 |
| Natural (`5.000`, 53 pos.) | `M2_XGBoost` | 0,0267 (1,85×) | 0,6528 | 0,01427 | 0,0779 | 0,0784 | 2,41% | 0,0302 | 0,0000 |
| Natural (`10.000`, 95 pos.) | `M1_LogReg` | 0,0305 (2,11×) | 0,6734 | 0,01416 | 0,0748 | 0,0322 | 9,45% | 0,0612 | 0,0000 |
| Natural (`10.000`, 95 pos.) | `M2_XGBoost` | 0,0293 (2,04×) | **0,6800** | 0,01420 | 0,0757 | 0,1035 | 0,87% | 0,0149 | 0,0000 |
| Natural (`25.000`, 243 pos.) | `M1_LogReg` | **0,0348 (2,41×)** | **0,6956** | **0,01413** | **0,0733** | 0,0493 | 2,12% | 0,0329 | 0,0000 |
| Natural (`25.000`, 243 pos.) | `M2_XGBoost` | 0,0315 (2,18×) | 0,6784 | 0,01414 | 0,0744 | 0,0458 | 3,18% | 0,0386 | 0,0000 |
| Enriquecido 5% (`5.000`, 250 pos.) | `M1_LogReg` | **0,0361 (2,50×)** | **0,7012** | 0,01596 | 0,0868 | 0,0884 | **31,24%** | **0,0715** | 0,0094 |
| Enriquecido 5% (`5.000`, 250 pos.) | `M2_XGBoost` | 0,0329 (2,28×) | 0,6851 | 0,01606 | 0,0870 | 0,0577 | **46,67%** | 0,0554 | 0,0000 |

**Destaques analíticos:**
- **Por que `ROC-AUC ≈ 0,70` é expressivo neste recorte:** No dataset bruto completo da Freddie Mac, o `Credit_Score` isolado domina a predição (`Information Value > 0,5`). Mushava & Murray criaram o segmento `Red` (`Credit_Score < 730`) via árvore CART justamente para remover a separação trivial entre super-prime e sub-prime, exigindo discriminação fina dentro da faixa de maior risco. Alcançar `AUC = 0,6956–0,7012` e `AP = 2,50×` a taxa base sem busca pesada de hiperparâmetros comprova forte sinal preditivo nos 28 atributos de concessão.
- **Regularização implícita em eventos raros:** Sob prevalência natural de `1,04%` (`23` a `243` eventos positivos), a `LogisticRegression` igualou ou superou o `XGBoost` (`max_depth=4`, sem ajuste fino de `min_child_weight`/`reg_alpha`), pois árvores de boosting tendem a superajustar folhas com pouquíssimos positivos quando não regularizadas especificamente para eventos raros.
- **Tensão entre *ranking* e calibração sob reamostragem:** O enriquecimento estratificado a 5% em `n = 5.000` entregou o mesmo poder de ordenação de `25.000` amostras naturais (`AUC = 0,7012` vs. `0,6956`) com custo 5× menor, mas degradou `LogLoss` (`0,0733 → 0,0868`) e `Brier` (`0,01413 → 0,01596`) devido ao deslocamento artificial do *prior*. Caso a Etapa 03 adote subamostragem da classe majoritária para viabilizar modelos quânticos variacionais, deveremos aplicar **correção analítica de *prior* de Bayes/Elkan** às probabilidades preditas:
  $$\hat{p}_{\text{cal}}(x) = \frac{\pi_{\text{nat}}(1 - \pi_{\text{amostral}})\,\hat{p}_{\text{amostral}}(x)}{\pi_{\text{nat}}(1 - \pi_{\text{amostral}})\,\hat{p}_{\text{amostral}}(x) + (1 - \pi_{\text{nat}})\pi_{\text{amostral}}\,(1 - \hat{p}_{\text{amostral}}(x))}$$

![Curvas Precision-Recall e de calibração em validação natural](../../results/stage02/classical/curvas_pr_calibracao.png)

---

## 5. Análise Crítica da Viabilidade Quântica e Controles Não Lineares (`02.5`)

### 5.1. Formulação matemática e espectro do *Quantum Feature Map*

O mapeamento implementado projeta o vetor pré-processado $x \in \mathbb{R}^{27}$ em $n \in \{4, 6\}$ componentes principais ajustadas exclusivamente no treino, seguidas de compressão suave $\theta_i = 2\arctan(z_i / \sigma_{\text{train},i}) \in (-\pi, \pi)$ e codificação unitária de $L \in \{1, 2\}$ camadas:

$$|\psi(\theta)\rangle = \left(\prod_{i=0}^{n-2} \text{CNOT}_{i, i+1} \bigotimes_{i=0}^{n-1} R_Y(\theta_i)\right)^L |0\rangle^{\otimes n}, \qquad \phi_Q(x) = \Big(\langle Z_0 \rangle, \dots, \langle Z_{n-1} \rangle,\; \langle Z_0 Z_1 \rangle, \dots, \langle Z_{n-2} Z_{n-1} \rangle\Big) \in [-1, 1]^{2n-1}$$

Todas as 4 configurações (`4q/1L`, `4q/2L`, `6q/1L`, `6q/2L`) foram aprovadas nos 8 testes matemáticos em `PennyLane 0.45.1` (`default.qubit`, modo analítico `shots=None`), mantendo posto centrado completo (`7/7` para `4q` e `11/11` para `6q`) e variância PCA retida de **`57,15%` (`4q`)** e **`72,29%` (`6q`)**.

### 5.2. Escalabilidade computacional: *Feature Map* fixo vs. Circuito Variacional (VQC)

| Arquitetura | Portas (`RY`+`CNOT`) | Dimensão $\phi_Q$ | Medido `128` ex. | Medido `512` ex. | Medido `2.048` ex. | Projeção `10.000` ex. | Projeção `50.000` ex. | Correlação Máx. $\|\rho_{ij}\|$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4 qubits`, 1 camada** | 7 | 7 | 0,013 s | 0,049 s | **0,159 s** | **0,77 s** | **3,87 s** | 0,625 |
| **`4 qubits`, 2 camadas** | 14 | 7 | 0,018 s | 0,062 s | **0,229 s** | **1,12 s** | **5,60 s** | 0,873 |
| **`6 qubits`, 1 camada** | 11 | 11 | 0,022 s | 0,076 s | **0,255 s** | **1,25 s** | **6,23 s** | 0,685 |
| **`6 qubits`, 2 camadas** | 22 | 11 | 0,028 s | 0,086 s | **0,357 s** | **1,74 s** | **8,70 s** | 0,922 |

> [!TIP]
> **Implicação arquitetural decisiva para o projeto:** Graças ao *parameter broadcasting* em CPU statevector ($2^6 = 64$ amplitudes cabem integralmente em cache L1 da CPU, evitando latência PCIe de GPU), **extrair características quânticas determinísticas para `50.000` contratos custa menos de 9 segundos**. Em contrapartida, um classificador variacional quântico (VQC) treinado por *parameter-shift* com $P = 24$ pesos ao longo de $E = 50$ épocas exigiria $2 P E = 2.400\times$ mais execuções de circuito (~4 a 6 horas para `50.000` contratos). Isso sugere fortemente priorizar **Quantum Feature Maps / Quantum Extreme Learning / Híbridos com extração quântica estruturada + classificador clássico regularizado**, reservando pesos variacionais treináveis para subamostras controladas ou camadas compactas de adaptação!

![Benchmark computacional dos circuitos quânticos e projeção linear de escala](../../results/stage02/quantum/benchmark_quantico.png)

### 5.3. Análise crítica da integração preditiva e dos controles clássicos (`N = 2.048`)

Na comparação pareada sobre exatamente os mesmos `2.048` contratos de treino (`25` positivos) e `2.048` de validação (`29` positivos):
- **Clássico linear (`A_LogReg_Classico`, 27 features):** `ROC-AUC = 0,6693` | `AP = 0,0342`.
- **Quântico puro (`B_LogReg_Quantico_4q` / `6q`):** `ROC-AUC = 0,5953` (`4q`) e `0,5873` (`6q`). Os observáveis quânticos extraem sinal real acima do acaso (`0,50`), mas a compressão prévia `PCA` (`27 → 4/6` eixos) descarta parte da informação linear discriminativa, e com apenas `25` eventos positivos o vetor `6q` (`11` termos não lineares) sofre variância amostral sob regularização padrão ($C=1,0$).
- **Fusão Híbrida (`C_LogReg_Combinado_4q`, 34 features):** **`ROC-AUC = 0,6710`** | `AP = 0,0316` | **`F1(OOF) = 0,0555` (`Recall = 51,7%`)**, preservando integralmente o sinal clássico e estabilizando a fronteira de decisão OOF.
- **Controles Clássicos Não Lineares Pareados (`D_Controle_*` sobre os mesmos ângulos PCA):** Trigonométrico `4d` (`AUC = 0,6593`), Polinomial grau 2 `4d` (`AUC = 0,6644`) e **RBF aleatório `4d` (`AUC = 0,6834`, `F1 = 0,0540`, menor `LogLoss = 0,0724`)**.

**Interpretação científica honesta:**
1. Em amostra reduzida (`25` inadimplentes no treino), o erro-padrão de Hanley-McNeil do `ROC-AUC` gira em torno de $\pm 0,05$; portanto, as diferenças entre Clássico (`0,669`), Híbrido `4q` (`0,671`) e Controle RBF (`0,683`) estão dentro da banda de incerteza amostral.
2. O fato de o controle `RBF` igualar/superar o circuito em $N=2.048$ **valida o desenho metodológico rigoroso do estudo**: sem esse controle não linear clássico, seria fácil cair na armadilha comum na literatura de QML de atribuir à mecânica quântica um ganho advindo apenas da não linearidade suave após PCA.
3. Observou-se ainda que repetir exatamente a mesma porta $R_Y(\theta_i)$ na 2ª camada elevou a correlação máxima entre observáveis de `0,685` para `0,922` em `6q`; na Etapa 03, camadas adicionais devem alternar geradores não comutativos ($R_Y(\theta_i)$ seguido de $R_Z(\phi_i)$ ou escalonamento distinto por camada) para enriquecer o espectro de Fourier quântico sem redundância linear.

---

## 6. Deliberações Estratégicas Sugeridas ao Orientador (Rumo à Etapa 03)

Com todos os 5 critérios técnicos de viabilidade (`G1`–`G5`) comprovados, submetemos **3 decisões de desenho científico** para orientar a consolidação metodológica da Etapa 03:

1. **Escolha do Protocolo de Adaptação Temporal (sob o Cenário B comprovado):**
   - **Alternativa B.1 (Recomendada como eixo central — zero downloads extras, preserva 100% de `OOT` e `OOU`):** Avaliar **adaptação não supervisionada a *covariate shift*** na transição `2016 → 2018` (re-calibração/alinhamento dos parâmetros de pré-codificação angular $\theta_t(X_t)$ usando apenas covariáveis de concessão $X_t$, testando a hipótese de mitigação da saturação angular induzida pelo choque de juros de +100 bps) e contrastá-la com o choque exógeno `2019/COVID-19` (`OOU`), demonstrando teoricamente e empiricamente onde a adaptação sem rótulos funciona (`OOT`) e onde falha (`OOU`).
   - **Alternativa B.2 (Complementar no mesmo dataset):** Adicionar um protocolo de **atualização supervisionada com defasagem causal realista ($\ge 4$–$5$ trimestres)** para o choque tardio (`TRAIN 2016 + OOT 2018Q1` [maduro em meados de 2019] + correção de *prior* → avaliação exclusiva em `OOU 2019Q3–Q4`).
   - **Alternativa B.3 (Expansão de dados):** Extrair seletivamente a safra `2017` diretamente da base bruta institucional da Freddie Mac SFLLD para construir janelas trimestrais contíguas `2016–2020`.
2. **Escala Amostral e Arquitetura Híbrida na Etapa 03:**
   - Como o *Quantum Feature Map* de **6 qubits** leva apenas `~1,25 s` (`10k`) a `~6,2 s` (`50k`), propomos operar na Etapa 03 com **`25.000` a `50.000` contratos de treino** (ou amostragem estratificada com correção analítica de Bayes/Elkan), regularização $\ell_2$ (`C`) selecionada via validação cruzada temporal interna e fusão híbrida `[X_clássico, φ_Q(X)]` com rotações não comutativas (`RY` + `RZ`).
3. **Padrão Ouro de Comparação (Falsificabilidade):**
   - Manter obrigatoriamente ao lado dos modelos quânticos/híbridos não apenas `LogisticRegression` e `XGBoost`, mas também os **controles clássicos de características não lineares (`Random Fourier / RBF Features` e polinômios de mesma dimensão)**, garantindo que qualquer ganho reportado (em discriminação, calibração ou estabilidade sob *shift* temporal) seja cientificamente defensável em periódicos de alto impacto.
