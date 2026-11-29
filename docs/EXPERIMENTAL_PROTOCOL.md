# Protocolo Científico e Experimental Consolidado (`EXPERIMENTAL_PROTOCOL.md`)

**Projeto:** `QuantumCredit`  
**Versão:** `v1.0` (Etapa 03) · **Configuração associada:** [configs/stage03_experimental_protocol.json](../configs/stage03_experimental_protocol.json)  
**Estado:** `Aguardando homologação` *(somente será considerado congelado após aprovação formal pela conversa principal de planejamento científico; vedado iniciar a Etapa 04 antes da homologação).*

---

## 1. Perguntas de Pesquisa Definitivas

- **RQ1 (Equivalência e Expressividade Quântica):** A arquitetura quântica não comutativa de 2 camadas (`QFM_NC_2L`) produz representações com informação preditiva complementar à base linear clássica e distinta de controles clássicos de igual orçamento dimensional (`RBF`, polinômios/trigonometria e o equivalente trigonométrico exato do circuito de 1 camada)?
- **RQ2 (Codificação Angular Adaptativa Causal):** Sob mudança distribucional prospectiva (`TRAIN 2016 → OOT 2018Q2–Q4` e `OOU 2019Q1–Q4`), estimar os momentos da codificação angular de forma causal e suavizada sobre covariáveis históricas anteriores (`E2`) reduz a saturação angular de $\arctan$ e melhora discriminação (`Average Precision`) ou qualidade probabilística (`Brier Score`) em relação à codificação estática (`E0`)?
- **RQ3 (Preservação vs. Perda de Informação Financeira):** O amortecimento em região de confiança ($\alpha \in (0, 1)$ em `E2`) evita a perda de sinal macroeconômico absoluto que ocorreria sob recentragem integral irrestrita ($\alpha = 1$ em `E1`)?
- **RQ4 (Limites Estruturais entre Adaptação de Representação e Recalibração Supervisionada Defasada):** Qual a diferença empírica entre adaptar apenas a representação de covariáveis ($X_t$) e incorporar atualização supervisionada complementar com rótulos maduros defasados (`OOT 2018Q1` aplicado a `OOU 2019Q3–Q4`), reconhecendo a ausência de desfechos observados da própria crise de 2020 no momento da decisão?

---

## 2. Hipóteses Falsificáveis

Cada hipótese possui critério objetivo de refutação ($H_0$):

- **H1 (Efeito de Saturação e Estabilidade de Observáveis):** Deslocamentos nas covariáveis entre `2016` e `2018/2019` reduzem o gradiente angular médio $\bar{\kappa}(\theta) = \mathbb{E}[2/(1+z^2)]$ sob codificação estática `E0`, enquanto a codificação causal suavizada `E2` preserva maior gradiente angular efetivo mantendo deslocamento limitado nos observáveis.
  - *Critério de falsificação:* Refutada se $\bar{\kappa}_{E2} \le \bar{\kappa}_{E0}$ ou se a variância dos observáveis colapsar em `OOT`/`OOU`.
- **H2 (Efeito Principal da Adaptação Causal — Fator A: `M2 vs M1` e `M4 vs M3`):** Em avaliação prospectiva conservadora (`OOT 2018Q2–Q4`), o alinhamento causal suavizado `E2` não degrada e melhora significativamente `Average Precision` ou `Brier Score` (IC 95% via bootstrap pareado excluindo zero) frente à versão estática correspondente.
  - *Critério de falsificação:* Refutada se $\Delta \text{AP} \le 0$ e $\Delta \text{Brier} \ge 0$ (ou intervalos de confiança de 95% incluírem zero / apontarem degradação por perda de nível financeiro absoluto).
- **H3 (Contribuição da Representação Híbrida Não Comutativa — Fator B: `M3 vs M1` e `M4 vs M2`, e contraste contra controles `R4`–`R7`):** Concatenar o vetor `QFM_NC_2L` às variáveis de concessão melhora `Average Precision` ou `Brier Score` em relação ao modelo linear clássico puro (`M1`/`M2`) e ao circuito sem emaranhamento (`R7`) / equivalente clássico 1L (`R6`).
  - *Critério de falsificação:* Refutada se `M3/M4` não superarem estatisticamente `M1/M2`, `R6` ou os controles clássicos iso-dimensionais `R4 (RBF)` / `R5 (Poly/Trig)`.
- **H4 (Insuficiência da Adaptação Não Supervisionada sob Choque Condicional Severo):** Nas coortes `OOU 2019Q2–Q4` (onde a prevalência salta de `1,37%` para `3,92%–6,60%`), nem a adaptação não supervisionada de representação (`M2`/`M4`) nem a recalibração supervisionada pré-crise (`2018Q1`) eliminam o erro sistemático de *Calibration Intercept*, comprovando empiricamente a fronteira teórica entre adaptação de covariáveis e choques exógenos posteriores à concessão.
  - *Critério de falsificação:* Refutada apenas se o $|\text{Calibration Intercept}|$ em `2019Q3–Q4` permanecer próximo de zero sem acesso a rótulos contemporâneos de 2020.

---

## 3. Contribuição Científica Pretendida

Sem reivindicar superioridade quântica nem originalidade especulativa, o trabalho busca oferecer **três contribuições metodológicas e empíricas auditáveis**:
1. **Demonstração algébrica e experimental de controles clássicos exatos e iso-dimensionais para QML em crédito:** prova formal de que o circuito padrão de 1 camada (`RY` + cascata `CNOT` + `Z/ZZ`) é analiticamente idêntico a produtos cumulativos de cossenos (cegos ao sinal das variáveis financeiras) e proposição da arquitetura não comutativa `QFM_NC_2L` com visibilidade comprovada de todas as fases `RZ`.
2. **Formulação da Codificação Angular Adaptativa Suavizada e Causalmente Restrita (`E2`):** adaptação inspirada em *Test-Time Adaptation* tabular, mas projetada especificamente para evitar tanto a saturação trigonométrica de $\arctan$ quanto a destruição de sinais macroeconômicos absolutos, respeitando rigorosamente a latência de 12 meses dos rótulos.
3. **Avaliação longitudinal pareada em larga escala (`FM12 Red`, `1,47M` contratos):** separação limpa entre validação retrospectiva (`OOS 2016`), generalização prospectiva conservadora (`OOT 2018Q2–Q4`) e regime de choque (`OOU 2019Q1–Q4`), com decomposição explícita entre discriminação (`AP`) e calibração (`Brier`, *Intercept*, *Slope*).

---

## 4. Formulação Matemática Completa

### 4.1. Subespaço base ajustado exclusivamente no treinamento (`TRAIN`)
Seja $x \in \mathbb{R}^{d_{\text{raw}}}$ o vetor dos 28 atributos elegíveis na concessão e $\tilde{x} = T_{\text{train}}(x) \in \mathbb{R}^{d}$ a saída do pré-processador ajustado exclusivamente nos dados de treino (imputação mediana numérica + `StandardScaler`, imputação modal categórica + `OneHotEncoder`). A projeção linear ortogonal fixa de treino para $n$ dimensões é:
$$u(x) = W_{\text{PCA}}^\top \tilde{x} \in \mathbb{R}^n, \qquad \mu_0 = \mathbb{E}_{\text{train}}[u] = \mathbf{0}, \quad \sigma_0 = \sqrt{\text{Var}_{\text{train}}(u)} \in \mathbb{R}_+^n$$

### 4.2. Regimes de Codificação Angular (`E0`, `E1`, `E2` e sensibilidade `E3`)
Para avaliar exemplos de um período $t$, seja $\mathcal{H}_{<t}$ o conjunto de **covariáveis historicamente disponíveis de períodos estritamente anteriores a $t$** (sem consultar nenhum rótulo $y$), com média empírica $\hat{\mu}_{\mathcal{H}}$ e desvio-padrão $\hat{\sigma}_{\mathcal{H}}$ no espaço projetado $u$:

1. **Estática (`E0`):**
   $$z^{(0)}(u) = \frac{u - \mu_0}{\sigma_0}, \qquad \theta^{(0)}(u) = 2\arctan\!\left(\frac{z^{(0)}(u)}{s}\right)$$
2. **Adaptativa Histórica Plena (`E1`, $\alpha = 1$ sem truncamento):**
   $$z^{(1)}(u) = \frac{u - \hat{\mu}_{\mathcal{H}}}{\hat{\sigma}_{\mathcal{H}}}, \qquad \theta^{(1)}(u) = 2\arctan\!\left(\frac{z^{(1)}(u)}{s}\right)$$
3. **Adaptativa Histórica Suavizada e Limitada (`E2` — Formulação Principal, $\alpha \in (0, 1)$):**
   $$\delta_\mu = \operatorname{clip}\!\left(\frac{\hat{\mu}_{\mathcal{H}} - \mu_0}{\sigma_0},\; -\Delta_{\max},\; +\Delta_{\max}\right), \qquad \mu_{\text{eff}}(\alpha) = \mu_0 + \alpha\,\sigma_0 \odot \delta_\mu$$
   $$\rho_\sigma = \operatorname{clip}\!\left(\frac{\hat{\sigma}_{\mathcal{H}}}{\sigma_0},\; \frac{1}{r_{\max}},\; r_{\max}\right), \qquad \sigma_{\text{eff}}(\alpha) = \sigma_0 \odot \exp\!\big(\alpha \ln \rho_\sigma\big)$$
   $$z^{(\alpha)}(u) = \frac{u - \mu_{\text{eff}}(\alpha)}{\sigma_{\text{eff}}(\alpha)}, \qquad \theta^{(\alpha)}(u) = 2\arctan\!\left(\frac{z^{(\alpha)}(u)}{s}\right)$$
   onde $s = 1,0$, $\Delta_{\max} = 1,5$, $r_{\max} = 1,5$ e $\alpha \in \{0,25;\, 0,50;\, 0,75\}$ é selecionado exclusivamente via validação interna em `TRAIN`.
4. **Sensibilidade Transdutiva em Lote (`E3` — reportada separadamente):** idêntica a `E2`, porém calculando $(\hat{\mu}, \hat{\sigma})$ sobre o lote contemporâneo não rotulado $\mathcal{B}_t$. **Caracterizada explicitamente como avaliação transdutiva em lote, jamais confundida com escoragem individual prospectiva em tempo real.**

### 4.3. Demonstração da Equivalência Clássica Exata do Circuito de 1 Camada (`03.2`)
Para o circuito inicial da Etapa 02, $|\psi_{\text{1L}}(\theta)\rangle = \text{CNOT}_{n-2,n-1}\cdots\text{CNOT}_{0,1}\big(\bigotimes_{j=0}^{n-1} R_Y(\theta_j)|0\rangle\big)$:
Pelas identidades de conjugação de Clifford no quadro de Heisenberg ($\text{CNOT}_{c,t}^\dagger Z_c \text{CNOT}_{c,t} = Z_c$ e $\text{CNOT}_{c,t}^\dagger Z_t \text{CNOT}_{c,t} = Z_c Z_t$), a propagação reversa de $Z_i$ através da cascata linear acumula todas as matrizes $Z_j$ até o fio $0$:
$$U_{\text{CNOT}}^\dagger Z_i U_{\text{CNOT}} = \prod_{j=0}^{i} Z_j \implies \mathbb{E}[Z_i] = \prod_{j=0}^{i} \langle 0 | R_Y^\dagger(\theta_j) Z_j R_Y(\theta_j) | 0 \rangle = \prod_{j=0}^{i} \cos(\theta_j)$$
Para o correlador vizinho $Z_i Z_{i+1}$, os fatores $Z_0 \cdots Z_i$ cancelam-se ($Z_j^2 = I$):
$$U_{\text{CNOT}}^\dagger (Z_i Z_{i+1}) U_{\text{CNOT}} = \left(\prod_{j=0}^{i} Z_j\right)\left(\prod_{j=0}^{i+1} Z_j\right) = Z_{i+1} \implies \mathbb{E}[Z_i Z_{i+1}] = \cos(\theta_{i+1})$$
*Validação numérica (`tests/test_stage03_protocol.py`):* erro máximo de $5,55 \times 10^{-16}$ (`4q`) e $6,66 \times 10^{-16}$ (`6q`), confirmando que esse circuito é estritamente par ($\phi(-\theta) = \phi(\theta)$, cego ao sinal) e classicamente trivial.

---

## 5. Arquiteturas Quânticas Candidatas

### 5.1. Arquitetura Principal Recomendada: `QFM_NC_2L` (`4` e `6` qubits)
Projetada para superar as duas falhas estruturais do circuito de 1 camada (cegueira de sinal e comutatividade trivial) mantendo **exatamente o mesmo orçamento dimensional de saída ($2n - 1$)** e **leitura em base única $Z$**:
1. **Codificação sensível ao sinal:** $\bigotimes_{i=0}^{n-1} R_Y(\theta_i + \frac{\pi}{4})$ sobre $|0\rangle^{\otimes n}$ (como $\cos(\theta + \pi/4) = \frac{1}{\sqrt{2}}(\cos\theta - \sin\theta)$, introduz componentes pares e ímpares simultâneas).
2. **1º Anel de Emaranhamento:** $\prod_{i=0}^{n-1} \text{CNOT}_{i,\, (i+1)\bmod n}$.
3. **Camada de Fase Cruzada Visível:** $\bigotimes_{i=0}^{n-1} R_Z(\theta_{(i+1)\bmod n})$.
4. **Misturador Não Comutativo (Re-uploading):** $\bigotimes_{i=0}^{n-1} R_X(\theta_i)$ (como $[R_Z, R_X] \neq 0$, converte as fases relativas acumuladas pelas portas `CNOT` + `RZ` diretamente em amplitudes observáveis no eixo $Z$; ablação local comprovou impacto médio $\|\Delta\phi\|_2 = 0,645$ ao remover `RZ` em `6q`, garantindo **zero fases invisíveis**).
5. **2º Anel Deslocado de Emaranhamento:** $\prod_{i=0}^{n-1} \text{CNOT}_{(i+1)\bmod n,\, (i+2)\bmod n}$.
6. **Observáveis Comutativos ($2n - 1$):** $\phi_{\text{NC}}(\theta) = (\langle Z_0\rangle, \dots, \langle Z_{n-1}\rangle, \langle Z_0 Z_1\rangle, \dots, \langle Z_{n-2} Z_{n-1}\rangle) \in [-1, 1]^{2n-1}$.

- **Prioridade de largura (validada empiricamente em `03.7`):** **`6 qubits` (11 observáveis, 30 portas — arquitetura principal: retém `72,46%` da variância PCA, atinge a menor correlação máxima entre observáveis em dados reais `0,4865` e transforma `50.000` contratos em `3,71 s`)** e **`4 qubits` (7 observáveis, 20 portas — ablação compacta: `1,86 s` para `50.000` contratos)**. A arquitetura de **`8 qubits`** (15 observáveis, 40 portas), testada no benchmark `03.7`, não será expandida na matriz fatorial principal porque elevou o tempo em `2,74×` (`10,17 s` em `50k`), aumentou a colinearidade máxima entre observáveis (`0,6706` vs. `0,4865` em `6q`) e reduziu a variância média dos observáveis (`0,0479` vs. `0,0553` em `6q` e `0,0826` em `4q`, sinalizando início de concentração no espaço de Hilbert).

---

## 6. Matriz Definitiva de Modelos e Baselines

### 6.1. Desenho Fatorial Principal $2 \times 2$ (Mesmos Exemplos, Folds e Seleção de Hiperparâmetros)

| Código | Fator Representação | Fator Adaptação Temporal | Especificação Exata |
|---|---|---|---|
| **`M1`** | Clássica Linear (`27` dims pós-OHE) | Estática (`E0`) | Atributos de concessão padronizados no treino + `LogisticRegression` ($\ell_2$ ajustado em CV interna de `TRAIN`) |
| **`M2`** | Clássica Linear (`27` dims pós-OHE) | Adaptativa Causal (`E2`) | Atributos numéricos com alinhamento causal suavizado $(\mu_{\text{eff}}, \sigma_{\text{eff}})$ em $\mathcal{H}_{<t}$ + `LogisticRegression` ($\ell_2$) |
| **`M3`** | Híbrida `[Clássica, QFM_NC_2L]` | Estática (`E0`) | Concatenação das features de `M1` com $\phi_{\text{NC}}(\theta^{(0)}(x))$ (`6q` principal; `4q` ablação) + `LogisticRegression` ($\ell_2$) |
| **`M4`** | Híbrida `[Clássica, QFM_NC_2L]` | Adaptativa Causal (`E2`) | Concatenação das features com $\phi_{\text{NC}}(\theta^{(\alpha)}(x))$ estimado em $\mathcal{H}_{<t}$ + `LogisticRegression` ($\ell_2$) |

### 6.2. Referências e Controles Justificados (Conjunto Enxuto para Evitar Explosão Experimental)

| Código | Modelo / Controle | Orçamento Dimensional | Justificativa Científica da Permanência no Protocolo |
|---|---|---|---|
| **`R0`** | `DummyClassifier` (*prior* de `TRAIN`) | 0 | Linha de base mínima obrigatória para `AP` e `Brier Skill Score` histórico. |
| **`R1`** | `XGBoost` (Estático e Adaptativo `E2`) | 27 | Referência não linear tabular estado da arte em *credit scoring* (Gardner et al., 2023). |
| **`R2`** | `PCA` Linear sem circuito (`6d`) | $n$ | Isola a perda de informação causada puramente pela compressão linear $27 \to n$. |
| **`R3`** | `QFM_NC_2L` Isolado (sem ramo clássico) | $2n - 1$ | Quantifica o sinal contido exclusivamente nos observáveis quânticos. |
| **`R4`** | Clássico + `RBFSampler` Iso-dimensional | $27 + (2n - 1)$ | Controle essencial de expansão de kernel clássico com **exatamente o mesmo número de features** de `M3`/`M4`. |
| **`R5`** | Clássico + Polinomial/Trigonométrico Iso-dim. | $27 + (2n - 1)$ | Testa se harmônicos trigonométricos clássicos simples reproduzem `QFM_NC_2L`. |
| **`R6`** | Clássico + Equivalente Exato 1L ($\prod\cos\theta_j$) | $27 + (2n - 1)$ | Controle matemático exato da Tarefa `03.2` (isola ganho da não comutatividade frente ao circuito legado). |
| **`R7`** | Clássico + `QFM_NC_Prod` (Sem Emaranhamento) | $27 + (2n - 1)$ | Mesmas portas `RY`, `RZ`, `RX` sem `CNOT`: isola estritamente a contribuição do **emaranhamento quântico**. |

---

## 7. Estratégia de Amostragem e Validação Cruzada Sem Vazamento (`03.4`)

1. **Tamanhos de amostra primários (prevalência natural, sem limitar positivos):**
   - **`25.000` contratos** e **`50.000` contratos** amostrados de forma reprodutível a partir de `TRAIN`, além da avaliação do **conjunto completo de desenvolvimento de `TRAIN` (`191.072` contratos em `2016Q1–Q3` / `263.029` no treino final)** caso o benchmark `03.7` confirme tempo de transformação em 50k compatível (`< 60 s`).
2. **Prevalência natural intocada nas avaliações:** Todos os conjuntos de validação interna e avaliação final (`OOS`, `OOT`, `OOU`) preservam 100% da prevalência natural.
3. **Experimento auxiliar de enriquecimento com correção de *prior*:** Avaliado apenas como ablação controlada (`5%` de positivos no subconjunto de ajuste), aplicando obrigatoriamente a **correção analítica de Bayes/Elkan** ($\pi_{\text{amostral}} \to \pi_{\text{nat, treino}}$) e verificando calibração (Platt/isotônica, se necessário) em partição interna independente de `TRAIN` nunca usada no treino dos pesos.
4. **Correção do pipeline de validação cruzada:** Todos os transformadores (`SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `PCA`, `AdaptiveAngularEncoder` e padronizador pós-circuito) são encapsulados em `sklearn.pipeline.Pipeline` (`src/stage03.py`) e ajustados **estritamente dentro de cada fold** durante seleção de hiperparâmetros ($C \in \{0.01, 0.1, 1.0, 10.0\}$, $\alpha \in \{0.25, 0.50, 0.75\}$) e definição de limiar OOF.
5. **Natureza da validação interna de 2016:** A divisão `2016Q1–Q3 → 2016Q4` é explicitamente registrada como **desenvolvimento retrospectivo ordenado** (já que rótulos de 12m de `2016Q1–Q3` ainda não estavam maduros em `2016Q4`), jamais como simulação prospectiva em tempo real.

---

## 8. Cronologia das Coortes e Protocolo Temporal (`03.5`)

### 8.1. Disponibilidade temporal do modelo base (`TRAIN` 2016 completo)
- Última concessão em `TRAIN`: `31/12/2016` (`2016Q4`).
- Fechamento da janela de 12 meses: `31/12/2017`.
- **Disponibilidade sob hipótese de lag zero:** **`01/01/2018`** (habilita avaliar `2018Q1` apenas como análise de sensibilidade de lag zero).
- **Disponibilidade sob hipótese conservadora (+1 trimestre de lag operacional):** **`01/04/2018`** → define **`OOT 2018Q2–2018Q4` (`321.083` contratos) como o cenário prospectivo conservador principal**!

### 8.2. Papel formal de cada partição e janela de referência histórica ($\mathcal{H}_{<t}$)

| Cenário / Coorte Avaliada | Classificação Metodológica | Covariáveis Históricas Permitidas em `E2` ($\mathcal{H}_{<t}$) | Rótulos Supervisionados Permitidos |
|---|---|---|---|
| **`OOS` (`2016Q1–Q4`)** | Referência retrospectiva contemporânea *(não prospectiva)* | Apenas estatísticas de `TRAIN` (`E0` = `E2`) | `TRAIN (2016)` |
| **`OOT` Sensibilidade (`2018Q1`)** | Sensibilidade prospectiva sob hipótese de *lag zero* | `TRAIN (2016Q4)` *(sem dados de 2017 no dataset)* | `TRAIN (2016)` |
| **`OOT` Principal (`2018Q2–Q4`)** | **Avaliação prospectiva conservadora principal** | Para cada trimestre $q \in \{\text{18Q2}, \text{18Q3}, \text{18Q4}\}$, covariáveis não rotuladas do trimestre imediatamente anterior $q - 1$ (`18Q1` p/ `18Q2`; `18Q2` p/ `18Q3`; `18Q3` p/ `18Q4`) | `TRAIN (2016)` |
| **`OOU` Completo (`2019Q1–Q4`)** | Avaliação prospectiva sob mudança severa de regime (2019→2020) | Para `19Q1`: `OOT 18Q4`; para `19Q2..19Q4`: covariáveis não rotuladas de $q - 1$ (`19Q1..19Q3`) | `TRAIN (2016)` |
| **`OOU` Recalibração Defasada (`2019Q3–Q4`)** | **Experimento complementar de atualização supervisionada com desfechos maduros** | Covariáveis de $q - 1$ (`19Q2` p/ `19Q3`; `19Q3` p/ `19Q4`) | `TRAIN (2016)` **+ `OOT 2018Q1`** *(cujos 12m fecharam em `31/03/2019`, maduros em `01/07/2019` com 1T de lag)* |

> **Regras inegociáveis do protocolo temporal:**
> 1. Nenhuma coorte é jamais usada simultaneamente para ajuste (mesmo não supervisionado em `E2`) e avaliação no protocolo prospectivo principal.
> 2. A variante transdutiva (`E3`, que usa estatísticas marginais não rotuladas do próprio trimestre avaliado) será reportada em tabela separada de análise de sensibilidade, nunca misturada à avaliação prospectiva individual.
> 3. Na atualização supervisionada complementar (`TRAIN 2016 + OOT 2018Q1 → OOU 2019Q3–Q4`), registra-se expressamente que **os rótulos disponíveis em jul/2019 refletem o regime econômico de 2018–mar/2019 e NÃO contêm nenhum desfecho da crise de 2020**, avaliando-se portanto recalibração pré-choque e não aprendizagem pós-choque.

---

## 9. Registro Explícito de Exposição Prévia das Partições de Teste

Em conformidade com as boas práticas de transparência científica:
- As partições `OOS`, `OOT` e `OOU` **não permaneceram cegas quanto às suas estatísticas descritivas agregadas**: durante as Tarefas `02.1`–`02.3`, foram inspecionados tamanhos amostrais, contagens de colunas (incluindo a detecção e remoção de `servicer_*` em `OOU`), prevalências trimestrais de `DFlag` e quantis marginais dos atributos de concessão.
- Em contrapartida, **nenhum modelo preditivo, hiperparâmetro, peso, limiar ou arquitetura foi ou será treinado, ajustado ou selecionado consultando predições ou rótulos de `OOS`, `OOT` ou `OOU`** antes da execução única e congelada da Etapa 04+.

---

## 10. Métricas Primárias, Secundárias e Efeito da Prevalência (`03.6`)

### 10.1. Métricas Primárias (Co-primárias)
1. **`Average Precision` (`AP`):** área sob a curva Precision-Recall; métrica primária de discriminação de eventos raros.
2. **`Brier Score` ($\frac{1}{N}\sum_i (y_i - \hat{p}_i)^2$):** regra de escoragem estritamente própria (*strictly proper scoring rule*) que avalia simultaneamente calibração e refinamento probabilístico.

### 10.2. Métricas Complementares Obrigatórias
- **Discriminação e verossimilhança:** `ROC-AUC`, `Log Loss`, `Precision` e `Recall` no limiar OOF derivado exclusivamente em `TRAIN`.
- **Decomposição de calibração (Van Calster et al., 2019):** `Calibration-in-the-Large Intercept` ($\alpha_{\text{cal}}$, ideal $= 0$), `Calibration Slope` ($\beta_{\text{cal}}$, ideal $= 1$), curvas de calibração por quantis e **`Brier Skill Score` (`BSS`)** calculado contra duas referências explícitas: (i) climatologia histórica fixa de `TRAIN` ($\pi_{2016} = 0,011527$), e (ii) climatologia intrínseca da coorte avaliada ($\bar{y}_c$).
- **Mudança distribucional:** `PSI` (*Population Stability Index*), distância de `Wasserstein-1` e estatística `Kolmogorov-Smirnov` entre `TRAIN` e cada coorte alvo (tanto em $u(X)$ quanto nos observáveis $\phi_Q$).
- **Custo e recursos:** tempo de parede (treino/transformação/inferência), pico de RAM (`RSS MiB`), número de qubits, portas, profundidade e backend/dispositivo.

### 10.3. Cuidado na comparação entre coortes com prevalências distintas
Como a linha de base aleatória do `AP` é igual à prevalência positiva da coorte ($\pi_{\text{OOS}} = 1,16\%$, $\pi_{\text{OOT}} = 1,37\%$, $\pi_{\text{OOU}} = 4,95\%$) e a escala absoluta do `Brier Score` também cresce quase linearmente com $\pi(1 - \pi)$, **nunca se deve interpretar um aumento bruto de `AP` em `OOU` como melhora do modelo, nem um aumento bruto de `Brier` em `OOU` apenas como piora de discriminação**. Todas as inferências principais serão **pareadas dentro de cada coorte** ($\Delta\text{AP}_{m_1, m_2}^{(c)}$ e $\Delta\text{Brier}_{m_1, m_2}^{(c)}$) e acompanhadas de `AP / \pi_c` (*lift* sobre o acaso) e `BSS`.

---

## 11. Métodos Estatísticos e Inferência Pareada

1. **Comparações pareadas intra-coorte:** Todos os modelos avaliam exatamente os mesmos contratos $i = 1, \dots, N_c$ de cada coorte $c$.
2. **Bootstrap pareado estratificado por trimestre × classe ($B = 2.000$ réplicas):** Em cada réplica $b$, reamostram-se com reposição os índices dentro de cada estrato `(trimestre_concessao, DFlag)`, preservando a estrutura temporal trimestral e a contagem de eventos raros, estimando o IC percentílico de 95% para $\Delta\text{AP} = \text{AP}(B) - \text{AP}(A)$ e $\Delta\text{Brier} = \text{Brier}(B) - \text{Brier}(A)$, além de *block bootstrap* por trimestre/sub-blocos cronológicos de `Loanref` para verificar sensibilidade à dependência serial intra-trimestre.
3. **Controle de multiplicidade:** Nas 4 comparações fatoriais centrais (`M2 vs M1`, `M4 vs M3`, `M3 vs M1`, `M4 vs R4_RBF`), aplica-se o procedimento sequencial de **Holm-Bonferroni** ($\alpha_{\text{FWER}} = 0,05$).
4. **Papel das múltiplas sementes (`5` sementes `[202603..202643]`):** Utilizadas exclusivamente para quantificar **estabilidade numérica/amostral do algoritmo de treino** (ex.: subamostragem de 25k/50k ou inicialização de `RBFSampler`/`XGBoost`). **Repetições com sementes distintas sobre a mesma população NÃO serão tratadas como amostras independentes em testes *t* ingênuos.**

---

## 12. Critérios de Seleção de Hiperparâmetros e Modelos

- Toda seleção de hiperparâmetros ($C \in \{0.01, 0.1, 1.0, 10.0\}$ na `LogisticRegression`, regularização do `XGBoost`, amortecimento $\alpha \in \{0.25, 0.50, 0.75\}$ em `E2`) ocorrerá **exclusivamente dentro de `TRAIN` (2016)** usando validação temporal interna (`2016Q1–Q2 → 2016Q3` e `2016Q1–Q3 → 2016Q4`) e validação cruzada estratificada com pipeline livre de vazamento.
- Critério objetivo primário de seleção: maior `Average Precision` na validação interna de `TRAIN`, sujeito a não degradar o `Brier Score` além de `0,0002` frente ao melhor candidato da mesma família.
- **Proibição absoluta:** Nenhum hiperparâmetro ou escolha entre `4q` e `6q` será alterado após observar resultados em `OOS`, `OOT` ou `OOU`.

---

## 13. Plano Enxuto de Experimentos e Ablações (Etapas Futuras Autorizadas)

1. **Bloco Principal (Fatorial $2 \times 2$):** `M1`, `M2`, `M3`, `M4` (com `QFM_NC_2L` `6q` em `50.000` contratos naturais de `TRAIN` — e `25.000` para curva de escala).
2. **Bloco de Controles Obrigatórios:** `R0 (Dummy)`, `R1 (XGBoost)`, `R4 (Clássico + RBF 11d)`, `R5 (Clássico + Poly/Trig 11d)`, `R6 (Clássico + Exato 1L)` e `R7 (Clássico + QFM_NC_Prod sem emaranhamento)`.
3. **Bloco de Sensibilidade Focado:** (i) `4q` vs `6q`; (ii) `E0` ($\alpha=0$) vs `E2` ($\alpha^*$) vs `E1` ($\alpha=1$) vs `E3` (transdutivo); (iii) atualização supervisionada defasada `TRAIN + 2018Q1` avaliada exclusivamente em `OOU 2019Q3–Q4`.

---

## 14. Ameaças à Validade e Salvaguardas

- **Validade Interna:** Vazamento pós-concessão (`servicer_*` em `OOU`) neutralizado na origem; vazamento em CV eliminado por pipelines `sklearn` ajustados intra-fold.
- **Validade de Construto:** *Concept drift* **não** será inferido apenas por variações marginais ou de prevalência; mudanças observadas em `OOU` (2019→2020) serão descritas como compatíveis com o choque macroeconômico do período pandêmico, **sem afirmação de identificação causal econométrica isolada**.
- **Validade Externa (*Reject Inference*):** Assim como apontado por Mushava & Murray (2024), o dataset contém apenas financiamentos aprovados (*approved loans*), não abrangendo candidatos recusados (*through-the-door population*).

---

## 15. Critérios Prévios de Interpretação e Tratamento de Resultados Negativos

Resultados nulos ou negativos são previstos e serão reportados integralmente sem *cherry-picking*:
- **Caso 1 (`M4 > M3` e `M4 > R4_RBF` com IC 95% > 0):** Evidência favorável à codificação angular adaptativa híbrida sob o recorte estudado (ainda sem alegar vantagem quântica assintótica).
- **Caso 2 (`M4 ≈ R4_RBF > M1`):** A representação não linear adaptativa auxilia sob *shift*, mas o benefício decorre da expansão não linear adaptativa geral e não especificamente da estrutura quântica — achado metodológico relevante de desmistificação (*dequantization benchmark*).
- **Caso 3 (`E2` supera `E1`, mas empata com `E0`):** Confirma que recentragem irrestrita (`E1`) destrói informação financeira absoluta, mesmo que o ganho da adaptação suavizada seja neutro.
- **Caso 4 (`M1` / `XGBoost` superam todos os híbridos):** Confirma a suficiência de modelos tabulares clássicos neste regime de crédito e delimita rigorosamente as limitações práticas de embeddings quânticos baseados em redução `PCA`.

---

## 16. Orçamento Computacional e Benchmark Real de Escala no Google Colab (`03.7`)

Executado e validado no Google Colab da conta do usuário em `2026-11-29T02:09:45Z` (`main@70f5e6a`, PennyLane `0.45.1` CPU statevector analítico, semente `202603`, exclusivamente sobre `TRAIN` — ver [benchmark_escala_25k_50k.csv](../results/stage03/protocol_validation/benchmark_escala_25k_50k.csv) e [benchmark_escala_stage03.png](../results/stage03/protocol_validation/benchmark_escala_stage03.png)):

| Arquitetura | Qubits | Portas | Saídas | Contratos Reais Medidos (`TRAIN`) | Tempo Medido (s) | Custo / 1.000 Ex. (s) | RSS Pico (MiB) | Variância Média Observáveis | Colunas Constantes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `QFM_1L_Legacy` | 4 | 7 | 7 | 25.000 | 0,5862 | 0,0234 | 911,3 | 0,1933 | 0 |
| `QFM_1L_Legacy` | 4 | 7 | 7 | 50.000 | 1,1568 | 0,0231 | 911,3 | 0,1929 | 0 |
| `QFM_NC_2L` | **4** | 20 | 7 | **25.000** | **1,0048** | 0,0402 | 905,8 | 0,0828 | 0 |
| `QFM_NC_2L` | **4** | 20 | 7 | **50.000** | **1,8559** | 0,0371 | 911,2 | 0,0826 | 0 |
| `QFM_1L_Legacy` | 6 | 11 | 11 | 25.000 | 1,1846 | 0,0474 | 956,2 | 0,1722 | 0 |
| `QFM_1L_Legacy` | 6 | 11 | 11 | 50.000 | 2,3058 | 0,0461 | 956,2 | 0,1719 | 0 |
| `QFM_NC_2L` | **6** | 30 | 11 | **25.000** | **1,8503** | 0,0740 | 911,6 | 0,0554 | 0 |
| `QFM_NC_2L` | **6** | 30 | 11 | **50.000** | **3,7108** | 0,0742 | 911,7 | 0,0553 | 0 |
| `QFM_NC_2L` | **6** | 30 | 11 | **191.072 *(dev completo)*** | **14,1952** | 0,0743 | **940,2** | 0,0556 | 0 |
| `QFM_NC_2L` | 8 | 40 | 15 | 25.000 | 5,1408 | 0,2056 | 956,3 | 0,0480 | 0 |
| `QFM_NC_2L` | 8 | 40 | 15 | 50.000 | 10,1741 | 0,2035 | 956,5 | 0,0479 | 0 |

- **Conclusão operacional para a Etapa 04:** Como a transformação de todos os `191.072` contratos de desenvolvimento de `TRAIN` em `6 qubits` levou apenas **`14,20 segundos`** com pico de RAM inferior a **`1 GiB`**, o protocolo definitivo poderá avaliar tanto as curvas de `25.000` e `50.000` contratos quanto o **conjunto `TRAIN` integral (`263.029` contratos)** sem risco de timeout no Google Colab.
