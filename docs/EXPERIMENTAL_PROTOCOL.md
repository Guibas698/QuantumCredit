# Protocolo Científico e Experimental Consolidado (`EXPERIMENTAL_PROTOCOL.md`)

**Projeto:** `QuantumCredit`  
**Versão:** `v1.1` (Tarefa `03.9` — homologação e congelamento) · substitui a `v1.0` (Tarefa `03.8`)  
**Configuração associada:** [configs/stage03_experimental_protocol.json](../configs/stage03_experimental_protocol.json) · **Manifesto de integridade:** [configs/stage03_protocol_freeze_manifest.json](../configs/stage03_protocol_freeze_manifest.json)  
**Implementação de referência:** [src/stage03.py](../src/stage03.py) (inalterado desde a validação no Colab em `70f5e6a`) + [src/stage03_frozen_protocol.py](../src/stage03_frozen_protocol.py) (componentes da `v1.1`)  
**Estado:** `Congelado (v1.1)` — **condicionado à confirmação final da conversa principal**. A Etapa 04 não é iniciada automaticamente.

> [!IMPORTANT]
> **Regra de congelamento:** arquitetura, hipóteses, contrastes, métricas, amostragem, sementes, regra de derivação das margens e critérios de interpretação ficam fixados **antes de qualquer consulta a métricas preditivas de `OOS`, `OOT` ou `OOU`**. Até a data do congelamento, nenhuma métrica preditiva dessas partições foi calculada. Qualquer alteração posterior exige nova versão do protocolo, registro em [DECISIONS.md](DECISIONS.md) e justificativa independente dos resultados externos; análises não previstas aqui serão rotuladas como **exploratórias (post hoc)**.

### Alterações da `v1.0` para a `v1.1` (ajustes obrigatórios da conversa principal)

| # | Ajuste | Onde |
|---|---|---|
| 1 | Versões estáticas **e** adaptativas de RBF, polinomial, equivalente 1L e circuito sem emaranhamento, com orçamento dimensional e condições equivalentes | Seções 6.2–6.4 |
| 2 | Contraste de interação $(M4 - M3) - (M2 - M1)$ com sentido definido para métricas de maximização e minimização | Seção 11.2 |
| 3 | Critérios formais de sucesso com `AP` e `Brier`, incluindo resultados conflitantes | Seção 12 |
| 4 | Família de hipóteses, contrastes, p-valores e procedimento de Holm-Bonferroni | Seção 11 |
| 5 | Ausência de significância ≠ equivalência; margens justificadas para não inferioridade/equivalência | Seção 12.3 |
| 6 | Especificação de quais características são adaptadas em cada ramo, com tratamento idêntico nos controles | Seção 6.3 |
| 7 | Revisão de afirmações excessivas (concept drift, pandemia, optimalidade de 6 qubits, concentração de medida, superioridade quântica) | Seções 3, 5, 15 e política de alegações |
| 8 | Separação entre resultados medidos e projeções | Seção 16 |
| 9 | Congelamento formal antes de métricas externas | Cabeçalho e Seção 17 |
| 10 | Atualização de protocolo, configuração, `DECISIONS`, `CHECKLIST` e `HANDOFF` | Repositório |

*Correção técnica identificada durante a revisão:* na `v1.0`, a função `stage03.build_leakfree_feature_pipeline(representation="classical_only")` ignorava o modo de codificação; portanto, `M2` seria numericamente idêntico a `M1`. A `v1.1` introduz `build_factorial_feature_pipeline`, que adapta explicitamente o ramo linear (Seção 6.3). `stage03.py` foi mantido intacto para preservar a rastreabilidade do notebook validado no Colab.

---

## 1. Perguntas de Pesquisa

- **RQ1 (Adaptação causal da representação):** sob mudança distribucional entre safras (`TRAIN 2016 → OOT 2018Q2–Q4`), a adaptação não supervisionada, causal e suavizada da padronização/codificação (`E2`) altera `Average Precision` (`AP`) e `Brier Score` em relação à versão estática (`E0`)?
- **RQ2 (Representação híbrida):** concatenar os observáveis de `QFM_NC_2L` (6 qubits) às variáveis de concessão altera `AP` e `Brier` em relação ao modelo linear clássico, nas versões estática e adaptativa?
- **RQ3 (Interação):** o efeito da adaptação difere entre o modelo híbrido e o clássico, isto é, $(M4 - M3) - (M2 - M1) \neq 0$?
- **RQ4 (Especificidade):** eventuais diferenças do híbrido persistem frente a controles clássicos não lineares iso-dimensionais (RBF, polinomial) e frente ao mesmo circuito sem emaranhamento, todos sob a mesma adaptação?
- **RQ5 (Limites — descritiva/complementar):** como se comportam adaptação não supervisionada e atualização supervisionada defasada nas coortes `OOU 2019`, cujos desfechos foram acompanhados até 2020?

---

## 2. Hipóteses

As hipóteses confirmatórias são avaliadas **apenas** na coorte prospectiva conservadora `OOT 2018Q2–Q4`, com a família de testes da Seção 11 e os critérios de sucesso da Seção 12.

| Hipótese | Enunciado ($H_1$) | Contrastes | Critério de suporte |
|---|---|---|---|
| **H1 — Adaptação** | A adaptação causal `E2` melhora o desempenho em relação à versão estática | `C1` (M2 vs M1), `C2` (M4 vs M3) | Sucesso (Seção 12.2) em `C2` ou `C1` |
| **H2 — Representação híbrida** | A concatenação de `QFM_NC_2L` melhora o desempenho em relação ao clássico | `C3` (M3 vs M1), `C4` (M4 vs M2) | Sucesso em `C3` ou `C4` |
| **H3 — Interação** | A adaptação beneficia mais o híbrido do que o clássico | `C5` = $(M4 - M3) - (M2 - M1)$ | `C5` > 0 e significativo após Holm em ≥ 1 co-primária, sem `C5` significativamente < 0 na outra |
| **H4 — Especificidade** | O ganho do híbrido adaptativo não é reproduzido pelos controles iso-dimensionais adaptativos | `C6` (M4 vs R4a), `C7` (M4 vs R5a), `C8` (M4 vs R7a) | Sucesso em `C4` **e** em `C6`, `C7` e `C8` |

- **H4 é condição necessária** para qualquer frase que atribua o ganho à estrutura do circuito (e, em `C8`, ao emaranhamento). Mesmo com H4 suportada, **não se alega vantagem quântica**: os controles são finitos e a simulação é clássica.
- **Diagnósticos mecanísticos (não confirmatórios):** gradiente angular médio $\bar{\kappa} = \mathbb{E}[2/(1+z^2)]$, frações de saturação, deslocamento dos observáveis, `PSI`/`Wasserstein`/`KS`. Eles descrevem *como* a representação muda, mas não substituem os testes preditivos.
- **RQ5** é tratada descritivamente (famílias `F4`/`F5`), sem hipótese confirmatória.

---

## 3. Contribuição Científica Pretendida (formulação moderada)

1. **Controles exatos para QML em crédito:** demonstração de que o circuito de 1 camada (`RY` + cascata `CNOT` + `Z/ZZ`) equivale a produtos de cossenos (função par das entradas), seu uso como controle `R6` e proposta de `QFM_NC_2L`, na qual todas as camadas, inclusive `RZ`, afetam numericamente os observáveis medidos.
2. **Codificação angular adaptativa suavizada, causal e limitada (`E2`):** adaptação inspirada em *test-time adaptation*, restrita a covariáveis de períodos anteriores e com amortecimento/limites para reduzir alterações excessivas da representação. **Não se assume que a adaptação melhora os resultados**; o efeito é testado.
3. **Avaliação temporal pareada em larga escala** (`FM12 Red`, `1,47M` contratos), com desenho fatorial, controles iso-dimensionais estáticos e adaptativos, correção de multiplicidade e critérios de interpretação definidos antes dos resultados, incluindo resultados nulos ou negativos.

---

## 4. Formulação Matemática

### 4.1. Pré-processamento ajustado exclusivamente em treino
Seja $x$ o vetor dos 28 atributos de concessão. O pré-processador $T_{\text{train}}$ (imputação mediana + `StandardScaler` nos atributos numéricos; imputação modal + `OneHotEncoder` nos categóricos) produz $\tilde{x} = [\tilde{x}^{\text{num}}, \tilde{x}^{\text{cat}}]$. A projeção fixa de treino para $n$ dimensões é $u(x) = W_{\text{PCA}}^\top \tilde{x} \in \mathbb{R}^n$, com momentos de treino $\mu_0, \sigma_0$.

### 4.2. Regra única de adaptação (`E0`, `E1`, `E2`, `E3`)
Para um bloco de variáveis $v$ (numéricas do ramo linear, ou $u$ do ramo não linear), com momentos de treino $(\mu_0, \sigma_0)$ e momentos $(\hat{\mu}_{\mathcal{H}}, \hat{\sigma}_{\mathcal{H}})$ estimados em **covariáveis não rotuladas de períodos estritamente anteriores** $\mathcal{H}_{<t}$:

$$\delta_\mu = \operatorname{clip}\!\left(\frac{\hat{\mu}_{\mathcal{H}} - \mu_0}{\sigma_0}, -\Delta_{\max}, \Delta_{\max}\right), \quad \mu_{\text{eff}} = \mu_0 + \alpha\,\sigma_0 \odot \delta_\mu$$
$$\rho_\sigma = \operatorname{clip}\!\left(\frac{\hat{\sigma}_{\mathcal{H}}}{\sigma_0}, \frac{1}{r_{\max}}, r_{\max}\right), \quad \sigma_{\text{eff}} = \sigma_0 \odot \exp(\alpha \ln \rho_\sigma)$$

- `E0` (estática): $\alpha = 0$. `E1` (histórica plena): momentos históricos sem amortecimento nem limites. **`E2` (principal):** $\alpha \in \{0{,}25; 0{,}50; 0{,}75\}$, $\Delta_{\max} = 1{,}5$, $r_{\max} = 1{,}5$. `E3` (transdutiva): `E2` com momentos do próprio lote avaliado — **somente análise de sensibilidade**, rotulada como transdutiva.
- **Ramo linear:** $\tilde{x}^{\text{num}}_{\text{adapt}} = \mu_0 + \sigma_0 \odot (\tilde{x}^{\text{num}} - \mu_{\text{eff}}) / \sigma_{\text{eff}}$ (identidade em `E0`).
- **Ramo não linear:** $z = (u - \mu_{\text{eff}})/\sigma_{\text{eff}}$, $\theta = 2\arctan(z/s)$, $s = 1$.
- **Distinção conceitual:** adaptar a representação altera a geometria das entradas sob mudança de $P(X)$; **não** equivale a recalibrar probabilidades quando $P(Y \mid X)$ ou a prevalência mudam. Recalibração é tratada separadamente (Seção 8, atualização supervisionada defasada).

### 4.3. Equivalência clássica exata do circuito de 1 camada
Para $|\psi_{\text{1L}}(\theta)\rangle = \text{CNOT}_{n-2,n-1}\cdots\text{CNOT}_{0,1}\bigotimes_j R_Y(\theta_j)|0\rangle$, usando $\text{CNOT}_{c,t}^\dagger Z_t \text{CNOT}_{c,t} = Z_c Z_t$, $\text{CNOT}_{c,t}^\dagger Z_c \text{CNOT}_{c,t} = Z_c$ e $Z_j^2 = I$:
$$\mathbb{E}[Z_i] = \prod_{j=0}^{i}\cos\theta_j, \qquad \mathbb{E}[Z_i Z_{i+1}] = \cos\theta_{i+1}.$$
**Medido no Colab** (`1.024` contratos de `TRAIN`, PennyLane `0.45.1`): erro absoluto máximo $6{,}66\times10^{-16}$ em `4q` e `6q`; $\phi(-\theta) = \phi(\theta)$ (diferença `0,0`). A representação é par nas entradas, isto é, insensível ao sinal de cada $\theta_j$.

---

## 5. Arquiteturas Quânticas

### 5.1. `QFM_NC_2L` (principal: 6 qubits; ablação: 4 qubits)
1. $\bigotimes_i R_Y(\theta_i + \pi/4)|0\rangle^{\otimes n}$ (introduz componentes pares e ímpares, pois $\cos(\theta + \pi/4) = (\cos\theta - \sin\theta)/\sqrt{2}$);
2. anel de `CNOT` $(i \to (i+1) \bmod n)$;
3. $\bigotimes_i R_Z(\theta_{(i+1) \bmod n})$;
4. $\bigotimes_i R_X(\theta_i)$ (não comuta com `RZ`, convertendo fases relativas em populações na base $Z$);
5. anel deslocado de `CNOT` $((i+1) \bmod n \to (i+2) \bmod n)$;
6. observáveis $\langle Z_i\rangle$ e $\langle Z_i Z_{i+1}\rangle$ — dimensão $2n - 1$ (11 em `6q`, 7 em `4q`).

### 5.2. Diagnósticos medidos no Colab (não preditivos, apenas `TRAIN`)

| Qubits | Saídas | Posto centrado | Variância PCA retida | Corr. máx. entre observáveis | Variância média dos observáveis | $\lVert\phi(\theta)-\phi(-\theta)\rVert_2$ | Remoção `RZ` ($L_2$) | Remoção `CNOT` ($L_2$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 7 | 7 | 57,11% | 0,5599 | 0,0831 | 1,0189 | 0,6449 | 1,3439 |
| **6** | **11** | **11** | **72,46%** | **0,4865** | **0,0568** | **1,0078** | **0,6880** | **1,7071** |
| 8 | 15 | 15 | 81,43% | 0,6706 | 0,0487 | 1,1160 | 0,8132 | 2,0062 |

### 5.3. Justificativa da escolha (sem alegação de optimalidade)
- **6 qubits** é uma **escolha pragmática pré-especificada**, baseada exclusivamente em critérios não preditivos medidos em `TRAIN`: posto completo, maior variância PCA retida que `4q`, menor correlação máxima entre observáveis entre as três larguras testadas e custo compatível com o `TRAIN` completo. **Não se afirma que 6 qubits seja ótimo** para discriminação ou calibração; essa propriedade não foi testada e não será selecionada com dados externos.
- **4 qubits** permanece como ablação de largura.
- **8 qubits** é excluído da grade principal por custo medido `2,74×` maior que `6q` em `50k` e maior correlação máxima entre observáveis. A menor variância média dos observáveis em `8q` é **apenas um dado descritivo**; com três larguras e sem análise assintótica, **não constitui evidência de concentração de medida** nem de *barren plateaus*.
- A comparação com o circuito de 2 camadas da Etapa 02 (corr. máx. `0,922`) envolve arquiteturas diferentes e não isola uma causa única.

---

## 6. Matriz de Modelos, Controles e Equivalência de Tratamento

### 6.1. Fatorial $2 \times 2$ central
Todos com `LogisticRegression` L2, mesma grade $C \in \{0{,}01; 0{,}1; 1; 10\}$, mesmos contratos, mesmas divisões e mesmo critério de seleção.

| Código | Representação | Adaptação | Implementação (`build_factorial_feature_pipeline`) |
|---|---|---|---|
| **M1** | Clássica linear | `E0` | `representation="classical", adaptation="static"` |
| **M2** | Clássica linear | `E2` | `representation="classical", adaptation="causal_damped"` |
| **M3** | Clássica + `QFM_NC_2L` (6q) | `E0` | `representation="hybrid_qfm_nc", adaptation="static"` |
| **M4** | Clássica + `QFM_NC_2L` (6q) | `E2` | `representation="hybrid_qfm_nc", adaptation="causal_damped"` |

### 6.2. Controles e referências (versões estáticas `s` e adaptativas `a`)

| Código | Descrição | Dimensão | Estática | Adaptativa | Papel |
|---|---|---:|:-:|:-:|---|
| **R0** | `DummyClassifier` (prior de `TRAIN`) | 0 | ✓ | — | Linha de base de `AP` e `BSS`; define as margens (Seção 12.3) |
| **R1** | `XGBoost` sobre o ramo linear | $d$ | `R1s` | `R1a` | Referência tabular não linear forte |
| **R2** | PCA ($n = 6$) sem circuito | 6 | ✓ | — | Isola a perda por compressão $d \to 6$ |
| **R3** | `QFM_NC_2L` isolado | 11 | `R3s` | `R3a` | Sinal contido apenas nos observáveis |
| **R4** | Clássico + RBF (Random Fourier Features) | $d + 11$ | `R4s` | `R4a` | Kernel clássico iso-dimensional |
| **R5** | Clássico + polinomial grau 2: $[\theta_i^2] \Vert [\theta_i\theta_{i+1}]$ | $d + 11$ | `R5s` | `R5a` | Expansão polinomial iso-dimensional |
| **R6** | Clássico + equivalente exato 1L ($\prod\cos\theta_j$, $\cos\theta_{i+1}$) | $d + 11$ | `R6s` | `R6a` | Controle matemático exato do circuito legado |
| **R7** | Clássico + `QFM_NC_Prod` (mesmas portas, sem `CNOT`) | $d + 11$ | `R7s` | `R7a` | Isola o emaranhamento |
| **M4ang** | Como `M4`, adaptando **apenas** o ramo angular | $d + 11$ | — | ✓ | Sensibilidade exploratória (família `F3`) |

Justificativa do conjunto: `R4`, `R5` e `R7` são os controles mínimos para separar "não linearidade genérica", "expansão polinomial" e "emaranhamento"; `R6` liga o estudo ao circuito da Etapa 02; `R1` e `R0` ancoram a escala de desempenho; `R2`/`R3` decompõem o ramo não linear. Não são adicionados outros controles.

### 6.3. Características adaptadas em cada ramo (ajuste obrigatório 6)

| Componente | Variáveis | `E0` (M1, M3, R·s) | `E2` (M2, M4, R·a) |
|---|---|---|---|
| Ramo linear — numéricos contínuos | `credit_score`, `debt_to_income`, `oloan_to_value`, `cloan_to_value`, `original_amount`, `oeir`, `mortgage_insurance`, `loan_term`, `number_of_units` (as colunas efetivamente presentes em `num_cols`) | Padronização de treino | `AdaptiveLinearStandardizer` (Seção 4.2) com $\mathcal{H}_{<t}$ |
| Ramo linear — indicadores one-hot/binários | Finalidade, ocupação, canal, tipo de imóvel, primeiro imóvel, proponente único etc. | Inalterados | **Inalterados** (proporções de categorias não são recentradas) |
| Ramo não linear — entrada | $\tilde{x}$ completo (numéricos padronizados no treino + one-hot) | PCA de treino | **PCA de treino (não readaptada)** |
| Ramo não linear — codificação | $u \in \mathbb{R}^6 \to \theta$ | $\mu_0, \sigma_0$ | `AdaptiveAngularEncoder` (`E2`) com o **mesmo** $\alpha$, limites e $\mathcal{H}_{<t}$ |
| Ramo não linear — mapa | `QFM_NC_2L` / RBF / Poly2 / Exato 1L / `QFM_NC_Prod` | Mesmos $\theta$ | Mesmos $\theta$ adaptados |
| Padronização pós-mapa | `StandardScaler` de treino | Fixa | Fixa |

Garantias de equivalência (verificadas em [tests/test_stage03_frozen_protocol.py](../tests/test_stage03_frozen_protocol.py)):
- `set_adaptation_history(model, X_hist)` propaga a **mesma** janela histórica a todos os componentes adaptativos (1 componente em `M2`/`R1a`; 2 em `M4` e em `R4a`–`R7a`; nenhum em modelos estáticos).
- Para os mesmos dados, `M4`, `R4a`, `R5a`, `R6a` e `R7a` recebem **ângulos idênticos** e **ramo linear idêntico** (diferença ≤ $10^{-12}$).
- A atualização da história nunca altera os coeficientes ajustados em treino.

### 6.4. Orçamento dimensional e de ajuste
- Todos os híbridos e controles `R4`–`R7` têm exatamente $d + (2n - 1)$ características.
- RBF: $\gamma = 1/(n \cdot \mathrm{Var}(\theta_{\text{treino}}))$ fixado *a priori* (heurística `scale`), sem grade adicional, para não conceder ao controle mais ajuste que ao ramo quântico; sementes de `RBFSampler` = sementes de estabilidade.
- Grade comum: $C$ (4 valores) para todos; $\alpha$ (3 valores) para todos os adaptativos, selecionado **separadamente por modelo** com o mesmo critério (Seção 7.4). Os valores escolhidos são registrados antes da avaliação externa.

---

## 7. Amostragem, Validação e Seleção (`03.4`)

1. **Escala principal:** `TRAIN` completo (`263.029` contratos, prevalência natural `1,1527%`) para os ajustes finais avaliados externamente.
2. **Análise de escala (secundária, descritiva):** subamostras aleatórias simples de `25.000` e `50.000` contratos de `TRAIN`, prevalência natural, 5 sementes de subamostragem. Sem cota de positivos.
3. **Enriquecimento de positivos:** apenas ablação exploratória (5%), com correção analítica de prior (Bayes/Elkan) e verificação de calibração em partição interna independente de `TRAIN`.
4. **Seleção de hiperparâmetros (somente `TRAIN`):** desenvolvimento `2016Q1–Q3` (`191.072`) → validação interna `2016Q4` (`71.957`), com a adaptação de `2016Q4` usando covariáveis de `2016Q3`. Critério: maior `AP` interna, restrito a `Brier` ≤ melhor `Brier` da mesma família + $\delta_{\text{Brier}}$ interno; empates → menor $C$ e menor $\alpha$. *(Substitui a tolerância fixa de `0,0002` da `v1.0`, maior que o próprio ganho de `Brier` observado no piloto.)* Limitação registrada: a variação de covariáveis dentro de 2016 é pequena; a seleção de $\alpha$ é pouco informativa e isso será declarado.
5. **Pipelines sem vazamento:** imputação, codificação, padronização, PCA, codificação angular e padronização pós-mapa são ajustados apenas no conjunto de treino de cada etapa/fold.
6. **Natureza da validação interna:** desenvolvimento retrospectivo ordenado, não simulação prospectiva.
7. **Ajuste confirmatório:** semente `202603`; as demais sementes (`202613`–`202643`) quantificam estabilidade e não entram como réplicas nos testes.

---

## 8. Protocolo Temporal (`03.5`)

### 8.1. Disponibilidade do modelo base
- Última concessão em `TRAIN`: `2016Q4`; janela de 12 meses fecha em `31/12/2017`.
- Lag zero: disponível em `01/01/2018` → `2018Q1` como **sensibilidade**.
- Lag conservador de 1 trimestre: disponível em `01/04/2018` → **`OOT 2018Q2–Q4` (`321.083` contratos) como coorte prospectiva conservadora principal (confirmatória).**

### 8.2. Papel de cada partição

| Coorte | Classificação | $\mathcal{H}_{<t}$ para `E2` | Rótulos usados no ajuste |
|---|---|---|---|
| `OOS 2016` | Referência retrospectiva contemporânea | Estatísticas de `TRAIN` | `TRAIN` |
| `OOT 2018Q1` (`99.054`) | Sensibilidade (lag zero) | `TRAIN 2016Q4` | `TRAIN` |
| **`OOT 2018Q2–Q4`** | **Confirmatória** | Trimestre anterior ($q-1$) | `TRAIN` |
| `OOU 2019Q1–Q4` | Regime de mudança severa (desfechos até 2020) | `19Q1`: `OOT 18Q4`; demais: $q-1$ | `TRAIN` |
| `OOU 2019Q3–Q4` (complementar) | Atualização supervisionada defasada | $q-1$ | `TRAIN` + `OOT 2018Q1` (maduro em `01/07/2019`) |

Regras: (1) nenhuma coorte é usada para ajuste (mesmo não supervisionado) e avaliação do mesmo modelo no protocolo principal; (2) `E3` é reportado em tabela separada como transdutivo; (3) a atualização supervisionada **não dispõe de desfechos ocorridos durante 2020** e avalia recalibração pré-choque, não aprendizagem posterior ao choque.

---

## 9. Exposição Prévia das Partições de Avaliação

Estatísticas descritivas agregadas de `OOS`, `OOT` e `OOU` (tamanhos, colunas, prevalências trimestrais de `DFlag`, quantis marginais) foram inspecionadas na Etapa 02. Esses conjuntos **não são completamente desconhecidos**. Nenhuma predição, métrica preditiva, peso, limiar, hiperparâmetro ou arquitetura foi ajustado ou selecionado com esses dados até o congelamento.

---

## 10. Métricas (`03.6`)

| Métrica | Papel | Sentido |
|---|---|---|
| `Average Precision` | **Co-primária** (discriminação de eventos raros) | Maior é melhor |
| `Brier Score` | **Co-primária** (qualidade probabilística) | Menor é melhor |
| `ROC-AUC` | Secundária | Maior é melhor |
| `Log Loss` | Secundária | Menor é melhor |
| Calibration intercept / slope | Secundárias | Ideal 0 / 1 |
| `BSS` vs prior de `TRAIN` ($\pi = 0{,}011527$) e vs climatologia da coorte | Secundárias | Maior é melhor |
| `AP / prevalência` (lift) | Secundária | Maior é melhor |
| Precision / Recall no limiar OOF de `TRAIN` | Secundárias | — |
| `PSI`, `Wasserstein-1`, `KS` | Mudança distribucional (descritiva) | — |
| Tempo, RSS, qubits, portas, backend | Custo | — |

Como a linha de base de `AP` é a prevalência e o `Brier` cresce com $\pi(1-\pi)$, **valores brutos não são comparados entre coortes**; as inferências são pareadas dentro de cada coorte.

---

## 11. Família de Hipóteses e Inferência Estatística (ajustes 2 e 4)

### 11.1. Orientação dos contrastes
Todo contraste é reportado na **orientação de melhoria** (positivo = primeiro termo melhor):
$$\Delta^{\text{AP}}(B \text{ vs } A) = \text{AP}_B - \text{AP}_A, \qquad \Delta^{\text{Brier}}(B \text{ vs } A) = \text{Brier}_A - \text{Brier}_B.$$

### 11.2. Contraste de interação
$$I^{\text{AP}} = (\text{AP}_{M4} - \text{AP}_{M3}) - (\text{AP}_{M2} - \text{AP}_{M1})$$
$$I^{\text{Brier}} = (\text{Brier}_{M3} - \text{Brier}_{M4}) - (\text{Brier}_{M1} - \text{Brier}_{M2})$$
$I > 0$: a adaptação melhora mais (ou piora menos) o híbrido do que o clássico. $I < 0$: o inverso. Implementação: `oriented_contrast` com pesos $\{M4:+1, M3:-1, M2:-1, M1:+1\}$ e inversão de sinal para métricas de minimização.

### 11.3. Família confirmatória `F1` (coorte `OOT 2018Q2–Q4`)

| Contraste | Pesos | Pergunta |
|---|---|---|
| `C1` | M2 − M1 | Efeito da adaptação no clássico |
| `C2` | M4 − M3 | Efeito da adaptação no híbrido |
| `C3` | M3 − M1 | Efeito da representação híbrida (estático) |
| `C4` | M4 − M2 | Efeito da representação híbrida (adaptativo) |
| `C5` | (M4 − M3) − (M2 − M1) | Interação |
| `C6` | M4 − R4a | Especificidade vs RBF adaptativo |
| `C7` | M4 − R5a | Especificidade vs polinomial adaptativo |
| `C8` | M4 − R7a | Contribuição do emaranhamento sob adaptação |

- **Hipóteses:** 8 contrastes × 2 co-primárias = **16 hipóteses** bilaterais $H_0: \Delta = 0$.
- **p-valor:** *bootstrap* pareado centrado, $p = \big(1 + \#\{|T^*_b - T_{\text{obs}}| \ge |T_{\text{obs}}|\}\big)/(B + 1)$, $B = 2.000$, semente `202699`, reamostragem estratificada por (trimestre × `DFlag`), mesmos índices para todos os modelos de cada réplica. Resolução mínima $1/2001 \approx 0{,}0005$, inferior ao menor limiar de Holm ($0{,}05/16 = 0{,}003125$).
- **Holm-Bonferroni:** ordenar $p_{(1)} \le \dots \le p_{(16)}$; rejeitar $H_{(k)}$ enquanto $p_{(k)} \le 0{,}05/(16 - k + 1)$; parar na primeira não rejeição. p-valores ajustados $\tilde{p}_{(k)} = \max_{j \le k} \min\{1, (16 - j + 1)p_{(j)}\}$. Controle forte do FWER em 5%.
- **Intervalos:** IC percentílico de 95% (não ajustado, reportado ao lado da decisão de Holm) e de 90% (para TOST).
- **Sensibilidade à dependência:** *bootstrap* por blocos de trimestre/sub-blocos cronológicos, reportado sem alterar a decisão confirmatória.

### 11.4. Famílias secundárias (Holm dentro de cada família; interpretação de suporte)
- `F2` — controles estáticos em `OOT 2018Q2–Q4`: M3 vs `R4s`, `R5s`, `R6s`, `R7s`; M4 vs `R6a`.
- `F3` — variantes de adaptação: `E2` vs `E0`, `E2` vs `E1` (para M2 e M4), M4 vs `M4ang`; `E3` apenas descritivo.
- `F4` — repetição de `F1` em `OOS`, `OOT 2018Q1` e em cada trimestre de `OOU`.
- `F5` — atualização supervisionada defasada em `OOU 2019Q3–Q4`.
- Análises não listadas: exploratórias, sem p-valores confirmatórios.

---

## 12. Critérios de Sucesso, Conflitos e Equivalência (ajustes 3 e 5)

### 12.1. Classificação pré-especificada de cada contraste (`classify_contrast_outcome`)

| Situação (após Holm em `F1`) | Categoria | Sucesso? |
|---|---|:-:|
| `AP` e `Brier` com melhoria significativa | Superioridade em ambas | ✓ |
| Uma co-primária com melhoria significativa e a outra **não inferior** (Seção 12.3) | Superioridade com não inferioridade | ✓ |
| Uma melhora significativamente e a outra **piora significativamente** | **Conflito** (trade-off) | ✗ |
| Uma melhora significativamente e a outra sem não inferioridade demonstrada | Superioridade parcial | ✗ |
| Pelo menos uma piora significativa e nenhuma melhora | Inferioridade | ✗ |
| Nenhuma diferença significativa, ambas não inferiores | Não inferioridade sem superioridade | ✗ |
| Demais casos | **Inconclusivo** | ✗ |

### 12.2. Interpretação de conflitos `AP` × `Brier`
- `AP` é invariante a transformações monotônicas das probabilidades; o `Brier` não. Um conflito "`AP` melhora, `Brier` piora" indica ganho de ordenação acompanhado de pior calibração; é reportado como trade-off, com calibration intercept/slope e, como análise **secundária**, `Brier` após recalibração logística ajustada exclusivamente em partição interna de `TRAIN`. A recalibração não converte um conflito em sucesso confirmatório.
- "`Brier` melhora, `AP` piora" indica melhor calibração com pior ordenação de eventos raros; não é declarado sucesso.

### 12.3. Ausência de significância ≠ equivalência; margens
- Um teste não significativo é classificado como **inconclusivo**, salvo demonstração formal de não inferioridade ou equivalência.
- **Margens (regra congelada):** na validação interna `TRAIN 2016Q1–Q3 → 2016Q4`, com `M1` e `R0` ajustados em `2016Q1–Q3`:
  $$\delta_{\text{AP}} = 0{,}10\,(\text{AP}_{M1} - \text{AP}_{R0}), \qquad \delta_{\text{Brier}} = 0{,}10\,(\text{Brier}_{R0} - \text{Brier}_{M1}).$$
  **Justificativa:** perder até 10% do ganho do modelo clássico de referência sobre o classificador de prior é considerado sem relevância prática; a margem fica na mesma escala de *skill* para as duas métricas e não depende de dados externos. Os valores são gravados no manifesto antes de qualquer avaliação externa. *Ilustração com o piloto da Etapa 02 (25k):* $\delta_{\text{AP}} \approx 0{,}0020$; $\delta_{\text{Brier}} \approx 0{,}000008$. Se `M1` não superar `R0` internamente, o processo é interrompido e submetido à conversa principal.
- **Não inferioridade:** limite inferior do IC 95% da melhoria $> -\delta$ (unilateral 2,5%).
- **Equivalência (TOST, secundária):** IC 90% inteiramente em $(-\delta, +\delta)$; pré-especificada apenas para M4 vs `R4a`, `R5a`, `R7a`, M2 vs M1 e M4 vs M3. Somente com TOST positivo se escreve "equivalente".
- Margens aplicam-se à coorte confirmatória; nas demais coortes, como as escalas de `AP`/`Brier` mudam com a prevalência, os resultados são descritivos.

### 12.4. Leitura das hipóteses
- **H1** suportada se `C2` ou `C1` for sucesso; **H2** se `C3` ou `C4` for sucesso; **H3** conforme Seção 2; **H4** exige sucesso em `C4`, `C6`, `C7` e `C8`.
- Se `C4` for sucesso mas algum de `C6`–`C8` não for, o ganho é atribuído a "expansão não linear adaptativa" e não à estrutura quântica.
- Se `C8` não for sucesso, não se atribui papel ao emaranhamento.

---

## 13. Cenários de Interpretação Pré-registrados

1. **H2 e H4 suportadas:** evidência, restrita a este dataset e desenho, de que a representação `QFM_NC_2L` contribui além dos controles avaliados; sem alegação de vantagem quântica.
2. **H2 suportada, H4 não (ex.: `M4` ≈ `R4a`):** o ganho decorre de expansão não linear genérica; "≈" só com TOST, caso contrário "não diferenciado estatisticamente".
3. **H1 suportada em `C1` mas não em `C2` (ou vice-versa):** efeito da adaptação dependente do ramo; ler junto com `C5`.
4. **`E2` melhor que `E1` em `F3`:** suporte ao amortecimento; não implica superioridade sobre `E0`.
5. **`M1`/`R1` não superados:** suficiência dos modelos clássicos neste recorte, reportada integralmente.

---

## 14. Plano de Execução (Etapas 04+, após confirmação)

1. Derivar e registrar margens e hiperparâmetros na validação interna de `TRAIN`; gravar manifesto.
2. Ajustar `M1`–`M4`, `R0`–`R7` (s/a) e `M4ang` no `TRAIN` completo (semente confirmatória) e estabilidade (demais sementes).
3. Avaliação única nas coortes externas com `set_adaptation_history` conforme Seção 8.
4. Famílias `F1`–`F5`, curvas de escala `25k`/`50k`/`TRAIN`, custo e recursos.

---

## 15. Ameaças à Validade e Política de Alegações

- **Validade interna:** `servicer_*` de `OOU` bloqueadas; transformações ajustadas apenas em treino; mesma história causal para todos os componentes adaptativos.
- **Validade de construto:**
  - *Mudança distribucional:* alterações em distribuições marginais e na prevalência **não comprovam concept drift**. Afirmações sobre mudança em $P(Y \mid X)$ só serão feitas como "compatíveis com", apoiadas em análises condicionais (ex.: calibração por coorte de um mesmo modelo), sem identificação formal.
  - *Pandemia:* o aumento de inadimplência em `OOU 2019Q2–Q4` é **temporalmente coincidente** com o período pandêmico; não se atribui causalidade.
- **Validade externa:** apenas contratos aprovados (sem *reject inference*); um segmento (`FM12 Red`) de um emissor.
- **Validade estatística:** multiplicidade controlada em `F1`; sementes não são réplicas independentes; dependência temporal avaliada por blocos.
- **Política de alegações:** proibido alegar vantagem quântica; não alegar optimalidade de 6 qubits; não alegar concentração de medida; rotular projeções como projeções; reportar resultados negativos e inconclusivos.

---

## 16. Orçamento Computacional — Medido vs Projetado (ajuste 8)

**Medido** no Google Colab da conta do usuário (`2026-11-29T02:09:45Z`, `main@70f5e6a`, PennyLane `0.45.1`, `default.qubit` CPU analítico, semente `202603`, apenas `TRAIN`; [benchmark_escala_25k_50k.csv](../results/stage03/protocol_validation/benchmark_escala_25k_50k.csv)). Tempo de transformação do mapa apenas (sem PCA, classificador ou *bootstrap*); uma execução por configuração, sem repetições de tempo.

| Arquitetura | Qubits | Portas | Saídas | Contratos | Tempo (s) | s / 1.000 | RSS pico (MiB) | Natureza |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `QFM_1L_Legacy` | 4 | 7 | 7 | 25.000 / 50.000 | 0,5862 / 1,1568 | 0,023 | 911,3 | Medido |
| `QFM_NC_2L` | 4 | 20 | 7 | 25.000 / 50.000 | 1,0048 / 1,8559 | 0,037–0,040 | 911,2 | Medido |
| `QFM_1L_Legacy` | 6 | 11 | 11 | 25.000 / 50.000 | 1,1846 / 2,3058 | 0,046–0,047 | 956,2 | Medido |
| `QFM_NC_2L` | **6** | 30 | 11 | 25.000 / 50.000 | **1,8503 / 3,7108** | 0,074 | 911,7 | Medido |
| `QFM_NC_2L` | **6** | 30 | 11 | **191.072** (dev) | **14,1952** | 0,074 | 940,2 | Medido |
| `QFM_NC_2L` | 8 | 40 | 15 | 25.000 / 50.000 | 5,1408 / 10,1741 | 0,204–0,206 | 956,5 | Medido |
| `QFM_NC_2L` | 6 | 30 | 11 | 263.029 (`TRAIN` completo) | ≈ 19,5 | 0,074 | — | **Projeção linear** |
| `QFM_NC_2L` | 6 | 30 | 11 | 420.137 (`OOT`) / 526.521 (`OOU`) | ≈ 31 / ≈ 39 | 0,074 | — | **Projeção linear** |

- Positivos esperados (não medidos): ≈ 288 em `25k` e ≈ 576 em `50k` à prevalência de `TRAIN`; `3.032` no `TRAIN` completo (contagem observada na Etapa 02).
- O custo total da Etapa 04 (ajustes, seleção, *bootstrap* de `F1`) **não foi medido**; será registrado na execução.

---

## 17. Registro de Congelamento (ajuste 9)

| Item congelado | Referência |
|---|---|
| Arquitetura principal / ablação / exclusão | `QFM_NC_2L` 6q / 4q / 8q excluído (Seção 5) |
| Modelos e controles | Seção 6; chaves `factorial_models` e `controls_and_baselines` da configuração |
| Adaptação e ramos | Seções 4.2 e 6.3; `adaptive_encoding.branch_treatment` |
| Hipóteses, famílias, contrastes, Holm | Seções 2 e 11; `statistical_inference` |
| Critérios de sucesso, margens, TOST | Seção 12; `success_criteria`, `statistical_inference.margins` |
| Amostragem e sementes | Seção 7; `sampling`, `seeds` |
| Coortes e janelas temporais | Seção 8; `temporal_protocol` |
| Integridade | SHA-256 dos artefatos em [stage03_protocol_freeze_manifest.json](../configs/stage03_protocol_freeze_manifest.json) |

O congelamento torna-se definitivo com a confirmação final da conversa principal; até lá, o estado é "congelado condicionalmente" e nenhuma métrica externa é calculada.
