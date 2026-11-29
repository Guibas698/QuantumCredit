# Parecer Científico Aprofundado — Etapa 03 (`QuantumCredit` · Protocolo `v1.1`)
### Documento de Consolidação Metodológica e Congelamento Pré-Registrado (`Tarefa 03.9`)

- **Projeto:** *QuantumCredit — Avaliação Adaptativa de Risco de Crédito com Aprendizado de Máquina Clássico e Quântico*
- **Repositório e Revisão:** [`Guibas698/QuantumCredit`](https://github.com/Guibas698/QuantumCredit) · Branch `main` (validação de escala executada no Colab sobre `70f5e6a`; protocolo consolidado e congelado na versão `v1.1`, semente primária `202603`)
- **Base Empírica Executada na Etapa 03:** Notebook [03_protocol_validation.ipynb](../../notebooks/03_protocol_validation.ipynb) executado integralmente em Google Colab (`VM High-RAM 51 GiB`, `8 vCPUs`, `NVIDIA Tesla T4`, Python `3.13.16`, PennyLane `0.45.1`, scikit-learn `1.6.1`, XGBoost `3.4.1`)
- **Estado do Protocolo (`03.9`):** **`CONGELADO (v1.1)`** *(Progresso **3/10 etapas**, condicionado à confirmação final da conversa principal; Etapa 04 não iniciada automaticamente)*

---

## 1. Papel Científico da Etapa 03: Protocolo Pré-Registrado e Congelado (`v1.1`)

Após a Etapa 02 verificar a viabilidade operacional do segmento **`FM12 Red`** (`1.473.200` financiamentos hipotecários da Freddie Mac, *Credit Score* $< 730$, janela de inadimplência de 12 meses), a **Etapa 03** estabeleceu um **protocolo experimental formalmente congelado (`v1.1`)** antes de calcular qualquer métrica preditiva nas coortes externas (`OOS`, `OOT` e `OOU`).

O protocolo enfrenta diretamente quatro falhas recorrentes em estudos aplicados de *Quantum Machine Learning* (QML) e *credit scoring* temporal:
1. **Circuitos redutíveis a polinômios clássicos elementares** (e insensíveis ao sinal das entradas padronizadas);
2. **Assimetria de tratamento entre modelos híbridos e baselines clássicos** (ausência de controles clássicos não lineares submetidos exatamente à mesma adaptação e ao mesmo orçamento dimensional);
3. **Vazamento temporal de rótulos** (desconsiderando os 12 meses de maturação contratual) ou **recentragem irrestrita** que remove variações reais de nível macroeconômico;
4. **Inferência estatística sem controle de multiplicidade ou que confunde ausência de significância com equivalência**.

> [!IMPORTANT]
> **Blindagem e transparência sobre os conjuntos externos:** Toda a verificação matemática e de escala da Etapa 03 (`03.7`) utilizou **exclusivamente contratos de `TRAIN` (2016)**. Registra-se explicitamente que as estatísticas descritivas agregadas de `OOS` (2016), `OOT` (2018) e `OOU` (2019, com acompanhamento até 2020) foram inspecionadas na auditoria da Etapa 02 (`02.1`–`02.3`), não sendo tratadas como completamente desconhecidas; contudo, **nenhuma predição, métrica preditiva, peso, hiperparâmetro ou arquitetura foi ajustado ou selecionado com esses conjuntos antes do congelamento**.

---

## 2. Equivalência Clássica Exata do Circuito de 1 Camada e Arquitetura `QFM_NC_2L` (`03.2`)

### 2.1. Prova algébrica e confirmação numérica para o circuito legado de 1 camada

Para o circuito inicial de 1 camada $|\psi_{\text{1L}}(\theta)\rangle = \text{CNOT}_{n-2,n-1}\cdots\text{CNOT}_{0,1}\big(\bigotimes_{j=0}^{n-1} R_Y(\theta_j)|0\rangle\big)$ com observáveis $\langle Z_i\rangle$ e $\langle Z_i Z_{i+1}\rangle$, a conjugação de Clifford no quadro de Heisenberg demonstra a identidade exata:

$$\mathbb{E}[Z_i] = \prod_{j=0}^{i} \cos(\theta_j), \qquad \mathbb{E}[Z_i Z_{i+1}] = \cos(\theta_{i+1})$$

A medição no Google Colab ([equivalencia_classica_1L.csv](../../results/stage03/protocol_validation/equivalencia_classica_1L.csv)) sobre `1.024` contratos reais de `TRAIN` confirmou erro absoluto máximo de **$6{,}66 \times 10^{-16}$** em `4` e `6` qubits e **diferença `0,0` entre $\phi(\theta)$ e $\phi(-\theta)$**. Por ser uma função par, essa representação é insensível ao sinal do desvio padronizado e permanece no protocolo como o controle exato **`R6s` / `R6a`**.

### 2.2. Arquitetura `QFM_NC_2L` (`6 qubits` principal; `4 qubits` ablação; `8 qubits` excluído da grade principal)

Projetada em [src/stage03.py](../../src/stage03.py) mantendo $2n - 1$ observáveis medidos em base única $Z$:
1. $\bigotimes_{i=0}^{n-1} R_Y\!\left(\theta_i + \frac{\pi}{4}\right)|0\rangle^{\otimes n}$ (introduz componentes pares e ímpares, quebrando a simetria de sinal);
2. 1º anel circular de portas `CNOT` $(i \to (i+1)\bmod n)$;
3. $\bigotimes_{i=0}^{n-1} R_Z(\theta_{(i+1)\bmod n})$ seguida de $\bigotimes_{i=0}^{n-1} R_X(\theta_i)$ (como $[R_Z, R_X] \neq 0$, as fases relativas de `RZ` são convertidas em amplitudes mensuráveis em $Z$, sem fases invisíveis);
4. 2º anel deslocado de `CNOT` $((i+1)\bmod n \to (i+2)\bmod n)$ e leitura de $\langle Z_i\rangle$ e $\langle Z_i Z_{i+1}\rangle$.

### 2.3. Diagnósticos não preditivos medidos em `TRAIN` ([sensibilidade_arquitetura_nc.csv](../../results/stage03/protocol_validation/sensibilidade_arquitetura_nc.csv))

| Qubits (`n`) | Dimensão ($2n-1$) | Posto Centrado | Variância PCA Retida | Correlação Máx. $\|\rho_{ij}\|$ | Variância Média Observáveis | Sensibilidade a Sinal ($L_2$) | Impacto `CNOT` ($L_2$) | Impacto Fase `RZ` ($L_2$) | Impacto `RX` ($L_2$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`4q` *(Ablação)*** | 7 | 7 / 7 | 57,11% | 0,5599 | 0,0831 | 1,0189 | 1,3439 | 0,6449 | 1,3773 |
| **`6q` *(Principal)*** | **11** | **11 / 11** | **72,46%** | **0,4865** | **0,0568** | **1,0078** | **1,7071** | **0,6880** | **1,3489** |
| `8q` *(Excluído)* | 15 | 15 / 15 | 81,43% | 0,6706 | 0,0487 | 1,1160 | 2,0062 | 0,8132 | 1,4173 |

> [!NOTE]
> **Critério pragmático (sem alegação de optimalidade ou de concentração de medida):** A seleção de **`6 qubits`** como configuração principal é uma escolha pragmática pré-especificada baseada exclusivamente em diagnósticos não preditivos em `TRAIN` (posto completo, maior variância PCA retida que `4q`, menor correlação máxima entre as três larguras testadas e custo computacional reduzido). **Não se afirma que `6 qubits` seja ótimo** para desempenho preditivo, nem se interpreta a menor variância média observada em `8q` (`0,0487`) como prova de concentração assintótica de medida.

---

## 3. Adaptação Não Supervisionada Causal Suavizada (`E2`) e Simetria entre Ramos (`03.1` / `03.9`)

Não assumimos que adaptar a representação melhore necessariamente os resultados: recentrar integralmente as covariáveis ($\alpha = 1$ em `E1`) pode atenuar informação financeira relevante de nível (como elevação de taxas de juros), enquanto manter parâmetros estáticos (`E0`, $\alpha = 0$) pode deslocar entradas para regiões de menor derivada de $\arctan$. Avaliamos por isso a formulação suavizada e limitada **`E2`**, estimada **apenas em covariáveis não rotuladas de períodos estritamente anteriores ($\mathcal{H}_{<t}$)**:

$$\delta_\mu = \operatorname{clip}\!\left(\frac{\hat{\mu}_{\mathcal{H}} - \mu_0}{\sigma_0},\; -\Delta_{\max},\; +\Delta_{\max}\right), \qquad \mu_{\text{eff}}(\alpha) = \mu_0 + \alpha\,\sigma_0 \odot \delta_\mu$$

$$\rho_\sigma = \operatorname{clip}\!\left(\frac{\hat{\sigma}_{\mathcal{H}}}{\sigma_0},\; \frac{1}{r_{\max}},\; r_{\max}\right), \qquad \sigma_{\text{eff}}(\alpha) = \sigma_0 \odot \exp\!\big(\alpha \ln \rho_\sigma\big)$$

com $\Delta_{\max} = 1{,}5$, $r_{\max} = 1{,}5$ e $\alpha \in \{0{,}25;\, 0{,}50;\, 0{,}75\}$ selecionado internamente em `TRAIN`.

### Especificação exata por ramo e equivalência de tratamento ([stage03_frozen_protocol.py](../../src/stage03_frozen_protocol.py))
- **Ramo linear clássico (`M2`, `M4` e controles adaptativos `R1a`, `R4a`–`R7a`):** aplica `AdaptiveLinearStandardizer` **exclusivamente aos atributos numéricos contínuos de concessão**; variáveis binárias e indicadores *one-hot* permanecem inalterados.
- **Ramo não linear (`M4` e controles `R3a`–`R7a`):** projeta $\tilde{x}$ pela `PCA` fixa de treino e aplica `AdaptiveAngularEncoder` com **o mesmo modo, mesmo $\alpha$, mesmos limites e exatamente a mesma janela histórica $\mathcal{H}_{<t}$**, entregando **ângulos $\theta$ idênticos** tanto ao circuito quântico quanto aos controles clássicos `RBF`, polinomial, exato 1L e sem emaranhamento.
- **Distinção conceitual:** adaptar a representação atua apenas sobre deslocamentos em $P(X)$; não equivale a recalibração probabilística quando há alteração na prevalência ou em $P(Y \mid X)$.

---

## 4. Desenho Fatorial, Controles Estáticos/Adaptativos e Inferência Confirmatória (`03.3`–`03.6` / `03.9`)

### 4.1. Modelos centrais e controles simétricos (mesmo orçamento dimensional $d + 11$ em `6q`)
- **Fatorial $2 \times 2$ (`LogisticRegression` L2):** **`M1`** (Clássico `E0`), **`M2`** (Clássico `E2`), **`M3`** (Híbrido `QFM_NC_2L` `E0`), **`M4`** (Híbrido `QFM_NC_2L` `E2`).
- **Controles estáticos (`s`) e adaptativos (`a`) sob condições idênticas:**
  - `R0`: `DummyClassifier` (*prior* de `TRAIN`); `R1s / R1a`: `XGBoost`; `R2`: `PCA 6d` linear; `R3s / R3a`: `QFM_NC_2L` isolado;
  - **`R4s / R4a`**: Clássico + `RBF` iso-dimensional ($\gamma$ fixado pela regra `scale` no treino, sem grade extra);
  - **`R5s / R5a`**: Clássico + polinomial grau 2 iso-dimensional ($[\theta_i^2] \Vert [\theta_i\theta_{i+1}]$);
  - **`R6s / R6a`**: Clássico + equivalente trigonométrico exato de 1 camada;
  - **`R7s / R7a`**: Clássico + `QFM_NC_Prod` (mesmas portas `RY, RZ, RX`, **sem `CNOT`**).

### 4.2. Família confirmatória `F1` em `OOT 2018Q2–Q4`, interação e Holm-Bonferroni

Todos os contrastes são orientados no **sentido de melhoria** ($\Delta^{\text{AP}}(B,A) = \text{AP}_B - \text{AP}_A$ para maximização; $\Delta^{\text{Brier}}(B,A) = \text{Brier}_A - \text{Brier}_B$ para minimização), incluindo explicitamente o **contraste de interação fatorial**:

$$I^{\text{AP}} = (\text{AP}_{M4} - \text{AP}_{M3}) - (\text{AP}_{M2} - \text{AP}_{M1}), \qquad I^{\text{Brier}} = (\text{Brier}_{M3} - \text{Brier}_{M4}) - (\text{Brier}_{M1} - \text{Brier}_{M2})$$

- **Família confirmatória `F1` (`16` hipóteses = `8` contrastes × `2` métricas co-primárias `AP` e `Brier`):** `C1` (`M2 vs M1`), `C2` (`M4 vs M3`), `C3` (`M3 vs M1`), `C4` (`M4 vs M2`), `C5` (interação), `C6` (`M4 vs R4a`), `C7` (`M4 vs R5a`) e `C8` (`M4 vs R7a`).
- **p-valores e multiplicidade:** *bootstrap* pareado centrado ($B = 2.000$, estratificado por `trimestre × DFlag`, semente `202699`) com correção sequencial de **Holm-Bonferroni** ($\alpha_{\text{FWER}} = 0{,}05$).
- **Critério formal de sucesso, conflitos e não equivalência:**
  - **Sucesso de um contraste:** melhoria Holm-significativa em `AP` e `Brier`, **ou** melhoria Holm-significativa em uma co-primária acompanhada de **não inferioridade formal** na outra (margens pré-registradas como `10%` do ganho interno de `M1` sobre `R0` em `TRAIN`: $\delta_{\text{AP}} = 0{,}10(\text{AP}_{M1}-\text{AP}_{R0})$ e $\delta_{\text{Brier}} = 0{,}10(\text{Brier}_{R0}-\text{Brier}_{M1})$).
  - **Resultados conflitantes** (melhora significativa em uma métrica e piora significativa na outra) **nunca são declarados sucesso**, sendo reportados como *trade-off* discriminação–calibração.
  - **Ausência de significância estatística não é interpretada como equivalência** (classifica-se como *inconclusivo*, salvo teste formal TOST dentro de $\pm\delta$).
  - Atribuir qualquer ganho especificamente à representação quântica exige sucesso simultâneo em `C4`, `C6`, `C7` e `C8` — ainda assim sem alegar vantagem quântica computacional.

### 4.3. Cronologia causal (`03.5`)

```mermaid
flowchart LR
    TR["TRAIN 2016Q1-Q4 (N=263.029)\nDesfechos 12m fecham Dez/2017\nDisponivel Abr/2018 (1T lag)"] --> OOS["OOS 2016 (N=263.513)\nReferencia retrospectiva\ncontemporanea"]
    TR --> OOT1["OOT 2018Q1 (N=99.054)\nSensibilidade lag zero\n(H = TRAIN 2016Q4)"]
    TR --> OOTM["OOT 2018Q2-Q4 (N=321.083)\nCOORTE CONFIRMATORIA PRINCIPAL\n(E2 usa trimestre anterior q-1)"]
    OOTM --> OOU["OOU 2019Q1-Q4 (N=526.521)\nAcompanhamento ate 2020\n(E2 usa trimestre anterior q-1)"]
    OOT1 -. "Desfechos 18Q1 maduros em Jul/2019\n(Analise complementar supervisionada)" .-> OOUL["OOU 2019Q3-Q4\nRecalibracao defasada pre-2020\n(Sem rotulos de 2020)"]
```

*(Nota de validade de construto: alterações marginais ou de prevalência não comprovam concept drift, e a elevação de inadimplência observada nas coortes de 2019 acompanhadas até 2020 é descrita apenas como temporalmente coincidente com o período pandêmico, sem atribuição causal).*

---

## 5. Escala Computacional: Resultados Efetivamente Medidos vs. Projeções (`03.7` / `03.9`)

A tabela abaixo separa explicitamente as medições diretas realizadas no Google Colab ([benchmark_escala_25k_50k.csv](../../results/stage03/protocol_validation/benchmark_escala_25k_50k.csv), apenas extração do mapa sobre `TRAIN`) das projeções lineares para as partições completas:

| Arquitetura | Qubits | Portas | Saídas | Contratos | Tempo (s) | Custo / 1.000 Ex. (s) | RSS Pico (MiB) | Natureza do Dado |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `QFM_1L_Legacy` | 4 | 7 | 7 | 25.000 / 50.000 | 0,59 s / 1,16 s | 0,023 s | 911,3 | **Medido no Colab** |
| **`QFM_NC_2L` *(Ablação)*** | **4** | **20** | **7** | **25.000 / 50.000** | **1,00 s / 1,86 s** | **0,037–0,040 s** | **911,2** | **Medido no Colab** |
| `QFM_1L_Legacy` | 6 | 11 | 11 | 25.000 / 50.000 | 1,18 s / 2,31 s | 0,046–0,047 s | 956,2 | **Medido no Colab** |
| **`QFM_NC_2L` *(Principal)*** | **6** | **30** | **11** | **25.000 / 50.000** | **1,85 s / 3,71 s** | **0,074 s** | **911,7** | **Medido no Colab** |
| **`QFM_NC_2L` *(Dev 2016Q1–Q3)*** | **6** | **30** | **11** | **`191.072`** | **`14,20 s`** | **0,074 s** | **`940,2`** | **Medido no Colab** |
| `QFM_NC_2L` *(Excluída)* | 8 | 40 | 15 | 25.000 / 50.000 | 5,14 s / 10,17 s | 0,204–0,206 s | 956,5 | **Medido no Colab** |
| `QFM_NC_2L` *(Treino integral)* | 6 | 30 | 11 | `263.029` (`TRAIN`) | `≈ 19,5 s` | 0,074 s | — | **Projeção linear** |
| `QFM_NC_2L` *(Avaliação externa)* | 6 | 30 | 11 | `420.137` (`OOT`) / `526.521` (`OOU`) | `≈ 31 s` / `≈ 39 s` | 0,074 s | — | **Projeção linear** |

![Benchmark empírico de escala no Colab (25k e 50k contratos) e variância média dos observáveis por número de qubits](../../results/stage03/protocol_validation/benchmark_escala_stage03.png)

Com base nesses dados medidos, o **`TRAIN` completo (`263.029` contratos, `3.032` inadimplentes observados na Etapa 02)** fica estabelecido como **escala principal**, mantendo subamostras naturais de **`25.000` e `50.000` contratos** (`≈ 288` e `≈ 576` positivos esperados sob a prevalência de `TRAIN`) como análise secundária de escala.
