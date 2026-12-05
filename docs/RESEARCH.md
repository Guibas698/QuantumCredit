# Revisão Bibliográfica e Posicionamento Teórico (`RESEARCH.md`)

Etapas 01–07 homologadas (7/10). A auditoria da conversa principal conferiu os 11 manifestos da Etapa 07, as assinaturas dos dez relatórios, as divisões e o registro integral das margens. Próxima tarefa autorizada: 07.5 exploratória, somente em TRAIN. Etapa 08 aguarda decisão própria.

**Histórico da Etapa 03:** Etapa 03 — Consolidação do Protocolo Científico e Experimental  
**Objetivo:** Fundamentar teoricamente a codificação angular adaptativa sob mudança distribucional, os controles matemáticos clássicos para circuitos quânticos parametrizados e o protocolo estatístico/temporal em risco de crédito, sem afirmar originalidade absoluta nem presumir vantagem quântica.

---

## 1. Codificação de Dados, Séries de Fourier Quânticas e Limites de Concentração

1. **Data Re-uploading e Capacidade de Aproximação (Pérez-Salinas et al., 2020):**
   - *Referência:* Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). *Data re-uploading for a universal quantum classifier*. **Quantum**, 4, 226.
   - *Síntese técnica:* Demonstra que recarregar repetidamente coordenadas clássicas intercaladas por rotações não comutativas permite representar fronteiras não lineares arbitrárias mesmo com poucos qubits, deslocando o gargalo de largura (número de qubits) para a composição sequencial de geradores.

2. **Modelos Quânticos como Séries de Fourier (Schuld, Sweke & Meyer, 2021):**
   - *Referência:* Schuld, M., Sweke, R., & Meyer, J. J. (2021). *Effect of data encoding on the expressive power of variational quantum-machine-learning models*. **Physical Review A**, 103(3), 032430.
   - *Síntese técnica:* Prova que o valor esperado $f(\theta) = \langle 0 | U^\dagger(\theta) M U(\theta) | 0 \rangle$ é exatamente uma série finita de Fourier nas entradas $\theta$, cujo espectro de frequências $\Omega$ depende exclusivamente dos autovalores dos hamiltonianos codificadores, enquanto as camadas entrelaçadoras/variacionais determinam os coeficientes.
   - *Conexão direta com o `QuantumCredit`:* Explica rigorosamente por que a escala prévia das entradas antes das portas de rotação governa o regime de operação do modelo: deslocamentos sistemáticos na distribuição de entrada ($P_t(X) \neq P_0(X)$) alteram a faixa efetiva de fase explorada pelo circuito e podem induzir saturação ou *aliasing* trigonométrico.

3. **Substitutos Clássicos (*Classical Surrogates*) e Simulabilidade Analítica (Schreiber, Eisert & Meyer, 2023):**
   - *Referência:* Schreiber, F. J., Eisert, J., & Meyer, J. J. (2023). *Classical surrogates for quantum learning models*. **Physical Review Letters**, 131(10), 100803.
   - *Conexão direta com a Tarefa `03.2`:* Circuitos rasos ou restritos a estruturas de propagação simples de strings de Pauli admitem representação clássica exata eficiente. Confirmamos isso algebricamente e numericamente ($\varepsilon < 10^{-15}$) para o circuito de 1 camada da Etapa 02 (`RY` + cascata `CNOT` + medições `Z`/`ZZ`), que colapsa exatamente nos monômios pares $\mathbb{E}[Z_i] = \prod_{j=0}^{i}\cos\theta_j$ e $\mathbb{E}[Z_i Z_{i+1}] = \cos\theta_{i+1}$. Isso exige: (i) incluir essa expressão exata como controle clássico obrigatório, e (ii) introduzir geradores **não comutativos** ($R_Y$, $R_Z$, $R_X$ entrelaçados) com verificação explícita de visibilidade de fase.

4. **Concentração Exponencial em Kernels e Embeddings Quânticos (Thanasilp et al., 2024):**
   - *Referência:* Thanasilp, S., Wang, S., Cerezo, M., & Holmes, Z. (2024). *Exponential concentration in quantum kernel methods*. **Nature Communications**, 15, 5200.
   - *Síntese técnica:* Embeddings excessivamente expressivos, profundos ou com número elevado de qubits e observáveis globais sofrem concentração exponencial das variâncias dos observáveis em torno de constantes.
   - *Implicação de projeto (sem alegar concentração empírica em larguras pequenas):* A literatura motiva restringir a arquitetura a circuitos rasos e observáveis locais de 1 e 2 corpos ($\langle Z_i \rangle, \langle Z_i Z_{i+1} \rangle$), monitorando descritivamente a variância empírica dos observáveis em `4`, `6` e `8` qubits. Ressalta-se que diferenças de variância observadas entre três larguras finitas (`4q`, `6q`, `8q`) constituem apenas diagnóstico descritivo de condicionamento e **não comprovam concentração exponencial de medida nem *barren plateaus***.

---

## 2. *Test-Time Adaptation* (TTA), *Covariate Shift* e Dados Tabulares Desbalanceados

1. **Adaptive Batch Normalization — AdaBN (Li et al., 2018):**
   - *Referência:* Li, Y., Wang, N., Shi, J., Liu, J., & Hou, X. (2018). *Revisiting batch normalization for practical domain adaptation*. **Pattern Recognition**, 80, 109–117.
   - *Síntese e limitação financeira:* Substituir integralmente $(\mu_0, \sigma_0)$ do domínio fonte por $(\mu_t, \sigma_t)$ do domínio alvo alinha momentos marginais sem exigir rótulos. Contudo, em risco de crédito, **recentrar 100% ($\alpha = 1$) pode apagar sinais macroeconômicos reais**: por exemplo, se a taxa de juros mediana sobe +100 bps (como observado empiricamente entre `TRAIN 2016` e `OOT 2018`), o comprometimento real de renda aumenta; remover integralmente o deslocamento de média descarta essa informação financeira absoluta.

2. **Minimização de Entropia em Tempo de Teste — TENT (Wang et al., 2021) e Riscos sob Desbalanceamento:**
   - *Referência:* Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). *Tent: Fully test-time adaptation by entropy minimization*. **ICLR 2021**.
   - *Limitação crítica para crédito:* Em problemas com razão de desbalanceamento severa (`IR = 19` a `86`), minimizar a entropia preditiva sem rótulos tende a colapsar todas as predições na classe majoritária (`DFlag = 0`, entropia zero). Por essa razão, **descartamos minimização cega de entropia** e adotamos **adaptação não supervisionada suavizada e limitada nos momentos da codificação angular (`E2`)**, onde o hiperparâmetro de amortecimento $\alpha \in [0, 1]$ e os limites $(\Delta_{\max}, r_{\max})$ controlam o *trade-off* entre evitar saturação angular de $\arctan$ e preservar informação financeira absoluta.

3. **Mudança Distribucional em Dados Tabulares (Gardner et al., 2023):**
   - *Referência:* Gardner, J., Popovic, Z., & Schmidt, L. (2023). *Benchmarking distribution shift in tabular data with TableShift*. **NeurIPS 2023 Datasets and Benchmarks**.
   - *Síntese técnica e cautela metodológica:* Em bases tabulares reais podem coexistir alterações em $P(X)$ e alterações em $P(Y \mid X)$ (as quais não podem ser comprovadas apenas por diferenças marginais ou de prevalência), e modelos lineares/gradient boosting bem regularizados constituem referências fortes — reforçando nosso desenho fatorial pareado `M1`–`M4` com controles estáticos e adaptativos equivalentes.

---

## 3. Dinâmica Temporal em *Credit Scoring*, *Prior Shift* e Calibração Probabilística

1. **Avaliação OOS, OOT e OOU em Hipotecas e Atraso de Rótulos (Mushava & Murray, 2024; Sousa, Gama & Brandão, 2016; Crook, Edelman & Thomas, 2007):**
   - *Referências:*
     - Mushava, J., & Murray, M. (2024). *Comprehensive credit scoring datasets for robust testing: Out-of-sample, out-of-time, and out-of-universe evaluation*. **Data in Brief**, 54, 110262.
     - Sousa, M. R., Gama, J., & Brandão, E. (2016). *A new dynamic modeling framework for credit risk assessment*. **Expert Systems with Applications**, 45, 341–351.
     - Crook, J. N., Edelman, D. B., & Thomas, L. C. (2007). *Recent developments in consumer credit risk assessment*. **European Journal of Operational Research**, 183(3), 1447–1465.
   - *Síntese metodológica:* Em horizontes de 12 meses, o rótulo verdadeiro sofre *verification latency* mínima de um ano após a concessão. Qualquer protocolo adaptativo realista precisa separar estritamente covariáveis observáveis no ato da decisão ($X_t$) de rótulos maduros ($y_{t - \Delta}$, com $\Delta \ge 4$ a $5$ trimestres).

2. **Correção de *Prior* e Hierarquia de Calibração (Elkan, 2001; Saerens et al., 2002; Van Calster et al., 2019):**
   - *Referências:*
     - Elkan, C. (2001). *The foundations of cost-sensitive learning*. **IJCAI**, 973–978.
     - Saerens, M., Latinne, P., & Decaestecker, C. (2002). *Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure*. **Neural Computation**, 14(1), 21–41.
     - Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., & Steyerberg, E. W. (2019). *Calibration: the Achilles heel of predictive analytics*. **BMC Medicine**, 17, 230.
   - *Distinção conceitual obrigatória para o `QuantumCredit`:*
     - **Adaptação da representação ($\phi(X_t)$):** atua no espaço de entrada para preservar sensibilidade geométrica/angular frente a deslocamentos de covariáveis, **não** sendo capaz de corrigir mudanças exógenas na taxa base de inadimplência ($P_t(Y=1)$).
     - **Calibração probabilística:** avaliada via `Brier Score`, `Brier Skill Score`, `Calibration Intercept` (*calibration-in-the-large*, sensível a desvios de taxa média) e `Calibration Slope` (sensível a sobreajuste/extremos), exigindo correção explícita de Bayes/Elkan sempre que o treinamento utilizar prevalência artificial enriquecida.

---

## 4. Trabalhos de QML em *Credit Scoring* e Lacuna Investigada

Estudos recentes aplicaram circuitos variacionais e kernels quânticos a *credit scoring* estático em bases pequenas ou corporativas — como *Quantum Machine Learning for Credit Scoring* (MDPI *Mathematics*, 2024) e *Empowering Credit Scoring Systems with Quantum-Enhanced Machine Learning* (`arXiv:2404.00015`, 2024). Entretanto, na literatura consultada até o momento:
- Predominam divisões aleatórias estáticas ou bases reduzidas (ex.: *German*, *Australian* ou recortes pequenos), sem separar formalmente `OOS`, `OOT` e `OOU` sob restrição estrita de maturação de rótulos de 12 meses;
- Pouca atenção é dada à equivalência analítica exata entre circuitos rasos comutativos e polinômios trigonométricos clássicos, bem como à saturação da codificação $\arctan$ sob deslocamento macroeconômico de covariáveis.

> **Posicionamento cauteloso (sem alegação de originalidade absoluta, vantagem quântica ou melhora garantida):** O `QuantumCredit` não reivindica vantagem quântica computacional ou preditiva nem assume que a adaptação melhore necessariamente o desempenho. Sua contribuição metodológica reside em formular e testar rigorosamente — com controles clássicos exatos e não lineares estáticos e adaptativos de igual orçamento dimensional sobre `1,47 milhão` de contratos hipotecários reais — os efeitos principais e a interação fatorial entre uma **codificação angular adaptativa suavizada e causalmente restrita (`E2`)** e uma arquitetura não comutativa (`QFM_NC_2L`) sob deslocamento temporal entre safras.

## Etapa 07.5

A investigação liga as decisões sobre seleção de entradas, escala angular, modelos tabulares e calibração às fontes primárias. [Pesquisa direcionada e referências](research/STAGE_07_5_OPTIMIZATION_RESEARCH.md).
