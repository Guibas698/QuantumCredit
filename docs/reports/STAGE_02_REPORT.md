# Relatório Consolidado da Etapa 02 — Auditoria do Dataset e Pilotos de Viabilidade (`STAGE_02_REPORT.md`)

**Projeto:** `QuantumCredit`  
**Data de atualização:** 28/11/2026 (22:11 BRT / `2026-11-29T01:11Z`)  
**Agente responsável pela consolidação atual:** Google Antigravity *(em continuidade à inspeção inicial iniciada pelo OpenAI Codex)*  
**Revisão de código executada no Colab:** `main@732aafacb82cafbe95476cedcdd348e1226dfc76` (`sha256_stage02_py = e5a03b2dcf6e62fe...`)  
**Estado de execução experimental no Google Colab:** **100% CONCLUÍDO (`5/5` notebooks executados e validados com dados reais na conta Google Colab do usuário).**

---

## 1. Resumo Executivo

A Etapa 02 auditou empiricamente os **1.473.200 contratos** do dataset **Freddie Mac — FM DataV2 (`FM12 Red`, horizonte de 12 meses)** (Mushava & Murray, 2024, `PMC11220865`, Mendeley Data v3 `DOI: 10.17632/bzr2rxttvz.3`) e executou integralmente no Google Colab da conta do usuário os 5 estudos de viabilidade (`02_01` a `02_05`), respondendo positivamente — com qualificações metodológicas explícitas — às 7 perguntas norteadoras:

1. **Acessibilidade e eficiência (`02.1`):** Aquisição seletiva via `HTTP 206 Range` baixou apenas **40,89 MiB** em `21,06 s` somados (vs. `1,05 GiB` dos pacotes completos, economia de **96,2%**), e a conversão para caches `.parquet` acelerou a leitura futura de `76–155 s` para **`0,13–0,25 s`** (**ganho de 325× a 720×**).
2. **Qualidade, vazamentos e proxies (`02.2`):** Confirmadas `0` duplicatas, **`0` sobreposições de contratos entre `TRAIN`, `OOS`, `OOT` e `OOU`**, `3.032` positivos em `TRAIN` (`1,1527%`, `IR = 85,75`), **28 colunas elegíveis na concessão** e bloqueio rigoroso de **47 colunas `servicer_*` de vazamento pós-concessão** presentes exclusivamente em `OOU` e de **1.385 indicadores geográficos** com risco de *redlining*.
3. **Dinâmica temporal e adaptação (`02.3`):** Confirmado empiricamente o **Cenário B** — avaliação temporal `2016 → 2018 → 2019` estritamente livre de sobreposição de janelas, capturando o salto de inadimplência da COVID-19 em `OOU` de **`1,37%` (`2019Q1`) para `6,60%` (`2019Q4`)**, enquanto a adaptação supervisionada exige respeitar a maturação de 12 meses (opções sem vazamento `B.1`, `B.2` e `B.3`).
4. **Sinal preditivo clássico (`02.4`):** `LogisticRegression` e `XGBoost` superam consistentemente o `DummyClassifier` (`ROC-AUC = 0,5000`, `AP = 0,0144`) já a partir de `2.000` exemplos, atingindo **`ROC-AUC = 0,6956` / `AP = 0,0348` (`2,41×` Dummy)** em `25.000` contratos naturais e **`ROC-AUC = 0,7012` / `AP = 0,0361` (`2,50×` Dummy)** com enriquecimento controlado de 5% no treino.
5. **Viabilidade quântica e controles não lineares (`02.5`):** **PennyLane `0.45.1`** (`default.qubit` statevector analítico em CPU) aprovou `8/8` testes matemáticos nas 4 arquiteturas (`4q/6q`, `1L/2L`) e transformou **`2.048` contratos reais em apenas `0,159 s` (`4q/1L`) a `0,357 s` (`6q/2L`)**, projetando **`3,87 s` a `8,70 s` para `50.000` contratos**! Na integração piloto (`N=2.048`), o modelo híbrido combinado `4q` atingiu `ROC-AUC = 0,6710` (`F1_OOF = 0,0555`, `Recall = 51,7%`), porém controles clássicos não lineares (`RBF = 0,6834`) alcançaram desempenho comparável/superior — confirmando viabilidade técnica plena **sem alegação de vantagem quântica**.

---

## 2. Situação da Etapa 01 Encontrada no Repositório e Inconsistências Registradas

Ao iniciar esta sessão segundo o protocolo de 8 passos de `AGENTS.md`, verificou-se:
1. **Ausência de homologação formal da Etapa 01:** Em `docs/CHECKLIST.md`, a Etapa 01 encontrava-se em `Aguardando homologação` (`01.6` `Bloqueada` pela ausência do documento nominal do Planejamento Mestre no diretório local e `01.7` `Pendente` de aprovação formal pela conversa principal). Conforme instruído, não se assumiu homologação científica tácita.
2. **Ausência de recomendação prévia de biblioteca quântica e dataset na Etapa 01:** `docs/CONTEXT.md` continha apenas duas referências iniciais sobre QML em crédito (adicionadas pelo Codex), sem fixar ainda `FM DataV2` nem comparar `PennyLane` vs. `Qiskit`. A seleção técnica foi então formalizada e justificada nesta Etapa 02 (`DEC-013`).
3. **Divergência textual sobre plano do Colab (`DEC-009`):** As diretrizes da Etapa 02 mencionam *"Colab gratuito"*, enquanto `DEC-009` (registrada pelo Codex em `AGENTS.md` e `docs/DECISIONS.md` após confirmação do usuário) esclarece que a conta Colab do usuário já dispõe de opções de GPU sem contratação adicional. Ambos os requisitos foram conciliados: zero contratação paga, prioridade para CPU statevector nos circuitos pequenos (4 e 6 qubits) e detecção/registro automático de qualquer GPU alocada (`nvidia-smi`).
4. **Execução anterior interrompida do Codex na Etapa 02:** Entre `20:06` e `20:08` BRT, o Codex criou `configs/fm12_red_v3.json`, `docs/reports/` (vazio) e uma versão preliminar de `src/stage02.py` (que continha `NameError` por ausência de `SPEC`, limiar fixo `0.5` inadequado para prevalência de ~1,15% e não tratava as 49 colunas extras de `OOU`), interrompendo antes de criar os notebooks e atualizar o `HANDOFF.md`. Todo o levantamento válido de offsets/CRCs feito pelo Codex em `configs/fm12_red_v3.json` foi preservado, verificado via HTTP 206 e integrado à versão corrigida.

---

## 3. Dataset Efetivamente Utilizado

- **Nome:** Freddie Mac — `FM DataV2` (*Credit scoring with class imbalance data: An out-of-sample and out-of-time perspective*)
- **Segmento prioritário selecionado:** `FM12 Red` (contratos de taxa fixa com *Credit Score* < 730, horizonte de inadimplência de **12 meses**) + partição correspondente `OutOfUniverse/oouandoot_12_red.sas7bdat`
- **Repositório de origem e versão:** Mendeley Data, **Versão 3** (`https://data.mendeley.com/datasets/bzr2rxttvz/3`, `DOI: 10.17632/bzr2rxttvz.3`)
- **Artigo descritivo revisado por pares:** Mushava, J., & Murray, M. (2024). *Comprehensive credit scoring datasets for robust testing: Out-of-sample, out-of-time, and out-of-universe evaluation*. Data in Brief, 54, 110262 (`PMC11220865`, `DOI: 10.1016/j.dib.2024.110262`)
- **Licença:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Base institucional primária (investigada documentalmente):** Freddie Mac Single-Family Loan-Level Dataset (`https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset` / espelho bruto Zenodo `10.5281/zenodo.8401978`)

---

## 4. Arquivos, Formatos e Tamanhos

O repositório Mendeley v3 disponibiliza `FM DataV2.zip` (`1.076.041.235 B` = `1,002 GiB`, contendo 60 tabelas equivalentes em formatos `CSV/` e `SAS/` para 5 horizontes `FM12..FM60` × `green/red` × `train/OOS/OOT`) e `OutOfUniverse.zip` (`49.938.328 B` = `47,62 MiB`, contendo apenas formato `.sas7bdat` para `FM12` `green` e `red`). O formato **`.sas7bdat`** foi escolhido por ser ~**22× menor** em disco que os CSVs equivalentes (`779–1.245 MB` por CSV) e estar disponível nas 4 partições:

| Partição | Arquivo ZIP Pai (SHA-256 Publicado) | Membro Extraído via HTTP 206 Range | Compactado (MiB) | Descompactado SAS (MiB) | Linhas (Cabeçalho SAS / Artigo) | Colunas |
|---|---|---|---:|---:|---:|---:|
| **`TRAIN`** | `FM DataV2.zip` (`972ae10f...72f45f`) | `FM DataV2/SAS/FM12/red/train.sas7bdat` | 7,70 | 33,25 | 263.029 | 1.468 |
| **`OOS`** | `FM DataV2.zip` (`972ae10f...72f45f`) | `FM DataV2/SAS/FM12/red/oos.sas7bdat` | 7,70 | 33,25 | 263.513 | 1.468 |
| **`OOT`** | `FM DataV2.zip` (`972ae10f...72f45f`) | `FM DataV2/SAS/FM12/red/oot.sas7bdat` | 10,76 | 54,50 | 420.137 | 1.468 |
| **`OOU`** | `OutOfUniverse.zip` (`7cf96f33...aa79`) | `OutOfUniverse/oouandoot_12_red.sas7bdat` | 14,73 | 72,50 | 526.521 | 1.517 |
| **Total Seletivo** | — | **4 partições `FM12 Red`** | **40,89 MiB** | **193,50 MiB** | **1.473.200** | — |

*(Hashes `SHA-256` reais extraídos e validados no Google Colab em `2026-11-29T00:08:46Z` — ver [arquivos_adquiridos.json](../../results/stage02/dataset/arquivos_adquiridos.json): `TRAIN = 71bd77a7301e1ad3ffb83099dba5fd1f82d004953f0a47bf253e4f092844a05c` (`2,51 s`), `OOS = 9774206c8be70650377c5da0c531d78edc597a8beb0008e858ac92344f95a88f` (`2,79 s`), `OOT = d15e50f178455b0f6dce0a58bf622008be0722d251f1e6bde87d7ca79d4923b4` (`12,31 s`), `OOU = f29fc1b19e0b1a6bfa17c2104442350ddf5640a868717eaa6a4a284ec0ed97dc` (`3,45 s`). Caches `.parquet` seletivos gerados em `3,62` a `6,36 MiB`, com leitura entre `0,13 s` e `0,25 s` — ganho de `325x` a `720x` sobre SAS.)*

---

## 5. Distribuição das Classes

Auditada empiricamente linha a linha sobre os `1.473.200` contratos reais no Google Colab (`02_02_dataset_audit.ipynb` — ver [distribuicao_classes.csv](../../results/stage02/dataset/distribuicao_classes.csv), zero rótulos ausentes em todas as partições):

| Partição | Total de Contratos (`N`) | Adimplentes (`DFlag=0`) | Inadimplentes (`DFlag=1`) | Prevalência Positiva Medida | Razão de Desbalanceamento Medida (`IR`) |
|---|---:|---:|---:|---:|---:|
| **`TRAIN` (2016)** | 263.029 | 259.997 | **3.032** | **1,1527%** | **85,75** *(86 no artigo)* |
| **`OOS` (2016)** | 263.513 | 260.447 | **3.066** | **1,1635%** | **84,95** *(85 no artigo)* |
| **`OOT` (2018)** | 420.137 | 414.392 | **5.745** | **1,3674%** | **72,13** *(72 no artigo)* |
| **`OOU` (2019→COVID)** | 526.521 | 500.459 | **26.062** | **4,9499%** | **19,20** *(19 no artigo)* |

---

## 6. Atributos Elegíveis e Taxonomia (Classes A–E)

A auditoria empírica completa (`1.517` colunas distintas — ver [dicionario_dados.csv](../../results/stage02/dataset/dicionario_dados.csv) e [atributos_elegiveis.csv](../../results/stage02/dataset/atributos_elegiveis.csv)) confirmou:

- **Elegíveis para o modelo inicial (Classe A — comprovadamente disponíveis na concessão, sem proxies geográficos/institucionais: 28 colunas):**
  - **8 atributos financeiros numéricos principais:** `Credit_Score`, `Debt_to_income`, `OLoan_to_value`, `CLoan_to_value`, `Original_amount`, `OEIR`, `Mortgage_Insurance`, `Loan_term`.
  - **2 atributos estruturais escalares/binários de concessão:** `Number_of_units`, `Single_borrower`.
  - **18 indicadores categóricos de concessão (5 grupos):** `is_Loan_purpose_*` (compra, refinanciamento com/sem troco), `is_First_time_*` (primeiro imóvel), `is_Occupancy_status_*` (residência primária, secundária, investimento), `is_Origination_channel_*` (varejo, corretor, correspondente, TPO) e `is_Property_type_*` (tipo da unidade habitacional).
- **Excluídos com justificativa formal (1.489 colunas):**
  - **Classe A (Excluídos por proxy demográfico / *redlining* e esparsidade — 1.385 colunas):** `postalcode_*` (893), `msa_*` (438), `is_property_state_*` (54).
  - **Classe A (Excluídos por drift institucional de participação de mercado — 49 colunas):** `seller_*` (49).
  - **Classe A (Excluídos por mudança estrutural de política de subscrição / quase-constância — 5 colunas):** `ACE_Loans`, `Full_Appraisal`, `Other_Appraisal`, `is_Prepayment_penalty_*` / `Prepayment_penalty_mortgage`.
  - **Classe B (Excluídos por indisponibilidade na concessão / vazamento pós-concessão — 47 colunas):** `servicer_*` (47 colunas presentes apenas em `OOU`).
  - **Classe C (Identificadores e metadados temporais — 2 colunas):** `Loanref` e `Orgination_year`.
  - **Classe D (Variável-alvo — 1 coluna):** `DFlag`.
  - **Classe E (Não confirmadas — 0 colunas).**

---

## 7. Auditoria de Qualidade e Códigos Especiais

Resultados empíricos medidos no Google Colab (`02_02_dataset_audit.ipynb`, `345,00 s`, RSS pico `904,9 MiB` — ver [qualidade_atributos.csv](../../results/stage02/dataset/qualidade_atributos.csv) e [auditoria_completa.json](../../results/stage02/dataset/auditoria_completa.json)):
- **Unicidade e independência entre partições:** `0` IDs duplicados internos, `0` linhas duplicadas (`hash64`) e **`0` sobreposições de `Loanref` entre todos os pares de partições (`TRAIN`, `OOS`, `OOT`, `OOU`)**.
- **Valores infinitos e códigos especiais remanescentes:** `0` infinitos em toda a base; códigos especiais da Freddie Mac (`999`/`9999`) já haviam sido convertidos pelos autores em `NaN` nativo (`0` sentinelas residuais nos 8 atributos financeiros, mantendo nossa máscara defensiva ativa).
- **Valores ausentes e extremos em `TRAIN` (8 atributos financeiros):**
  - `credit_score`: `0` nulos (`436` a `729`, mediana `699` — confirma corte `< 730` do segmento Red).
  - `debt_to_income`: `21.399` nulos (`8,14%`, intervalo `1%` a `50%`, mediana `37%` — tratado por imputação mediana no treino).
  - `cloan_to_value` e `oloan_to_value`: `5` e `2` nulos respectivamente (medianas `80%` e `79%`, `p99 = 103%` e `97%`, com outliers pontuais até `668%` e `663%`).
  - `original_amount` (`$6k` a `$1,035M`, mediana `$204k`), `oeir` (`2,25%` a `6,00%`, mediana `3,875%`), `mortgage_insurance` (`0%` a `50%`), `loan_term` (`96` a `360` meses, mediana `360`): `0` nulos.
- **Colunas constantes detectadas:** `44` colunas constantes em `TRAIN`, `44` em `OOS`, `43` em `OOT` e `83` em `OOU` (concentradas nos indicadores esparsos excluídos).

---

## 8. Riscos de Vazamento Identificados e Mitigados

1. **Vazamento pós-concessão real detectado em `OOU` (`servicer_*`):** As 47 colunas `servicer_*` remanescentes em `oouandoot_12_red.sas7bdat` refletem o administrador na última atividade do contrato (créditos deteriorados migram para *special servicers*). Foram bloqueadas como **Classe B** e descartadas na projeção de colunas.
2. **Incompatibilidade / atalho temporal (`Orgination_year` e `Loanref`):** `Orgination_year` existe apenas em `OOU` e `Loanref` contém `YYQQ` + número sequencial; ambos são estritamente removidos de $X$.
3. **Vazamento de pré-processamento e limiar:** Imputação (`SimpleImputer`), padronização (`StandardScaler`), `OneHotEncoder`, redução `PCA` e seleção de limiar de decisão (`StratifiedKFold` OOF maximizando F1) são ajustados **exclusivamente sobre o subconjunto de treinamento**, sem consultar validação nem tocar em `OOS`, `OOT` ou `OOU`.

---

## 9. Cronologia das Coortes e 10. Viabilidade da Adaptação Temporal

Validada empiricamente no Google Colab (`02_03_temporal_audit.ipynb`, `419,01 s`, RSS pico `969,7 MiB` — ver [TEMPORAL_AUDIT.md](../TEMPORAL_AUDIT.md) e [coortes_linha_do_tempo.csv](../../results/stage02/temporal/coortes_linha_do_tempo.csv)):
- **Coortes e dinâmica real de inadimplência medida:**
  - `TRAIN` (`2016`): `2016Q1` (`51.154`, `0,99%`), `2016Q2` (`67.084`, `1,06%`), `2016Q3` (`72.834`, `1,07%`), `2016Q4` (`71.957`, `1,44%`).
  - `OOS` (`2016`): `2016Q1` (`50.764`, `1,04%`), `2016Q2` (`67.696`, `0,99%`), `2016Q3` (`72.843`, `1,07%`), `2016Q4` (`72.210`, `1,52%`).
  - `OOT` (`2018`, zero sobreposição com janela 2016–2017): `2018Q1` (`99.054`, `1,33%`), `2018Q2` (`117.727`, `1,37%`), `2018Q3` (`107.975`, `1,39%`), `2018Q4` (`95.381`, `1,38%`).
  - `OOU` (`2019` acompanhado em `2020`, `Orgination_year = 2019` em 100% dos registros): captura de forma nítida a chegada do choque da pandemia COVID-19 — **`2019Q1 = 1,37%`** (janela fecha em mar/2020, ainda no patamar pré-COVID) → **`2019Q2 = 3,92%`** → **`2019Q3 = 6,28%`** → **`2019Q4 = 6,60%`** (quase **5× o risco base**).
- **Enquadramento confirmado:** **Cenário B — Avaliação temporal viável, adaptação supervisionada limitada no recorte publicado** (ausência de `2017` impede recalibração supervisionada antes de `2018`, mantendo válidas as 3 opções sem vazamento `B.1`, `B.2` e `B.3` descritas em `TEMPORAL_AUDIT.md`).

---

## 11. Resultados dos Modelos Clássicos (`02_04_classical_pilot.ipynb`)

Validados empiricamente no Google Colab (`2026-11-29T01:02:39Z`, `97,28 s`, RSS pico `910,8 MiB` — ver [metricas_classicas.csv](../../results/stage02/classical/metricas_classicas.csv) e [curvas_pr_calibracao.png](../../results/stage02/classical/curvas_pr_calibracao.png)) sobre a divisão cronológica interna exclusiva de `TRAIN` (`2016Q1–Q3`: `191.072` contratos, `1,044%` positivos → validação natural `2016Q4`: `71.957` contratos, `1.037` positivos = **`1,4411%`**; `OOS`, `OOT` e `OOU` intocados):

| Regime / `n_train` (`positivos`) | Modelo | Average Precision (`AP`) | `ROC-AUC` | `Brier` | `LogLoss` | Limiar OOF | `F1` (OOF) | `Recall` (OOF) | Treino (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural `2.000` (`23`) | `M0_Dummy` | 0,0144 | 0,5000 | 0,01421 | 0,0758 | 0,5000 | 0,0000 | 0,0000 | 0,02 |
| Natural `2.000` (`23`) | `M1_LogisticRegression` | **0,0276** | **0,6365** | 0,01424 | 0,0775 | 0,0739 | 0,0466 | 0,0415 | 0,03 |
| Natural `2.000` (`23`) | `M2_XGBoost` | 0,0238 | 0,6228 | 0,01441 | 0,0814 | 0,2437 | 0,0055 | 0,0029 | 0,07 |
| Natural `5.000` (`53`) | `M1_LogisticRegression` | **0,0279** | **0,6588** | **0,01419** | **0,0753** | 0,0366 | 0,0599 | 0,1041 | 0,22 |
| Natural `5.000` (`53`) | `M2_XGBoost` | 0,0267 | 0,6528 | 0,01427 | 0,0779 | 0,0784 | 0,0302 | 0,0241 | 0,12 |
| Natural `10.000` (`95`) | `M1_LogisticRegression` | **0,0305** | 0,6734 | **0,01416** | **0,0748** | 0,0322 | **0,0612** | 0,0945 | 0,12 |
| Natural `10.000` (`95`) | `M2_XGBoost` | 0,0293 | **0,6800** | 0,01420 | 0,0757 | 0,1035 | 0,0149 | 0,0087 | 0,23 |
| Natural `25.000` (`243`) | `M1_LogisticRegression` | **0,0348** *(2,41×)* | **0,6956** | **0,01413** | **0,0733** | 0,0493 | 0,0329 | 0,0212 | 0,19 |
| Natural `25.000` (`243`) | `M2_XGBoost` | 0,0315 *(2,18×)* | 0,6784 | 0,01414 | 0,0744 | 0,0458 | 0,0386 | 0,0318 | 0,41 |
| Enriquecido 5% `5.000` (`250`) | `M1_LogReg_enr5pct` | **0,0361** *(2,50×)* | **0,7012** | 0,01596 | 0,0868 | 0,0884 | **0,0715** | **0,3124** | 0,08 |
| Enriquecido 5% `5.000` (`250`) | `M2_XGBoost_enr5pct` | 0,0329 *(2,28×)* | 0,6851 | 0,01606 | 0,0870 | 0,0577 | 0,0554 | **0,4667** | 0,17 |

- **Interpretação científica:** Ambos os modelos superam consistentemente o `DummyClassifier` desde `n = 2.000`, escalando de forma monotônica até `ROC-AUC = 0,6956` / `AP = 0,0348` (`2,41×` a prevalência base) em `n = 25.000` natural (melhorando também `Brier` e `LogLoss`) e `ROC-AUC = 0,7012` / `AP = 0,0361` (`2,50×`) com enriquecimento estratificado de 5% no treino (cujo deslocamento esperado em `Brier`/`LogLoss` confirma empiricamente a necessidade de não tratar probabilidades enriquecidas como calibradas sem ajuste de *prior*). Com limiar fixo `0,50`, todos os modelos naturais produziram `F1 = 0,0000`, validando o uso de limiares OOF derivados exclusivamente no treino.

---

## 12. Circuitos Quânticos Implementados, 13. Benchmark Quântico e 14. Integração Híbrida (`02_05_quantum_feasibility.ipynb`)

Validados empiricamente no Google Colab (`2026-11-29T01:05:31Z`, PennyLane `0.45.1`, `89,12 s`, RSS pico `1.096,5 MiB` — ver [benchmark_quantico.csv](../../results/stage02/quantum/benchmark_quantico.csv), [integracao_piloto.csv](../../results/stage02/quantum/integracao_piloto.csv), [validacao_matematica.json](../../results/stage02/quantum/validacao_matematica.json) e [benchmark_quantico.png](../../results/stage02/quantum/benchmark_quantico.png)):

- **Formulação matemática e validação (`8/8` propriedades aprovadas no PennyLane `0.45.1`):**
  $$x \xrightarrow{\text{Prep + PCA}_n\text{ (treino)}} z \in \mathbb{R}^n \xrightarrow{\theta_i = 2\arctan(z_i / \sigma_{\text{train},i})} |\psi(\theta)\rangle = \prod_{\ell=1}^{L}\left(\prod_{i=0}^{n-2}\text{CNOT}_{i,i+1}\bigotimes_{i=0}^{n-1} R_Y(\theta_i)\right)|0\rangle^{\otimes n}$$
  medindo $\phi_Q(x) = (\langle Z_0\rangle,\dots,\langle Z_{n-1}\rangle,\langle Z_0 Z_1\rangle,\dots,\langle Z_{n-2}Z_{n-1}\rangle) \in [-1,1]^{2n-1}$. Norma $\|\psi\|_2 = 1,0$, equivalência exata com o simulador analítico NumPy (`atol=1e-11`), `0` colunas constantes, posto centrado completo (`7/7` em `4q` com `57,15%` da variância PCA; `11/11` em `6q` com **`72,29%` da variância PCA**).

### 13.1. Benchmark Computacional Medido em Dados Reais (`TRAIN`, CPU Statevector Analítico)

| Qubits | Camadas (`L`) | Portas (`RY` + `CNOT`) | Observáveis | Tempo Medido (`128`) | Tempo Medido (`512`) | Tempo Medido (`2.048`) | Tempo / Exemplo (`2.048`) | Projeção Linear `10.000` *(estimada)* | Projeção Linear `50.000` *(estimada)* | Correlação Máx. Observáveis |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | 1 | 7 (4+3) | 7 | 0,0134 s | 0,0488 s | **0,1587 s** | 0,0775 ms | **0,77 s** | **3,87 s** | 0,6254 |
| **4** | 2 | 14 (8+6) | 7 | 0,0180 s | 0,0616 s | **0,2292 s** | 0,1119 ms | **1,12 s** | **5,60 s** | 0,8730 |
| **6** | 1 | 11 (6+5) | 11 | 0,0217 s | 0,0757 s | **0,2553 s** | 0,1247 ms | **1,25 s** | **6,23 s** | 0,6849 |
| **6** | 2 | 22 (12+10) | 11 | 0,0283 s | 0,0855 s | **0,3565 s** | 0,1741 ms | **1,74 s** | **8,70 s** | 0,9217 |

*(Observação técnica: o broadcasting vetorizado em lotes de 64 tornou o Quantum Feature Map fixo extremamente leve em CPU; caso a Etapa 03 avalie circuitos variacionais treináveis via parameter-shift, o custo por época multiplicará essas avaliações por $2 \times N_{\text{parâmetros}}$.)*

### 14.1. Integração Experimental Mínima e Controles Não Lineares Clássicos (`n_train = 2.048` [`25` pos.], `n_val = 2.048` [`29` pos.])

| Modelo | Família | Dimensão | `Average Precision` | `ROC-AUC` | `Brier` | `LogLoss` | `F1` (OOF) | `Recall` (OOF) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A_LogReg_Classico` | Clássico base | 27 | **0,0342** | 0,6693 | 0,01402 | 0,0755 | 0,0000 | 0,0000 |
| `B_LogReg_Quantico_4q` | Quântico puro (4q/1L) | 7 | 0,0213 | 0,5953 | 0,01395 | 0,0740 | 0,0000 | 0,0000 |
| `C_LogReg_Combinado_4q` | Híbrido clássico+quântico | 34 | 0,0316 | **0,6710** | 0,01403 | 0,0759 | **0,0555** | **0,5172** |
| `D_Controle_trig_classico_4d` | Controle clássico não linear | 11 | 0,0223 | 0,6593 | 0,01397 | 0,0734 | 0,0000 | 0,0000 |
| `D_Controle_polinomial_grau2_4d` | Controle clássico não linear | 14 | 0,0242 | 0,6644 | 0,01397 | 0,0736 | 0,0000 | 0,0000 |
| `D_Controle_rbf_aleatorio_4d` | Controle clássico não linear | 7 | 0,0251 | **0,6834** | **0,01393** | **0,0724** | 0,0540 | **0,6552** |
| `B_LogReg_Quantico_6q` | Quântico puro (6q/1L) | 11 | 0,0172 | 0,5873 | 0,01405 | 0,0757 | 0,0230 | 0,1379 |
| `C_LogReg_Combinado_6q` | Híbrido clássico+quântico | 38 | 0,0270 | 0,6533 | 0,01412 | 0,0776 | 0,0000 | 0,0000 |
| `D_Controle_trig_classico_6d` | Controle clássico não linear | 17 | 0,0246 | 0,6576 | 0,01403 | 0,0747 | 0,0233 | 0,0345 |
| `D_Controle_polinomial_grau2_6d` | Controle clássico não linear | 27 | 0,0279 | 0,6267 | 0,01411 | 0,0818 | 0,0286 | 0,0345 |
| `D_Controle_rbf_aleatorio_6d` | Controle clássico não linear | 11 | 0,0168 | 0,5229 | 0,01403 | 0,0768 | 0,0272 | 0,0690 |

- **Leitura científica rigorosa (sem alegação de vantagem quântica):** Com apenas `25` inadimplentes no treino (`2.048` linhas), comprimir 27 atributos em 4–6 componentes PCA reduz o desempenho do embedding quântico isolado (`AUC ~ 0,59` vs `0,67` clássico), enquanto a fusão híbrida `C_LogReg_Combinado_4q` preserva o sinal (`AUC = 0,6710`, maior `F1 = 0,0555`). Contudo, os controles não lineares clássicos (`RBF 4d AUC = 0,6834`) mostram desempenho equivalente/ligeiramente superior nessa escala reduzida — provando empiricamente a importância de manter controles não lineares clássicos pareados e escalar para `10k–50k` exemplos com regularização adequada na Etapa 03.
- **Recomendação de qubits iniciais:** **6 qubits (1 camada ou 2 camadas com rotações distintas `RY`+`RZ`)**, pois retém `72,29%` da variância PCA (vs. `57,15%` em 4q) e custa apenas `~6,2 s` projetados para `50.000` contratos, mantendo `4 qubits` como ablação de baixo custo.

---

## 15. Consumo de Recursos Medido

- **Ambiente Google Colab do usuário (5 execuções reais):** VMs Linux x86_64 com GPU **`NVIDIA Tesla T4 (15.360 MiB VRAM, driver 580.82.07)`** alocada (`12,67 GiB` RAM / `2` vCPUs nas tarefas `02.1`, `02.3`, `02.4`, `02.5` e `51,0 GiB` High-RAM / `8` vCPUs na tarefa `02.2`).
- **Tempos totais e picos de memória RSS medidos:**
  - `02_01_dataset_acquisition`: `453,21 s` | RSS pico `889,3 MiB`
  - `02_02_dataset_audit`: `345,00 s` | RSS pico `904,9 MiB`
  - `02_03_temporal_audit`: `419,01 s` | RSS pico `969,7 MiB`
  - `02_04_classical_pilot`: `97,28 s` | RSS pico `910,8 MiB`
  - `02_05_quantum_feasibility`: `89,12 s` | RSS pico `1.096,5 MiB`
  - **Total acumulado das 5 execuções independentes:** `1.403,62 s` (`~23,4 min`, incluindo reaquisições por abas independentes; em sessão compartilhada com Parquet já gerado, `02.4 + 02.5` somam `< 3 min`!) e **pico máximo global de RAM de apenas `1,07 GiB`**.

---

## 16. Arquivos Criados e Modificados na Etapa 02

- **Código modular e configuração:** [src/stage02.py](../../src/stage02.py), [configs/fm12_red_v3.json](../../configs/fm12_red_v3.json), [.gitignore](../../.gitignore).
- **Testes locais leves:** [tests/test_stage02_unit.py](../../tests/test_stage02_unit.py), [tests/test_notebooks_structure.py](../../tests/test_notebooks_structure.py).
- **Notebooks Google Colab:**
  - [notebooks/02_01_dataset_acquisition.ipynb](../../notebooks/02_01_dataset_acquisition.ipynb)
  - [notebooks/02_02_dataset_audit.ipynb](../../notebooks/02_02_dataset_audit.ipynb)
  - [notebooks/02_03_temporal_audit.ipynb](../../notebooks/02_03_temporal_audit.ipynb)
  - [notebooks/02_04_classical_pilot.ipynb](../../notebooks/02_04_classical_pilot.ipynb)
  - [notebooks/02_05_quantum_feasibility.ipynb](../../notebooks/02_05_quantum_feasibility.ipynb)
- **Relatórios e governança:** [docs/TEMPORAL_AUDIT.md](../TEMPORAL_AUDIT.md), [docs/reports/STAGE_02_REPORT.md](STAGE_02_REPORT.md), [README.md](../../README.md), [notebooks/README.md](../../notebooks/README.md), [docs/CONTEXT.md](../CONTEXT.md), [docs/DECISIONS.md](../DECISIONS.md), [docs/CHECKLIST.md](../CHECKLIST.md), [docs/HANDOFF.md](../HANDOFF.md) e diretórios `results/stage02/{dataset,temporal,classical,quantum}/`.

---

## 17. Notebooks Efetivamente Executados no Colab vs. 18. Notebooks Pendentes

- **Efetivamente executados no Google Colab até o momento (`5/5` — 100% concluídos):**
  1. `notebooks/02_01_dataset_acquisition.ipynb` — **Executado e validado** em `2026-11-29T00:08:46Z` (`main@732aafa`, GPU `Tesla T4 15360 MiB`, `453,21 s`, RSS pico `889,3 MiB`).
  2. `notebooks/02_02_dataset_audit.ipynb` — **Executado e validado** em `2026-11-29T00:20:19Z` (`main@732aafa`, 8 vCPUs, 51 GiB RAM + `Tesla T4 15360 MiB`, `345,00 s`, RSS pico `904,9 MiB`).
  3. `notebooks/02_03_temporal_audit.ipynb` — **Executado e validado** em `2026-11-29T00:45:25Z` (`main@732aafa`, GPU `Tesla T4 15360 MiB`, `419,01 s`, RSS pico `969,7 MiB`).
  4. `notebooks/02_04_classical_pilot.ipynb` — **Executado e validado** em `2026-11-29T01:02:39Z` (`main@732aafa`, GPU `Tesla T4 15360 MiB`, `97,28 s`, RSS pico `910,8 MiB`).
  5. `notebooks/02_05_quantum_feasibility.ipynb` — **Executado e validado** em `2026-11-29T01:05:31Z` (`main@732aafa`, PennyLane `0.45.1`, GPU `Tesla T4 15360 MiB`, `89,12 s`, RSS pico `1.096,5 MiB`).
- **Pendentes de execução no Google Colab pelo usuário (`0/5`):** **Nenhum.**

---

## 19. Avaliação dos Critérios de Continuidade (`G1`–`G5`)

| Gate | Critério | Classificação Final | Fundamentação Objetiva |
|---|---|---|---|
| **G1** | **Dados** | **Atendido** | **Validado empiricamente (`02_01` e `02_02`):** `1.473.200` contratos íntegros (`SHA-256`/`CRC32`), `0` duplicatas, `0` sobreposições entre partições, `3.032` positivos em `TRAIN` (`1,1527%`) e `28` colunas elegíveis na concessão livres de vazamento. |
| **G2** | **Metodologia temporal** | **Atendido** | **Validado empiricamente (`02_03`):** coortes trimestrais `2016Q1–Q4`, `2018Q1–Q4` e `2019Q1–Q4` verificadas sem sobreposição de janelas, regime COVID-19 medido (`1,37% → 6,60%`) e **Cenário B** formalmente estabelecido com regras de maturação de 12 meses sem vazamento. |
| **G3** | **Viabilidade clássica** | **Atendido** | **Validado empiricamente (`02_04`):** pipeline funcional e livre de vazamento em `TRAIN`, superando consistentemente o `DummyClassifier` (`ROC-AUC` de `0,5000` para `0,6956` natural / `0,7012` enriquecido; `AP` até `2,50×` a base) em `< 0,5 s` de treino por modelo. |
| **G4** | **Viabilidade quântica** | **Atendido** | **Validado empiricamente (`02_05`):** circuitos PennyLane `4q` e `6q` (`1L` e `2L`) aprovados em `8/8` testes matemáticos, posto completo (`7/7` e `11/11`), transformação de `2.048` exemplos reais em `0,16–0,36 s` (`50k` projetado em `< 9 s`) e integração híbrida funcional. |
| **G5** | **Reprodutibilidade** | **Atendido** | **Validado integralmente:** repositório `Guibas698/QuantumCredit` publicado (`main@732aafa`), 5 notebooks executados via *Executar tudo* no Colab, sementes/hashes/manifestos registrados e artefatos compactos organizados em `results/stage02/` e `resultados_experimentos_colab/`. |

---

## 20. Limitações e Bloqueadores

1. **Restrição metodológica estrutural do Cenário B (`FM12 Red`):** A ausência deliberada da safra `2017` no `FM DataV2` impede recalibração supervisionada intermediária entre `Train (2016)` e `OOT (2018)`, e o horizonte de 12 meses impõe defasagem mínima de 4 a 5 trimestres para maturação sem vazamento dos rótulos `DFlag`.
2. **Assimetria de esquema em `OOU` (`servicer_*`):** As 47 colunas `servicer_*` remanescentes em `oouandoot_12_red.sas7bdat` representam risco crítico de *target leakage* pós-concessão e devem permanecer bloqueadas em todas as etapas futuras.
3. **Compressão dimensional e variância em amostras pequenas no QML:** Com `2.048` contratos (`25` inadimplentes), comprimir 27 atributos em 4–6 componentes PCA perde informação linear quando o vetor quântico é usado isoladamente, e a repetição idêntica de `RY(θ)` na 2ª camada eleva a correlação entre observáveis (`0,87–0,92`).

---

## 21. Parecer Científico Final da Etapa 02 e 22. Recomendação Fundamentada

> **Parecer Final Fundamentado:** **`VIÁVEL COM RESSALVAS`**

**Recomendações científicas objetivas para deliberação da conversa principal antes da Etapa 03:**
1. **Manter o dataset `FM12 Red` com filtragem estrita de esquema:** Preservar os `28` atributos de concessão (8 financeiros + 20 estruturais/originação), bloqueando permanentemente `servicer_*`, `Orgination_year`, `Loanref` e os `1.385` indicadores geográficos.
2. **Definir formalmente o protocolo de adaptação temporal sob o Cenário B:** Escolher na conversa principal entre **(B.1)** adaptação não supervisionada a *covariate shift* (usando apenas $X_t$ na concessão, preservando 100% de `OOT` e `OOU` como testes puros), **(B.2)** atualização supervisionada escalonada com defasagem realista (`Train 2016 + OOT 2018Q1` já maduro → avaliação em `OOU 2019Q3–Q4`), ou **(B.3)** extração seletiva da safra `2017` na base institucional Freddie Mac SFLLD.
3. **Arquitetura quântica e controles para a Etapa 03:** Adotar **6 qubits** como configuração principal (mantendo `4 qubits` como ablação), diversificar rotações em múltiplas camadas (`RY` + `RZ` / pesos de *data re-uploading* para reduzir colinearidade), escalar o treinamento híbrido para `10.000–50.000` exemplos com regularização calibrada via OOF (viabilizado pelo custo `< 9 s` do feature map) e **manter obrigatoriamente os controles clássicos não lineares (`RBF`, polinomial e trigonométrico)** para distinguir rigorosamente efeito quântico de mera expansão não linear.
4. **Aguardar homologação formal:** Conforme `AGENTS.md`, a Etapa 03 **não** deve ser iniciada até a revisão e homologação deste relatório pela conversa principal de planejamento científico.
