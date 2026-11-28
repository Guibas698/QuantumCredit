# Relatório Consolidado da Etapa 02 — Auditoria do Dataset e Pilotos de Viabilidade (`STAGE_02_REPORT.md`)

**Projeto:** `QuantumCredit`  
**Data de atualização:** 28/11/2026  
**Agente responsável pela consolidação atual:** Google Antigravity *(em continuidade à inspeção inicial iniciada pelo OpenAI Codex)*  
**Estado de execução experimental no Google Colab:** **Notebooks prontos e validados estruturalmente; aguardando execução na conta Google Colab do usuário** *(nenhum resultado empírico de execução no Colab foi inventado ou marcado como concluído).*

---

## 1. Resumo Executivo

A Etapa 02 estruturou, auditou documentalmente/estruturalmente e implementou integralmente os 5 experimentos de viabilidade do **QuantumCredit** sobre o dataset **Freddie Mac — FM DataV2 (`FM12 Red`, horizonte de 12 meses)** publicado por Mushava & Murray (2024, `PMC11220865`, Mendeley Data v3 `DOI: 10.17632/bzr2rxttvz.3`).

Principais conclusões já estabelecidas com evidência verificável (inspeção de metadados HTTP `206`, diretório central dos arquivos `.zip`, cabeçalhos SAS e artigo primário `PMC11220865`):
1. **Acessibilidade e seletividade confirmadas:** O Mendeley Data v3 suporta requisições parciais `HTTP 206 Range`, permitindo baixar exclusivamente os 4 membros `.sas7bdat` de `FM12 Red` (**40,89 MiB / 42,87 MB compactados** → **193,50 MiB / 202,90 MB em disco**), evitando o download integral de **1,05 GiB (1,126 GB)** dos arquivos `.zip` completos (economia de **96,2%** de tráfego).
2. **Descoberta crítica de vazamento e incompatibilidade de esquema em `OOU`:** Enquanto `TRAIN`, `OOS` e `OOT` possuem exatamente **1.468 colunas**, o arquivo `OutOfUniverse/oouandoot_12_red.sas7bdat` (`OOU`) possui **1.517 colunas** (+49 colunas), contendo **47 indicadores `servicer_*` (administrador na última atividade do empréstimo — vetor clássico de *target leakage* pós-concessão)**, além de `Prepayment_penalty_mortgage` e `Orgination_year`. Nosso pipeline bloqueia integralmente essas variáveis.
3. **Descoberta de proxies sensíveis e alta esparsidade:** Dos 1.468 campos de `TRAIN`, **1.385 colunas** são indicadores geográficos (`893 postalcode_*`, `438 msa_*`, `54 is_property_state_*`), que representam forte risco de proxy demográfico (*redlining*) e esparsidade extrema, sendo excluídas do modelo inicial. Todos os **8 atributos financeiros candidatos** estão presentes e confirmados na concessão.
4. **Enquadramento temporal no Cenário B:** Os autores omitiram intencionalmente a safra `2017` em `FM12` para eliminar sobreposição entre a janela de desempenho de `Train/OOS` (`2016`, desfechos até `2017-12-31`) e as concessões de `OOT` (`2018`). Assim, a **avaliação temporal (`2016 → 2018 → 2019`) é plenamente viável e livre de vazamento**, mas a **adaptação supervisionada** é estruturalmente limitada no recorte publicado (**Cenário B**), exigindo adaptação não supervisionada a *covariate shift*, janela escalonada com defasagem causal $\ge 4$–$5$ trimestres ou suplementação da safra `2017` via base institucional Freddie Mac.
5. **Engenharia e validação matemática prontas para o Colab:** O módulo `src/stage02.py` e os 5 notebooks (`02_01` a `02_05`) foram aprovados em **15/15 testes automatizados (`pytest`)**, restando apenas a execução na conta Google Colab do usuário para coleta das métricas empíricas reais.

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

*(Os hashes `SHA-256` individuais de cada `.sas7bdat` extraído e dos caches `.parquet` serão gravados automaticamente em `results/stage02/dataset/arquivos_adquiridos.json` na execução de `02_01_dataset_acquisition.ipynb`.)*

---

## 5. Distribuição das Classes

Conforme reportado nas Tabelas 2 e 3 de `PMC11220865` para `FM12 Red` (definição de `DFlag = 1`: 3 ou mais prestações em atraso em até 12 meses pós-concessão; `IR = N_0 / N_1`), a confirmar empiricamente por `02_02_dataset_audit.ipynb`:

| Partição | Total de Contratos (`N`) | Razão de Desbalanceamento Publicada (`IR`) | Inadimplentes Estimados (`DFlag=1`) | Prevalência Positiva Estimada | Contagem Exata Verificada no Colab |
|---|---:|---:|---:|---:|---|
| **`TRAIN` (2016)** | 263.029 | 86 | ~3.023 | ~1,15% | *Pendente (`02_02_dataset_audit.ipynb`)* |
| **`OOS` (2016)** | 263.513 | 85 | ~3.064 | ~1,16% | *Pendente (`02_02_dataset_audit.ipynb`)* |
| **`OOT` (2018)** | 420.137 | 72 | ~5.755 | ~1,37% | *Pendente (`02_02_dataset_audit.ipynb`)* |
| **`OOU` (2019→COVID)** | 526.521 | 19 | ~26.326 | ~5,00% | *Pendente (`02_02_dataset_audit.ipynb`)* |

---

## 6. Atributos Elegíveis e Taxonomia (Classes A–E)

A inspeção direta do esquema SAS identificou todas as **1.517 colunas distintas** (`1.468` em `TRAIN/OOS/OOT` + `49` extras em `OOU`):

- **Elegíveis para o modelo inicial (Classe A — comprovadamente disponíveis na concessão, sem proxies geográficos/institucionais: 29 colunas):**
  - **8 atributos financeiros numéricos principais:** `Credit_Score`, `Debt_to_income`, `OLoan_to_value`, `CLoan_to_value`, `Original_amount`, `OEIR`, `Mortgage_Insurance`, `Loan_term`.
  - **2 atributos estruturais escalares/binários de concessão:** `Number_of_units`, `Single_borrower`.
  - **19 indicadores categóricos de concessão (5 grupos):** `is_Loan_purpose_*` (compra, refinanciamento com/sem troco), `is_First_time_*` (primeiro imóvel), `is_Occupancy_status_*` (residência primária, secundária, investimento), `is_Origination_channel_*` (varejo, corretor, correspondente) e `is_Property_type_*` (tipo da unidade habitacional).
- **Excluídos com justificativa formal (1.488 colunas):**
  - **Classe A (Excluídos por proxy demográfico / *redlining* e esparsidade — 1.385 colunas):** `postalcode_*` (893), `msa_*` (438), `is_property_state_*` (54).
  - **Classe A (Excluídos por drift institucional de participação de mercado — 49 colunas):** `seller_*` (49).
  - **Classe A (Excluídos por mudança estrutural de política de subscrição / quase-constância — 5 colunas):** `ACE_Loans` (dispensa automatizada de avaliação introduzida pela Freddie Mac após 2016), `Full_Appraisal`, `Other_Appraisal`, `is_Prepayment_penalty_*` / `Prepayment_penalty_mortgage`.
  - **Classe B (Excluídos por indisponibilidade na concessão / vazamento pós-concessão — 47 colunas):** `servicer_*` (47 colunas presentes apenas em `OOU`).
  - **Classe C (Identificadores e metadados temporais — 2 colunas):** `Loanref` e `Orgination_year`.
  - **Classe D (Variável-alvo — 1 coluna):** `DFlag`.
  - **Classe E (Não confirmadas — 0 colunas após reconciliação completa do esquema SAS):** qualquer coluna inesperada futura cai automaticamente em bloqueio preventivo Classe E.

---

## 7. Auditoria de Qualidade e Códigos Especiais

- **Códigos especiais Freddie Mac tratados em `src/stage02.py`:** `Credit_Score` (`9999`, `999`), `Debt_to_income` (`999`), `OLoan_to_value` (`999`), `CLoan_to_value` (`999`), `Mortgage_Insurance` (`999`; nota: `0` significa ausência contratual de seguro hipotecário, valor válido!), `Number_of_units` (`99`) e `Single_borrower` (`99`).
- **Métricas linha a linha pendentes de execução no Colab (`02_02_dataset_audit.ipynb`):** taxas exatas de `NaN`, infinitos, sentinelas por coluna, colunas constantes por partição, duplicatas por `hash64` e verificação empírica de interseção nula de `Loanref` entre `TRAIN`, `OOS`, `OOT` e `OOU`.

---

## 8. Riscos de Vazamento Identificados e Mitigados

1. **Vazamento pós-concessão real detectado em `OOU` (`servicer_*`):** As 47 colunas `servicer_*` remanescentes em `oouandoot_12_red.sas7bdat` refletem o administrador na última atividade do contrato (créditos deteriorados migram para *special servicers*). Foram bloqueadas como **Classe B** e descartadas na projeção de colunas.
2. **Incompatibilidade / atalho temporal (`Orgination_year` e `Loanref`):** `Orgination_year` existe apenas em `OOU` e `Loanref` contém `YYQQ` + número sequencial; ambos são estritamente removidos de $X$.
3. **Vazamento de pré-processamento e limiar:** Imputação (`SimpleImputer`), padronização (`StandardScaler`), `OneHotEncoder`, redução `PCA` e seleção de limiar de decisão (`StratifiedKFold` OOF maximizando F1) são ajustados **exclusivamente sobre o subconjunto de treinamento**, sem consultar validação nem tocar em `OOS`, `OOT` ou `OOU`.

---

## 9. Cronologia das Coortes e 10. Viabilidade da Adaptação Temporal

Documentada integralmente em [docs/TEMPORAL_AUDIT.md](../TEMPORAL_AUDIT.md):
- **Coortes:** `TRAIN` e `OOS` = `2016Q1–2016Q4` (acompanhamento até `2017-12-31`); safra `2017` ausente por desenho dos autores; `OOT` = `2018Q1–2018Q4` (acompanhamento até `2019-12-31`); `OOU` = `2019Q1–2019Q4` (acompanhamento em `2020`, pandemia COVID-19).
- **Enquadramento:** **Cenário B — Avaliação temporal viável, adaptação supervisionada limitada no recorte publicado**. A avaliação prospectiva (`2016 → 2018 → 2019`) é rigorosa e sem sobreposição de janelas, mas a ausência de `2017` impede recalibração supervisionada intermediária antes de `OOT (2018)`. Três caminhos metodológicos sem vazamento (`B.1` adaptação não supervisionada a *covariate shift*, `B.2` atualização supervisionada escalonada com lag causal de 4–5 trimestres `2018Q1 → 2019Q3–Q4`, ou `B.3` suplementação da safra 2017 na base institucional Freddie Mac) estão especificados para decisão na Etapa 03.

---

## 11. Resultados dos Modelos Clássicos (`02_04_classical_pilot.ipynb`)

- **Estado:** **Pipeline implementado e validado localmente em testes unitários (`pytest`); pendente de execução no Google Colab sobre `TRAIN` real.**
- **Configuração implementada:** Divisão cronológica interna de `TRAIN` (`2016Q1–Q3` desenvolvimento vs. `2016Q4` validação natural); modelos `M0_Dummy`, `M1_LogisticRegression` e `M2_XGBoost` sobre amostras naturais de `2.000`, `5.000`, `10.000` (e `25.000`) exemplos + diagnóstico com enriquecimento controlado de `5%` de positivos no treino em `n=5.000` mantendo validação natural.

---

## 12. Circuitos Quânticos Implementados, 13. Benchmark Quântico e 14. Integração Híbrida (`02_05_quantum_feasibility.ipynb`)

- **Biblioteca principal selecionada:** **PennyLane** (`default.qubit` statevector analítico em CPU, `shots=None`), pela integração direta com NumPy/scikit-learn, *parameter broadcasting* vetorizado e ausência de ruído amostral na extração determinística de características.
- **Formulação matemática implementada:**
  $$x \xrightarrow{\text{Prep + PCA}_n\text{ (treino)}} z \in \mathbb{R}^n \xrightarrow{\theta_i = 2\arctan(z_i / \sigma_{\text{train},i})} |\psi(\theta)\rangle = \prod_{\ell=1}^{L}\left(\prod_{i=0}^{n-2}\text{CNOT}_{i,i+1}\bigotimes_{i=0}^{n-1} R_Y(\theta_i)\right)|0\rangle^{\otimes n}$$
  gerando $\phi_Q(x) = (\langle Z_0\rangle,\dots,\langle Z_{n-1}\rangle,\langle Z_0 Z_1\rangle,\dots,\langle Z_{n-2}Z_{n-1}\rangle) \in [-1,1]^{2n-1}$ (`7` características para `4 qubits`; `11` características para `6 qubits`, em `L=1` e `L=2` camadas de *data re-uploading*).
- **Validação matemática já executada localmente (`tests/test_stage02_unit.py`):** **Aprovada (`4/4` configurações: `4q/1L`, `4q/2L`, `6q/1L`, `6q/2L`)** para norma unitária $\|\psi\|_2 = 1$, identidade em zero $\phi_Q(\mathbf{0}) = \mathbf{1}$, cascata analítica $\theta=(\pi,0,\dots,0) \implies |1\dots 1\rangle$, determinismo, consistência individual vs. lote (`N=65`), limites $[-1,1]$ e sensibilidade a perturbações.
- **Benchmark em dados reais (`128`, `512`, `2.048` exemplos), projeções (`10k`, `50k`) e integração (`A` Clássico, `B` Quântico, `C` Híbrido Combinado e `D` Controles Clássicos Não Lineares Trigonométrico/Polinomial/RBF):** **Pendentes de execução no Google Colab (`02_05_quantum_feasibility.ipynb`).**

---

## 15. Consumo de Recursos

- **Ambiente local (validação leve):** 15 testes `pytest` executados em `5,56 s`, zero download de partições completas (apenas `< 200 KB` de inspeção HTTP Range de cabeçalhos/diretórios ZIP em memória).
- **Orçamento estimado no Google Colab:** Download seletivo de `40,89 MiB` (`< 15 s` em rede padrão do Colab), `193,50 MiB` em disco para os 4 arquivos `.sas7bdat` + `~15 MiB` para caches `.parquet` e pico estimado de RAM `< 600 MiB` graças à leitura em blocos de 4.096 linhas. Medições reais de tempo, RSS e GPU/CPU serão gravadas em `manifesto_*.json`.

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

- **Efetivamente executados no Google Colab até o momento:** **Nenhum (`0/5`)** — em respeito estrito à proibição de declarar validação no Colab sem execução remota efetiva.
- **Pendentes de execução no Google Colab pelo usuário (`5/5`):**
  1. `notebooks/02_01_dataset_acquisition.ipynb` *(inclui chave opcional `RUN_ALL_STAGE02_IN_SAME_SESSION = True` na Célula 7 para executar sequencialmente `02.1 → 02.5` na mesma VM do Colab sem repetir downloads!)*
  2. `notebooks/02_02_dataset_audit.ipynb`
  3. `notebooks/02_03_temporal_audit.ipynb`
  4. `notebooks/02_04_classical_pilot.ipynb`
  5. `notebooks/02_05_quantum_feasibility.ipynb`

---

## 19. Avaliação dos Critérios de Continuidade (`G1`–`G5`)

| Gate | Critério | Classificação Atual | Fundamentação Objetiva |
|---|---|---|---|
| **G1** | **Dados** | **Parcialmente atendido** | Acesso público CC BY 4.0, download seletivo HTTP 206, volume (`1,47M` contratos totais; `263k` em `TRAIN` com ~`3.023` defaults) e 8 atributos financeiros na concessão confirmados; aguarda materialização dos hashes e auditoria completa linha a linha no Colab (`02_01` e `02_02`). |
| **G2** | **Metodologia temporal** | **Parcialmente atendido** | Avaliação cronológica `2016 → 2018 → 2019` defensável e livre de sobreposição; adaptação supervisionada enquadrada no **Cenário B** com opções sem vazamento formalizadas em `docs/TEMPORAL_AUDIT.md`; aguarda tabulação trimestral empírica no Colab (`02_03`). |
| **G3** | **Viabilidade clássica** | **Não avaliado** | Pipeline sem vazamento implementado e testado unitariamente (`M0`, `M1`, `M2`); aguarda execução sobre dados reais de `TRAIN` no Colab (`02_04`). |
| **G4** | **Viabilidade quântica** | **Não avaliado** | Circuitos de 4 e 6 qubits validados matematicamente localmente; aguarda benchmark PennyLane e integração sobre dados reais no Colab (`02_05`). |
| **G5** | **Reprodutibilidade** | **Parcialmente atendido** | Código, configurações, testes (`15/15`), documentação, repositório GitHub `Guibas698/QuantumCredit` com botões `Open in Colab` ativos e 5 notebooks verificados por `SHA-256` disponíveis; aguarda retorno do `.zip` de resultados reais do Colab. |

---

## 20. Limitações e Bloqueadores

1. **Execução humana indispensável no Google Colab:** Os agentes locais não possuem acesso direto autenticado à sessão Google Colab do usuário, e downloads/treinamentos pesados locais são vedados. Os 5 notebooks já estão publicados com botões `Open in Colab` em `README.md`.
2. **Restrição estrutural do Cenário B (`FM12 Red`):** Ausência da safra `2017` impede recalibração supervisionada entre `2016` e `2018` sem usar adaptação não supervisionada ou coortes institucionais adicionais; presença de 47 colunas `servicer_*` em `OOU` exige filtragem obrigatória de esquema (já automatizada em `src/stage02.py`).

---

## 21. Parecer Científico Preliminar e 22. Recomendação Fundamentada

> **Parecer Preliminar (pré-execução empírica no Colab):** **`VIÁVEL COM RESSALVAS`**

**Recomendação científica fundamentada:**
1. **Executar os pilotos no Colab em sessão única reutilizada:** Fazer upload apenas de `notebooks/02_01_dataset_acquisition.ipynb` no Google Colab da conta do usuário, definir `RUN_ALL_STAGE02_IN_SAME_SESSION = True` na última célula e executar **Ambiente de execução → Executar tudo** (ou executar os 5 notebooks sequencialmente com cache no Google Drive autorizado), extraindo o arquivo `quantumcredit_stage02_complete_results.zip` para `results/stage02/` neste diretório compartilhado.
2. **Autorizar opcionalmente commit e repositório remoto GitHub (preservando `QuantumAML` intacto):** Informar o endereço `USUARIO/REPOSITORIO` e autorizar `git commit` + `git push` caso deseje utilizar abertura direta via botões `Open in Colab` no `README.md`.
3. **Para o desenho da Etapa 03 (após análise dos resultados do Colab e homologação da conversa principal):** Manter estritamente excluídas as variáveis `servicer_*` e os proxies geográficos (`postalcode_*`, `msa_*`, `is_property_state_*`), adotar **6 qubits** (sujeito à confirmação de custo em `02_05`) com controles clássicos não lineares pareados, e escolher explicitamente na conversa principal entre as opções sem vazamento **B.1** (adaptação não supervisionada a *covariate shift*), **B.2** (atualização supervisionada com lag causal `2018Q1 → 2019Q3–Q4`) ou **B.3** (extração seletiva da safra `2017` da base Freddie Mac SFLLD).
