# Contexto Científico e Arquitetura Experimental — `QuantumCredit`

## Operação da Etapa 08 · 08/12/2026

O usuário relatou uma interrupção por convergência no 08.01. A versão operacional permite retomar combinações e exportar resultados parciais. A validação funcional desta revisão cabe ao Colab.


Etapas 01–07 homologadas (7/10). A auditoria da conversa principal conferiu os 11 manifestos da Etapa 07, as assinaturas dos dez relatórios, as divisões e o registro integral das margens. A 07.5 foi concluída em TRAIN e homologada pela conversa principal em 07/12/2026 (13/13 ZIPs, q4_lock.json íntegro; ver docs/reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md). O manifesto da Etapa 08 (configs/stage08_manifest.json, assinatura c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f) foi auditado na revisão 828d9e6 e a execução preditiva externa dos 12 notebooks no Google Colab está expressamente autorizada pela conversa principal desde 08/12/2026 (recomenda-se USE_GOOGLE_DRIVE = True; Etapa 09 não iniciada).

## 1. Visão Geral e Fronteira de Escopo

O projeto **QuantumCredit** investiga a aplicação científica e estritamente reproduzível de **Machine Learning clássico**, **Quantum Feature Maps**, **circuitos quânticos simulados**, **modelos híbridos clássico-quânticos** e **adaptação temporal** à avaliação de risco de inadimplência em concessão de crédito.

- **Independência em relação ao `QuantumAML`:** O projeto `QuantumAML` permanece completamente isolado e intocado.

---

## 2. Especificação Científica Consolidada (Etapas 02 e 03)

| Dimensão Científica | Definição Consolidada (`v1.1`) | Fonte Verificada |
|---|---|---|
| **Dataset fixo** | Freddie Mac — `FM DataV2` (`FM12 Red`: hipotecas de taxa fixa, *Credit Score* < 730, janela de 12 meses) | Mendeley Data v3 (`DOI: 10.17632/bzr2rxttvz.3`, licença **CC BY 4.0**) |
| **Artigo de referência dos dados** | Mushava & Murray (2024), *Data in Brief*, 54, 110262 | `PMC11220865` (`DOI: 10.1016/j.dib.2024.110262`) |
| **Variável-alvo (`DFlag`)** | Inadimplência binária (`1` = 3+ parcelas em atraso nos primeiros 12 meses pós-concessão; `0` = caso contrário) | Padrão IFRS 9 / Basileia (`PMC11220865`) |
| **Partições e volumes (`FM12 Red`)** | `TRAIN` (`263.029`, 2016, `IR=86`), `OOS` (`263.513`, 2016, `IR=85`), `OOT` (`420.137`, 2018, `IR=72`), `OOU` (`526.521`, concessão em 2019 com acompanhamento até 2020, `IR=19`) | Tabelas 2 e 3 de `PMC11220865` + cabeçalhos SAS (`configs/fm12_red_v3.json`) |
| **Atributos elegíveis (28)** | 8 atributos financeiros contratuais na concessão (`Credit_Score`, `Debt_to_income`, `OLoan_to_value`, `CLoan_to_value`, `Original_amount`, `OEIR`, `Mortgage_Insurance`, `Loan_term`) + 20 atributos estruturais/categóricos limpos de originação (excluindo 47 colunas `servicer_*` pós-concessão de `OOU` e 1.385 proxies geográficos) | Cabeçalhos SAS + [docs/reports/STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md) |
| **Protocolo temporal (`03.5`)** | `TRAIN (2016)` completo como ajuste base; `OOS (2016)` referência retrospectiva contemporânea; **`OOT (2018Q2–Q4)` avaliação prospectiva conservadora principal (confirmatória)**; `OOT (2018Q1)` sensibilidade de lag zero; `OOU (2019Q1–Q4)` regime severo; atualização supervisionada defasada (`TRAIN + 2018Q1 → OOU 2019Q3–Q4`) como análise complementar | [docs/EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) Seção 8 |
| **Arquitetura quântica e controles (`03.2` / `03.9`)** | **PennyLane** (`default.qubit` statevector analítico em CPU, `shots=None`): **`QFM_NC_2L` com `6 qubits` (escolha pragmática principal)**, `4 qubits` como ablação e `8 qubits` excluído da grade principal; controles estáticos **e** adaptativos iso-dimensionais (`R4s/R4a` RBF, `R5s/R5a` polinomial, `R6s/R6a` equivalente exato 1L e `R7s/R7a` sem emaranhamento) | [src/stage03.py](../src/stage03.py) + [src/stage03_frozen_protocol.py](../src/stage03_frozen_protocol.py) |
| **Contribuição central investigada (`03.1`)** | Codificação angular adaptativa suavizada e causalmente restrita (`E2`) aplicada simetricamente aos atributos numéricos contínuos do ramo linear e aos ângulos do ramo não linear usando apenas covariáveis históricas $\mathcal{H}_{<t}$ (sem assumir melhora a priori) | [docs/EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) Seções 4.2 e 6.3 |
| **Ambiente obrigatório** | Google Colab da conta do usuário para todos os experimentos; ambiente local exclusivo para código modular, documentação, revisão e testes unitários leves (`pytest`) | [docs/DIRETRIZES.md](DIRETRIZES.md) e `DEC-009` |

---

## 3. Arquitetura de Execução (Local Leve → Google Colab da Conta do Usuário)

1. **Aquisição seletiva inteligente:** Uso de requisições `HTTP 206 Range` com descompressão `DEFLATE` em fluxo sobre os offsets exatos catalogados em `configs/fm12_red_v3.json` (`40,89 MiB` baixados vs. `1,05 GiB` dos pacotes completos), seguidos de cache `.parquet` seletivo das colunas de originação (`~18,60 MiB`).
2. **Blindagem e transparência sobre os conjuntos de avaliação:** Estatísticas descritivas agregadas de `OOS`, `OOT` e `OOU` foram auditadas nas Tarefas `02.1`–`02.3` (exposição registrada na Seção 9 de `EXPERIMENTAL_PROTOCOL.md`); entretanto, todos os pilotos preditivos (`02.4`, `02.5`) e a validação de escala (`03.7`) utilizaram **exclusivamente `TRAIN`**, mantendo métricas preditivas externas intocadas antes do congelamento `v1.1`.
3. **Escala real medida vs. projeções (`03.7`):** Em `03_protocol_validation.ipynb` (`main@70f5e6a`), `QFM_NC_2L (6q)` transformou `25.000` contratos em `1,85 s`, `50.000` em `3,71 s` e `191.072` (desenvolvimento interno completo) em `14,20 s` (valores **medidos**); tempos para `263.029` (`TRAIN` completo, `≈ 19,5 s`), `OOT` (`≈ 31 s`) e `OOU` (`≈ 39 s`) são **projeções lineares**.

---

## 4. Referências Bibliográficas Base Reconciliadas

1. Mushava, J., & Murray, M. (2024). *Comprehensive credit scoring datasets for robust testing: Out-of-sample, out-of-time, and out-of-universe evaluation*. **Data in Brief**, 54, 110262. https://pmc.ncbi.nlm.nih.gov/articles/PMC11220865/
2. Mushava, J. (2023). *Credit scoring with class imbalance data: An out-of-sample and out-of-time perspective* (Version 3). **Mendeley Data**. https://doi.org/10.17632/bzr2rxttvz.3
3. Freddie Mac (2023). *Single-Family Loan-Level Dataset General User Guide*. https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
4. Levantamento exploratório inicial sobre QML em crédito (registrado na Etapa 01): [Quantum Machine Learning for Credit Scoring](https://www.mdpi.com/2227-7390/12/9/1391) · [Empowering Credit Scoring Systems with Quantum-Enhanced Machine Learning](https://arxiv.org/abs/2404.00015)

## Retomada da etapa complementar

No FM12 Red, a reserva Q4 já foi descrita na Etapa 07. A 07.5 usa validação temporal Q1 → Q2 e Q1–Q2 → Q3. O arquivo de fixação dos candidatos precede o acesso preditivo a Q4. As metas de AP e ROC-AUC são aspiracionais. [Desenho, critérios e orçamento](reports/STAGE_07_5_REPORT.md).

Entrega de 05/12/2026: 13 notebooks independentes por tarefa vinculados ao motor 0c930a3. Os dez ZIPs e o consolidado da Etapa 07 continuam disponíveis como evidência da homologação em 7/10.
