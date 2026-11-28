# Contexto Científico e Arquitetura Experimental — `QuantumCredit`

## 1. Visão Geral e Fronteira de Escopo

O projeto **QuantumCredit** investiga a aplicação científica e estritamente reproduzível de **Machine Learning clássico**, **Quantum Feature Maps**, **circuitos quânticos simulados**, **modelos híbridos clássico-quânticos** e **adaptação temporal** à avaliação de risco de inadimplência em concessão de crédito.

- **Independência em relação ao `QuantumAML`:** O projeto `QuantumAML` permanece completamente isolado e intocado.
- **Escopo atual (Etapa 02):** Auditoria documental, estrutural e temporal do dataset prioritário **Freddie Mac — FM DataV2 (`FM12 Red`)** e implementação dos pilotos de viabilidade clássica e quântica para execução no **Google Colab da conta do usuário** (sem contratar serviços pagos adicionais). Não assumimos superioridade ou vantagem quântica a priori.

---

## 2. Especificação Científica Reconciliada na Etapa 02

| Dimensão Científica | Definição Reconciliada (Etapa 02) | Fonte Verificada |
|---|---|---|
| **Dataset prioritário** | Freddie Mac — `FM DataV2` (`FM12 Red`: hipotecas de taxa fixa, *Credit Score* < 730, janela de 12 meses) | Mendeley Data v3 (`DOI: 10.17632/bzr2rxttvz.3`, licença **CC BY 4.0**) |
| **Artigo de referência dos dados** | Mushava & Murray (2024), *Data in Brief*, 54, 110262 | `PMC11220865` (`DOI: 10.1016/j.dib.2024.110262`) |
| **Variável-alvo (`DFlag`)** | Inadimplência binária (`1` = 3+ parcelas em atraso nos primeiros 12 meses pós-concessão; `0` = caso contrário) | Padrão IFRS 9 / Basileia (`PMC11220865`) |
| **Partições e volumes (`FM12 Red`)** | `TRAIN` (`263.029`, 2016, `IR=86`), `OOS` (`263.513`, 2016, `IR=85`), `OOT` (`420.137`, 2018, `IR=72`), `OOU` (`526.521`, 2019→COVID-19, `IR=19`) | Tabelas 2 e 3 de `PMC11220865` + cabeçalhos SAS (`configs/fm12_red_v3.json`) |
| **Atributos elegíveis iniciais** | 8 atributos financeiros contratuais na concessão (`Credit_Score`, `Debt_to_income`, `OLoan_to_value`, `CLoan_to_value`, `Original_amount`, `OEIR`, `Mortgage_Insurance`, `Loan_term`) + atributos estruturais/categóricos limpos de originação (excluindo 47 colunas `servicer_*` pós-concessão de `OOU` e 1.385 proxies geográficos) | Cabeçalhos SAS + [docs/reports/STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md) |
| **Enquadramento temporal** | **Cenário B** — Avaliação temporal `2016 → 2018 → 2019` viável e sem sobreposição; adaptação supervisionada limitada pela omissão da safra `2017` e pelo prazo de 12 meses de maturação dos rótulos | [docs/TEMPORAL_AUDIT.md](TEMPORAL_AUDIT.md) |
| **Biblioteca quântica principal** | **PennyLane** (`default.qubit` statevector analítico em CPU, `shots=None`, circuitos de `4` e `6` qubits com `RY` + `CNOT` linear e observáveis Pauli `Z` e `ZZ`, pareados com controles não lineares clássicos) | `src/stage02.py` + `DEC-013` |
| **Ambiente obrigatório** | Google Colab da conta do usuário para todos os experimentos; ambiente local exclusivo para código modular, documentação, revisão e testes unitários leves (`pytest`) | [docs/DIRETRIZES.md](DIRETRIZES.md) e `DEC-009` |

---

## 3. Arquitetura de Execução (Local Leve → Google Colab da Conta do Usuário)

1. **Aquisição seletiva inteligente:** Uso de requisições `HTTP 206 Range` com descompressão `DEFLATE` em fluxo sobre os offsets exatos catalogados em `configs/fm12_red_v3.json` (`40,89 MiB` baixados vs. `1,05 GiB` dos pacotes completos), seguidos de cache `.parquet` seletivo das colunas de originação.
2. **Isolamento estrito dos conjuntos de teste:** Nos pilotos da Etapa 02 (`02_04` e `02_05`), utiliza-se **exclusivamente a partição `TRAIN` (`2016Q1–Q3` desenvolvimento vs. `2016Q4` validação natural)**; `OOS`, `OOT` e `OOU` permanecem intocados para o protocolo experimental definitivo.
3. **Hardware e registro de aceleradores (`DEC-009`):** Todos os notebooks verificam e registram CPU, RAM, disco e modelo/VRAM de eventuais GPUs disponíveis na conta Colab do usuário, priorizando simulação analítica statevector em CPU para 4–6 qubits e vedando contratação de serviços pagos adicionais.

---

## 4. Referências Bibliográficas Base Reconciliadas

1. Mushava, J., & Murray, M. (2024). *Comprehensive credit scoring datasets for robust testing: Out-of-sample, out-of-time, and out-of-universe evaluation*. **Data in Brief**, 54, 110262. https://pmc.ncbi.nlm.nih.gov/articles/PMC11220865/
2. Mushava, J. (2023). *Credit scoring with class imbalance data: An out-of-sample and out-of-time perspective* (Version 3). **Mendeley Data**. https://doi.org/10.17632/bzr2rxttvz.3
3. Freddie Mac (2023). *Single-Family Loan-Level Dataset General User Guide*. https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
4. Levantamento exploratório inicial sobre QML em crédito (registrado na Etapa 01): [Quantum Machine Learning for Credit Scoring](https://www.mdpi.com/2227-7390/12/9/1391) · [Empowering Credit Scoring Systems with Quantum-Enhanced Machine Learning](https://arxiv.org/abs/2404.00015)
