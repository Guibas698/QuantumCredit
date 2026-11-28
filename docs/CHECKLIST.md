# Checklist Mestre de Execução — `QuantumCredit` (`CHECKLIST.md`)

Controle oficial de planejamento, tarefas numeradas e estados de execução.

**Estados permitidos:** `Pendente` | `Em andamento` | `Implementada` | `Testada` | `Aguardando homologação` | `Homologada` | `Bloqueada`.

> **Regras críticas:**
> - Toda mudança de estado exige evidência objetiva.
> - **Nunca marcar experimentos do Colab como `Testada` ou `Homologada` antes da execução real no Google Colab e inspeção dos artefatos gerados.**
> - **Somente a conversa principal de planejamento científico pode homologar etapas completas (`Homologada`) e autorizar o avanço para a Etapa 03.**

---

## Etapa 01 — Governança Multiagente, Estrutura do Repositório e Adaptação ao Google Colab

**Estado geral da Etapa 01:** `Aguardando homologação` *(documentação operacional produzida e revisada; inconsistências residuais registradas na Seção 2 de `docs/reports/STAGE_02_REPORT.md` sem presumir homologação tácita).*

| Tarefa | Descrição | Estado | Evidência / Critério de Aceite |
|---|---|---|---|
| **01.1** | Inicializar repositório Git local (`main`) e preservar fonte normativa integral | `Testada` | `.git` na branch `main`; [docs/DIRETRIZES.md](DIRETRIZES.md) íntegro |
| **01.2** | Estruturar diretórios do projeto e regras de proteção no Git | `Testada` | `docs/`, `notebooks/`, `src/`, `tests/`, `configs/`, `results/stage02/` e [.gitignore](../.gitignore) validados |
| **01.3** | Criar instruções permanentes e protocolos de colaboração entre agentes | `Aguardando homologação` | [AGENTS.md](../AGENTS.md) consolidado (incluindo diretriz de GPU `DEC-009`) |
| **01.4** | Especificar padrão de notebooks Colab e integração GitHub/Colab no README | `Aguardando homologação` | [notebooks/README.md](../notebooks/README.md) e [README.md](../README.md) atualizados |
| **01.5** | Adaptar o planejamento experimental ao Google Colab da conta do usuário e consolidar governança | `Aguardando homologação` | [docs/CONTEXT.md](CONTEXT.md), [docs/DECISIONS.md](DECISIONS.md) e [docs/HANDOFF.md](HANDOFF.md) |
| **01.6** | Reconciliar especificações científicas do dataset e pilotos recebidas na Etapa 02 | `Implementada` | Especificações de `FM DataV2` (`FM12 Red`) reconciliadas em `CONTEXT.md` e `STAGE_02_REPORT.md` |
| **01.7** | Homologar formalmente a Etapa 01 | `Pendente` | Aprovação exclusiva pela conversa principal de planejamento científico |

---

## Etapa 02 — Auditoria do Dataset e Pilotos de Viabilidade Clássica e Quântica

**Estado geral da Etapa 02:** `Em andamento` *(implementação modular, auditoria documental/estrutural de cabeçalhos, testes unitários locais `15/15` e 5 notebooks Colab concluídos; **pendente da execução real dos notebooks no Google Colab do usuário e consolidação das métricas medidas**).*

| Tarefa | Descrição | Estado | Evidência Atual / Critério Pendente para Promoção |
|---|---|---|---|
| **02.1** | Aquisição seletiva (`HTTP 206 Range`), cache de sessão e conversão Parquet (`FM12 Red`) | `Implementada` | Offsets/CRCs validados em [configs/fm12_red_v3.json](../configs/fm12_red_v3.json); [02_01_dataset_acquisition.ipynb](../notebooks/02_01_dataset_acquisition.ipynb) validado estruturalmente (`pytest`). **Pendente:** executar no Colab e receber `arquivos_adquiridos.json` e `resumo_aquisicao.csv`. |
| **02.2** | Auditoria em blocos das 1.517 colunas, rótulos `DFlag`, sentinelas, proxies e vazamentos | `Implementada` | Esquemas SAS (`1.468` vs `1.517` colunas, 47 `servicer_*` em `OOU` e 1.385 proxies geográficos) verificados e classificados (Classes A–E) em `src/stage02.py`; [02_02_dataset_audit.ipynb](../notebooks/02_02_dataset_audit.ipynb) pronto. **Pendente:** executar no Colab para estatísticas completas linha a linha. |
| **02.3** | Auditoria temporal das coortes e viabilidade causal da adaptação (`Cenário A/B/C`) | `Implementada` | Análise documental/estrutural e linha do tempo publicadas em [docs/TEMPORAL_AUDIT.md](TEMPORAL_AUDIT.md) (**Cenário B**); [02_03_temporal_audit.ipynb](../notebooks/02_03_temporal_audit.ipynb) pronto. **Pendente:** executar no Colab para contagens trimestrais exatas `coortes_linha_do_tempo.csv`. |
| **02.4** | Piloto de Machine Learning clássico (`M0` Dummy, `M1` LogReg, `M2` XGBoost) só em `TRAIN` | `Implementada` | Pipeline sem vazamento e limiar OOF testados em `tests/test_stage02_unit.py`; [02_04_classical_pilot.ipynb](../notebooks/02_04_classical_pilot.ipynb) pronto. **Pendente:** executar no Colab e registrar `metricas_classicas.csv` e `curvas_pr_calibracao.png`. |
| **02.5** | Piloto de Quantum ML em PennyLane (`4` e `6` qubits, `1` e `2` camadas) + controles clássicos | `Implementada` | Validação matemática de 8 propriedades aprovada em `pytest` (`4q/6q`, `1L/2L`); [02_05_quantum_feasibility.ipynb](../notebooks/02_05_quantum_feasibility.ipynb) pronto. **Pendente:** executar no Colab para benchmark real (`128`, `512`, `2.048`) e integração `A/B/C/D`. |
| **02.6** | Incorporar artefatos reais do Colab em `results/stage02/`, finalizar Gates `G1`–`G5` em `STAGE_02_REPORT.md` e submeter à homologação | `Bloqueada` | Relatório preliminar criado em [docs/reports/STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md). **Bloqueador:** aguarda retorno do pacote `quantumcredit_stage02_complete_results.zip` executado pelo usuário no Google Colab. |
| **02.7** | Homologar formalmente a Etapa 02 | `Pendente` | Revisão dos resultados empíricos reais e aprovação exclusiva pela conversa principal de planejamento científico. |

---

## Etapas Posteriores *(Não Iniciadas — Vedado Iniciar Automaticamente)*

| Etapa | Escopo Previsto | Estado | Pré-requisito de Desbloqueio |
|---|---|---|---|
| **Etapa 03 e seguintes** | Consolidação metodológica definitiva, experimentos completos em `OOS`/`OOT`/`OOU` e arquitetura adaptativa | `Pendente` | Execução no Colab e homologação formal da Etapa 02 + autorização expressa da conversa principal |
