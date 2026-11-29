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

**Estado geral da Etapa 02:** `Aguardando homologação` *(todos os 5 notebooks foram executados e validados no Google Colab em `main@732aafa`; todos os 5 Gates `G1`–`G5` atendidos; relatório consolidado concluído para deliberação da conversa principal).*

| Tarefa | Descrição | Estado | Evidência Atual / Critério Pendente para Promoção |
|---|---|---|---|
| **02.1** | Aquisição seletiva (`HTTP 206 Range`), cache de sessão e conversão Parquet (`FM12 Red`) | `Testada` | **Validada no Google Colab** (`2026-11-29T00:08:46Z`, commit `732aafa`, GPU `Tesla T4 15360 MiB` identificada, execução em CPU `453,21 s`, RSS pico `889,3 MiB`); artefatos reais salvos em [resumo_aquisicao.csv](../results/stage02/dataset/resumo_aquisicao.csv) e [arquivos_adquiridos.json](../results/stage02/dataset/arquivos_adquiridos.json). |
| **02.2** | Auditoria em blocos das 1.517 colunas, rótulos `DFlag`, sentinelas, proxies e vazamentos | `Testada` | **Validada no Google Colab** (`2026-11-29T00:20:19Z`, commit `732aafa`, 8 vCPUs, 51 GiB RAM + `Tesla T4 15360 MiB`, `345,00 s`, RSS pico `904,9 MiB`); 0 duplicatas, 0 sobreposições entre partições, 28 colunas elegíveis confirmadas e artefatos salvos em `results/stage02/dataset/`. |
| **02.3** | Auditoria temporal das coortes e viabilidade causal da adaptação (`Cenário A/B/C`) | `Testada` | **Validada no Google Colab** (`2026-11-29T00:45:25Z`, commit `732aafa`, `419,01 s`, RSS pico `969,7 MiB`); contagens trimestrais exatas medidas em [coortes_linha_do_tempo.csv](../results/stage02/temporal/coortes_linha_do_tempo.csv) e **Cenário B** confirmado em [TEMPORAL_AUDIT.md](TEMPORAL_AUDIT.md). |
| **02.4** | Piloto de Machine Learning clássico (`M0` Dummy, `M1` LogReg, `M2` XGBoost) só em `TRAIN` | `Testada` | **Validada no Google Colab** (`2026-11-29T01:02:39Z`, commit `732aafa`, `97,28 s`, RSS pico `910,8 MiB`); ganho consistente sobre Dummy (`ROC-AUC` até `0,7012`, `AP` até `2,50x` Dummy) registrado em [metricas_classicas.csv](../results/stage02/classical/metricas_classicas.csv) e [curvas_pr_calibracao.png](../results/stage02/classical/curvas_pr_calibracao.png). |
| **02.5** | Piloto de Quantum ML em PennyLane (`4` e `6` qubits, `1` e `2` camadas) + controles clássicos | `Testada` | **Validada no Google Colab** (`2026-11-29T01:05:31Z`, commit `732aafa`, PennyLane `0.45.1`, `89,12 s`, RSS pico `1.096,5 MiB`); `2.048` contratos transformados em `0,16–0,36 s` (projeção `50k < 9 s`), validação matemática `8/8` aprovada e integração documentada em [benchmark_quantico.csv](../results/stage02/quantum/benchmark_quantico.csv) e [integracao_piloto.csv](../results/stage02/quantum/integracao_piloto.csv). |
| **02.6** | Incorporar artefatos reais do Colab em `results/stage02/`, finalizar Gates `G1`–`G5` em `STAGE_02_REPORT.md` e submeter à homologação | `Aguardando homologação` | Artefatos das 5 tarefas incorporados em `results/stage02/` e `resultados_experimentos_colab/`; relatório empírico completo publicado em [docs/reports/STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md) com parecer **`VIÁVEL COM RESSALVAS`**. |
| **02.7** | Homologar formalmente a Etapa 02 | `Pendente` | Revisão dos resultados empíricos reais e aprovação exclusiva pela conversa principal de planejamento científico. |

---

## Etapas Posteriores *(Não Iniciadas — Vedado Iniciar Automaticamente)*

| Etapa | Escopo Previsto | Estado | Pré-requisito de Desbloqueio |
|---|---|---|---|
| **Etapa 03 e seguintes** | Consolidação metodológica definitiva, experimentos completos em `OOS`/`OOT`/`OOU` e arquitetura adaptativa | `Pendente` | Execução no Colab e homologação formal da Etapa 02 + autorização expressa da conversa principal |
