# Checklist Mestre de Execução — `QuantumCredit` (`CHECKLIST.md`)

Controle oficial de planejamento, tarefas numeradas e estados de execução (progresso: **3/10 etapas**, condicionado à confirmação final da conversa principal sobre o congelamento da Tarefa `03.9`; Etapas 01 e 02 homologadas).

**Estados permitidos:** `Pendente` | `Em andamento` | `Implementada` | `Testada` | `Aguardando homologação` | `Homologada` | `Bloqueada`.

> **Regras críticas:**
> - Toda mudança de estado exige evidência objetiva.
> - **Nunca marcar experimentos do Colab como `Testada` ou `Homologada` antes da execução real no Google Colab e inspeção dos artefatos gerados.**
> - **Somente a conversa principal de planejamento científico pode homologar etapas completas (`Homologada`) e autorizar o avanço para a Etapa 04.**

---

## Etapa 01 — Governança Multiagente, Estrutura do Repositório e Adaptação ao Google Colab

**Estado geral da Etapa 01:** `Homologada` *(conclusão reportada e aceita pela conversa principal na abertura da Etapa 03).*

| Tarefa | Descrição | Estado | Evidência / Critério de Aceite |
|---|---|---|---|
| **01.1–01.7** | Repositório local/remoto, proteção `.gitignore`, `AGENTS.md`, padrão de notebooks Colab e documentos permanentes de governança | `Homologada` | Repositório [`Guibas698/QuantumCredit`](https://github.com/Guibas698/QuantumCredit) ativo, `QuantumAML` intocado e governança auditada |

---

## Etapa 02 — Auditoria do Dataset e Pilotos de Viabilidade Clássica e Quântica

**Estado geral da Etapa 02:** `Homologada` *(homologada pela conversa principal com ressalvas metodológicas incorporadas na Etapa 03; resultados de `commit 732aafa` / `ae89db8` preservados sem alterações).*

| Tarefa | Descrição | Estado | Evidência Consolidada |
|---|---|---|---|
| **02.1** | Aquisição seletiva (`HTTP 206 Range`), cache de sessão e conversão Parquet (`FM12 Red`) | `Homologada` | `1.473.200` contratos, `~18,60 MiB` em Parquet, hashes `SHA-256` registrados em `results/stage02/dataset/` |
| **02.2** | Auditoria em blocos das 1.517 colunas, rótulos `DFlag`, sentinelas, proxies e vazamentos | `Homologada` | `37.905` inadimplentes totais, `0` sobreposições de `Loanref`, `28` atributos elegíveis e exclusão de `servicer_*`/geografia |
| **02.3** | Auditoria temporal das coortes e viabilidade causal da adaptação (**Cenário B**) | `Homologada` | `TRAIN/OOS` (2016), `OOT` (2018), `OOU` (2019, acompanhamento até 2020) auditados em [TEMPORAL_AUDIT.md](TEMPORAL_AUDIT.md) |
| **02.4** | Piloto de Machine Learning clássico exclusivamente em `TRAIN` | `Homologada` | `LogReg 25k` (`AP=0,034801`, `AUC=0,695552`) e `enriquecido 5k` (`AP=0,036050`, `AUC=0,701153`, menor calibração) |
| **02.5** | Piloto de Quantum ML em PennyLane (`4q`/`6q`, `1L`/`2L`) + controles não lineares | `Homologada` | `2.048` exemplos em `0,159–0,357 s`; controle `RBF` superior em amostra pequena (`25` pos.), sem alegação de vantagem quântica |
| **02.6–02.7** | Relatório consolidado e homologação com ressalvas pela conversa principal | `Homologada` | [STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md) e [PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md](reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md) |

---

## Etapa 03 — Consolidação do Protocolo Científico e Experimental

**Estado geral da Etapa 03:** `Aguardando homologação` *(aprovada pela conversa principal com 10 ajustes metodológicos obrigatórios; todos os 10 ajustes implementados, testados e congelados no protocolo `v1.1` na Tarefa `03.9` — progresso **3/10 etapas**, condicionado à confirmação final da conversa principal).*

| Tarefa | Descrição | Estado | Evidência Consolidada |
|---|---|---|---|
| **03.1** | Refinamento da contribuição científica e codificação angular adaptativa (`E0`, `E1`, `E2`, `E3`) com especificação exata por ramo | `Homologada` | `AdaptiveAngularEncoder` ([src/stage03.py](../src/stage03.py)) + `AdaptiveLinearStandardizer` ([src/stage03_frozen_protocol.py](../src/stage03_frozen_protocol.py)) validados em `pytest` |
| **03.2** | Equivalência clássica exata do circuito 1L e arquitetura não comutativa `QFM_NC_2L` (`6q` principal, `4q` ablação, `8q` excluído da grade principal) | `Homologada` | Prova algébrica + confirmação no Colab ($\max\|\Delta\| = 6{,}66\times 10^{-16}$) e sensibilidade por componente em [sensibilidade_arquitetura_nc.csv](../results/stage03/protocol_validation/sensibilidade_arquitetura_nc.csv) |
| **03.3** | Matriz fatorial $2 \times 2$ (`M1`–`M4`) e controles estáticos/adaptativos iso-dimensionais (`R0`–`R7`, `s` e `a`) | `Homologada` | Seção 6 de [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) e `build_factorial_feature_pipeline` (`R4s/R4a` RBF, `R5s/R5a` Poly2, `R6s/R6a` Exato 1L, `R7s/R7a` sem emaranhamento) |
| **03.4** | Estratégia de amostragem (`TRAIN` completo principal + `25k`/`50k` escala secundária), correção de *prior* e pipeline CV sem vazamento | `Homologada` | Seção 7 de [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) + isolamento intra-fold comprovado em `tests/test_stage03_protocol.py` e `tests/test_stage03_frozen_protocol.py` |
| **03.5** | Protocolo temporal explícito (`OOS` retrospectivo, `OOT 2018Q2–Q4` confirmatório, `2018Q1` sensibilidade, `OOU` e atualização defasada `2018Q1 → 2019Q3–Q4`) | `Homologada` | Cronologia, propagação idêntica de $\mathcal{H}_{<t}$ (`set_adaptation_history`) e registro de exposição descritiva nas Seções 8 e 9 de [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) |
| **03.6** | Métricas co-primárias (`AP`, `Brier`), família `F1` (`16` hipóteses com interação `(M4-M3)-(M2-M1)`), Holm-Bonferroni, critérios de conflito e margens TOST/não inferioridade | `Homologada` | Seções 10–12 de [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) e funções confirmatórias testadas em `tests/test_stage03_frozen_protocol.py` |
| **03.7** | Verificação de escala no Google Colab (`25k`, `50k` e `191.072` medidos em `TRAIN`, separados de projeções lineares, sem consultar `OOS`/`OOT`/`OOU`) | `Homologada` | Validada no Google Colab (`commit 70f5e6a`, `123,97 s` totais, RSS pico `1.096,6 MiB`): `QFM_NC_2L 6q` mediu `1,85 s` (`25k`), `3,71 s` (`50k`) e `14,20 s` (`191.072` dev) em [benchmark_escala_25k_50k.csv](../results/stage03/protocol_validation/benchmark_escala_25k_50k.csv) |
| **03.8** | Consolidação documental e configuração versionável do protocolo | `Homologada` | [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) (`v1.1`), [stage03_experimental_protocol.json](../configs/stage03_experimental_protocol.json), `DECISIONS.md` (`DEC-020`–`DEC-023`), `CONTEXT.md`, `RESEARCH.md` e `HANDOFF.md` atualizados |
| **03.9** | Homologar e congelar formalmente o protocolo experimental da Etapa 03 (`v1.1`) | `Aguardando homologação` | Todos os 10 ajustes obrigatórios implementados, verificados em `pytest` e selados em [stage03_protocol_freeze_manifest.json](../configs/stage03_protocol_freeze_manifest.json) antes de qualquer métrica externa; aguardando confirmação final da conversa principal para registrar 3/10 etapas homologadas |

---

## Etapas 04 a 10 *(Não Iniciadas — Vedado Iniciar Automaticamente)*

| Etapa | Escopo Previsto | Estado | Pré-requisito de Desbloqueio |
|---|---|---|---|
| **Etapa 04 e seguintes** | Execução no Google Colab dos experimentos congelados (`v1.1`), ablações, análises estatísticas confirmatórias e síntese científica | `Pendente` | Confirmação final do congelamento `03.9` pela conversa principal e autorização explícita para iniciar a Etapa 04 |
