# Checklist Mestre de Execução — `QuantumCredit` (`CHECKLIST.md`)

Controle oficial de planejamento, tarefas numeradas e estados de execução (progresso homologado atual: **2/10 etapas**).

**Estados permitidos:** `Pendente` | `Em andamento` | `Implementada` | `Testada` | `Aguardando homologação` | `Homologada` | `Bloqueada`.

> **Regras críticas:**
> - Toda mudança de estado exige evidência objetiva.
> - **Nunca marcar experimentos do Colab como `Testada` ou `Homologada` antes da execução real no Google Colab e inspeção dos artefatos gerados.**
> - **Somente a conversa principal de planejamento científico pode homologar etapas completas (`Homologada`) e autorizar o avanço para a Etapa 04.**

---

## Etapa 01 — Governança Multiagente, Estrutura do Repositório e Adaptação ao Google Colab

**Estado geral da Etapa 01:** `Homologada` *(conclusão reportada e aceita pela conversa principal na abertura da Etapa 03 — progresso 2/10).*

| Tarefa | Descrição | Estado | Evidência / Critério de Aceite |
|---|---|---|---|
| **01.1–01.7** | Repositório local/remoto, proteção `.gitignore`, `AGENTS.md`, padrão de notebooks Colab e documentos permanentes de governança | `Homologada` | Repositório [`Guibas698/QuantumCredit`](https://github.com/Guibas698/QuantumCredit) ativo, `QuantumAML` intocado e governança auditada |

---

## Etapa 02 — Auditoria do Dataset e Pilotos de Viabilidade Clássica e Quântica

**Estado geral da Etapa 02:** `Homologada` *(homologada pela conversa principal com ressalvas metodológicas incorporadas integralmente na Etapa 03; resultados de `commit 732aafa` / `ae89db8` preservados sem alterações).*

| Tarefa | Descrição | Estado | Evidência Consolidada |
|---|---|---|---|
| **02.1** | Aquisição seletiva (`HTTP 206 Range`), cache de sessão e conversão Parquet (`FM12 Red`) | `Homologada` | `1.473.200` contratos, `~18,60 MiB` em Parquet, hashes `SHA-256` registrados em `results/stage02/dataset/` |
| **02.2** | Auditoria em blocos das 1.517 colunas, rótulos `DFlag`, sentinelas, proxies e vazamentos | `Homologada` | `37.905` inadimplentes totais, `0` sobreposições de `Loanref`, `28` atributos elegíveis e exclusão de `servicer_*`/geografia |
| **02.3** | Auditoria temporal das coortes e viabilidade causal da adaptação (**Cenário B**) | `Homologada` | `TRAIN/OOS` (2016), `OOT` (2018), `OOU` (2019→2020) auditados em [TEMPORAL_AUDIT.md](TEMPORAL_AUDIT.md) |
| **02.4** | Piloto de Machine Learning clássico exclusivamente em `TRAIN` | `Homologada` | `LogReg 25k` (`AP=0,034801`, `AUC=0,695552`) e `enriquecido 5k` (`AP=0,036050`, `AUC=0,701153`, menor calibração) |
| **02.5** | Piloto de Quantum ML em PennyLane (`4q`/`6q`, `1L`/`2L`) + controles não lineares | `Homologada` | `2.048` exemplos em `0,159–0,357 s`; controle `RBF` superior em amostra pequena (`25` pos.), sem alegação de vantagem quântica |
| **02.6–02.7** | Relatório consolidado e homologação com ressalvas pela conversa principal | `Homologada` | [STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md) e [PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md](reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md) |

---

## Etapa 03 — Consolidação do Protocolo Científico e Experimental

**Estado geral da Etapa 03:** `Aguardando homologação` *(todas as tarefas `03.1` a `03.8` implementadas e testadas, incluindo medição empírica real de escala em `25k`, `50k` e `191.072` contratos no Google Colab em `main@70f5e6a`; protocolo completo pronto para congelamento formal pela conversa principal).*

| Tarefa | Descrição | Estado | Evidência Atual / Critério Pendente |
|---|---|---|---|
| **03.1** | Refinamento da contribuição científica e codificação angular adaptativa (`E0`, `E1`, `E2`, `E3`) | `Testada` | `AdaptiveAngularEncoder` em [src/stage03.py](../src/stage03.py) + análise de saturação e perda de nível financeiro validada em `pytest` |
| **03.2** | Demonstração da equivalência clássica exata do circuito 1L e arquitetura não comutativa `QFM_NC_2L` sem fases `RZ` invisíveis | `Testada` | Prova algébrica em [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) + teste numérico ($\varepsilon < 10^{-15}$) e sensibilidade por componente aprovados em `tests/test_stage03_protocol.py` |
| **03.3** | Matriz fatorial $2 \times 2$ (`M1`–`M4`) e baselines/controles justificados (`R0`–`R7`) | `Implementada` | Especificada na Seção 6 de [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) e implementada em `build_leakfree_feature_pipeline` |
| **03.4** | Estratégia de amostragem (`25k`/`50k` naturais), correção de *prior* e pipeline CV sem vazamento | `Testada` | Isolamento intra-fold comprovado por perturbação adversarial em `test_fold_wise_pipeline_zero_cv_leakage` (`pytest`) |
| **03.5** | Protocolo temporal explícito (`OOS` retrospectivo, `OOT 2018Q2–Q4` prospectivo conservador, `2018Q1` sensibilidade, `OOU` e atualização defasada `2018Q1 → 2019Q3–Q4`) | `Implementada` | Cronologia, janelas $\mathcal{H}_{<t}$ e divulgação de exposição descritiva consolidadas nas Seções 8 e 9 de [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) |
| **03.6** | Métricas co-primárias (`AP`, `Brier`), calibração (`Intercept`, `Slope`, `BSS`) e bootstrap pareado estratificado/blocos | `Testada` | Funções estatísticas implementadas em [src/stage03.py](../src/stage03.py) e validadas em `test_prior_correction_calibration_and_bootstrap` |
| **03.7** | Verificação de escala no Google Colab (`25k` e `50k` reais de `TRAIN`, sem consultar `OOS`/`OOT`/`OOU`) | `Testada` | **Validada no Google Colab** (`2026-11-29T02:09:45Z`, commit `70f5e6a`, PennyLane `0.45.1`, `123,97 s` totais, RSS pico `1.096,6 MiB`): `QFM_NC_2L` `6q` mediu `1,85 s` (`25k`), `3,71 s` (`50k`) e **`14,20 s` (`191.072` dev completo)** em [benchmark_escala_25k_50k.csv](../results/stage03/protocol_validation/benchmark_escala_25k_50k.csv). |
| **03.8** | Consolidação documental e configuração versionável do protocolo | `Aguardando homologação` | [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md), [RESEARCH.md](RESEARCH.md), [stage03_experimental_protocol.json](../configs/stage03_experimental_protocol.json), `DECISIONS.md` e `HANDOFF.md` consolidados com os dados reais de escala |
| **03.9** | Homologar e congelar formalmente o protocolo experimental da Etapa 03 | `Pendente` | Revisão final e aprovação exclusiva pela conversa principal de planejamento científico |

---

## Etapas 04 a 10 *(Não Iniciadas — Vedado Iniciar Automaticamente)*

| Etapa | Escopo Previsto | Estado | Pré-requisito de Desbloqueio |
|---|---|---|---|
| **Etapa 04 e seguintes** | Execução dos experimentos congelados, ablações, análises estatísticas definitivas e síntese científica | `Pendente` | Execução de `03.7` no Colab + homologação formal e congelamento do protocolo pela conversa principal |
