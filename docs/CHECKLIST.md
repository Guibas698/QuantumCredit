# Checklist Mestre de Execução — `QuantumCredit` (`CHECKLIST.md`)

## Operação da Etapa 08 · 08/12/2026

- [x] Configurar os 12 notebooks com Drive, autorização e revisão fixa.
- [ ] Retomar 08.01 no Colab, coletar os pacotes e conferir lacunas antes da homologação.


Etapas 01–07 homologadas (7/10). A auditoria da conversa principal conferiu os 11 manifestos da Etapa 07, as assinaturas dos dez relatórios, as divisões e o registro integral das margens. A 07.5 foi concluída em TRAIN. A 08 está preparada; iniciar a avaliação externa somente após homologação expressa da conversa principal.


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

**Estado geral da Etapa 03** — `Homologada` pela conversa principal na abertura da Etapa 04. Protocolo v1.1 congelado.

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
| **03.9** | Congelamento do protocolo v1.1 | `Homologada` | Confirmação explícita na solicitação de abertura da Etapa 04 e seis arquivos verificados no manifesto |

---
## Etapa 04 — Preparação definitiva dos dados

| Tarefa | Estado | Evidência |
|---|---|---|
| 04.1–04.3 · Dados, características e divisões | Testada | Manifesto integral conferido com as 16 coortes da Etapa 02 |
| 04.4 · Integridade e prevenção de vazamento | Testada | 15 casos aprovados localmente e no Colab |
| 04.5 · Preparação integral no Colab | Homologada | ZIP do Colab conferido, dez amostras e 71.957 × 27 na validação |

Etapa 04 homologada pela conversa principal em 29/11/2026.

## Etapa 05 — Baselines clássicos em TRAIN

| Tarefa | Estado | Evidência pendente no Colab |
|---|---|---|
| 05.1 · Emenda estatística v1.2 | Homologada (redação documental) | Redação aprovada pela conversa principal em 30/11/2026; código e manifesto preservados |
| 05.01 Dummy | Testada | ZIP do Colab conferido em 30/11/2026. Onze ajustes em CPU. Na seleção interna, AP 0,014304 e Brier 0,014114 no ajuste principal. [Manifesto](../results/stage05/05_01_dummy/manifest.json) |
| 05.02 Regressão logística | Testada | 44/48 convergiram e 10/10 ajustes de estabilidade concluídos. [Manifesto](../results/stage05/05_02_logistic/manifest.json) |
| 05.03 XGBoost | Testada | NVIDIA L4 via CUDA, 160/160 configurações e 14/14 ajustes de estabilidade. [Manifesto](../results/stage05/05_03_xgboost/manifest.json) |
| 05.04 Calibração | Testada | Três modelos fixados, 14.448 contratos para calibração e 14.234 para avaliação interna. [Manifesto](../results/stage05/05_04_calibration/manifest.json) |
| 05.05 Consolidação | Testada | Quatro ZIPs de origem verificados e tabelas reconciliadas. [Relatório consolidado](../results/stage05/05_05_consolidation/resumo.md) |

Seis testes locais adicionais cobrem busca, retomada, folds, fallback de GPU e integração em base pequena. 05.06 testada no Colab. Registro de margens integral conferido e arquivado. **Etapa 05 homologada**, incluindo as margens confirmatórias da v1.2 em sua precisão original.

## Etapa 06 — Representações estáticas

**Estado geral da Etapa 06** — `Homologada`. Nove execuções concluídas e conferidas exclusivamente em TRAIN.

06.01–06.08 implementadas para execução independente em TRAIN. 06.09 consolida os oito ZIPs. Validação local em pequena escala; 06.01 testada no Colab (30/48 ajustes de busca válidos, 10/10 ajustes de estabilidade). 06.02 testada no Colab (44/48 ajustes de busca válidos e 14/14 ajustes de estabilidade). 06.04 testada no Colab (44/48 ajustes válidos, 10/10 de estabilidade). 06.06 testada no Colab (44/48 ajustes válidos, 14/14 de estabilidade). 06.03 testada no Colab (44/48 ajustes válidos, 14/14 de estabilidade). 06.07 testada no Colab (48/48 ajustes válidos, 10/10 de estabilidade). 06.05 testada no Colab (44/48 ajustes válidos, 10/10 de estabilidade). 06.08 testada no Colab (44/48 configurações válidas, 14/14 ajustes de estabilidade). Oito ZIPs conferidos. 06.09 testada no Colab e consolidação conferida. Homologação com ressalvas documentais registrada em 01/12/2026.

[Relatório da Etapa 04](reports/STAGE_04_REPORT.md)

## Etapa 07 — Adaptação temporal

**Homologada**. 07.01–07.11 implementadas. Todos os dez ZIPs individuais conferidos e arquivados: 07.01 (clássico), 07.02 (híbrido), 07.03 (RBF), 07.04 (polinomial), 07.05 (equivalente clássico), 07.06 (sem emaranhamento), 07.07 (quântico isolado), 07.08 (XGBoost), 07.09 (ablação) e 07.10 (atualização defasada). 07.11 consolidada localmente a partir dos dez ZIPs do Colab. Manifesto conferido. Auditoria homologada. [Relatório](reports/STAGE_07_REPORT.md).

## Etapa complementar 07.5 — Otimização exploratória

**Estado geral da Etapa 07.5:** `Homologada` *(homologada oficialmente pela conversa principal em 07/12/2026 após auditoria independente dos `13/13` ZIPs e do `q4_lock.json` — `1.680` tentativas [`1.591` válidas, `89` inválidas], `35/35` escolhas e fronteiras de Pareto, `105/105` avaliações de estabilidade e `11/11` decisões de shortlist reproduzidas; progresso oficial **7/10 etapas**).*

- Parecer oficial arquivado: [PARECER_HOMOLOGACAO_ETAPA_07_5.md](reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md) · Relatório consolidado: [STAGE_07_5_REPORT.md](reports/STAGE_07_5_REPORT.md) · Agregados extraídos: `results/stage07_5/07_5_13_consolidation/`.
- Inventário `SHA-256` arquivado em `resultados_experimentos_colab/etapa_07_5/`:
  - `07.5.01` (`financial_feature_engineering.zip`): `81f5590e58b3f37689f3e08ce6a2aca64501252fce3e9ed202ae16440d71dcf2`
  - `07.5.02` (`supervised_feature_selection.zip`): `0273d14455c9dd7c45123e13d1fd51473436286d9de7d5161c06d07b12c7785e`
  - `07.5.03` (`quantum_feature_optimization.zip`): `f74b32fc8fd19535bfd125bc2c2f708911be097707a98f62e1bc16c509225bfb`
  - `07.5.04` (`logistic_fine_tuning.zip`): `82d266a4b3a2830f9ae200946ffa4b58e5c8dc0e3fde2ee3a4cab5b107c9e4b4`
  - `07.5.05` (`xgboost_optimization.zip`): `191499bc2a9688eb19cdcc4af70a9314d1528cca97b158a95265b4015dce73cf`
  - `07.5.06` (`catboost_optimization.zip`): `92a5254c67e124f966d7d000d113f46dc9393b4cfb63c0ba9febdbf4cfad5c6e`
  - `07.5.07` (`lightgbm_optimization.zip`): `be14a9517dc5f62198f490e150bc58f49882d6ab226f06667ca6f7d111f2a8a5`
  - `07.5.08` (`interpretable_models.zip`): `21a31c2555628f336f0b3a9ed389dde3f22a1672db4eac3331c61b74d31e947a`
  - `07.5.09` (`mlp_optimization.zip`): `743bbc76bac9fbb40bdc003ab7584693ef51f0f3f3271ce2de1ccf264a8f0d57`
  - `07.5.10` (`rare_event_losses.zip`): `d568294a110cac1c71b6bf0d9d582f08605d9b0fcec13674fe37bb0ea6ecd005`
  - `07.5.11` (`temporal_adaptation_optimization.zip`): `f7a4e858e4ef4443313e696b64738e4679e25fe7fa211ff6a1b0f7f95eaa14ad`
  - `07.5.12` (`ensemble_stacking.zip`): `fd928414b26e3655737ab9322d7dc7f1303fe26998b69ecc5e7a9da72b9c9f7f`
  - `07.5.13` (`consolidation.zip`): `f2662be849698a16a96fd33b2c4b80f19686256e24349239bc27786a3c4b1dab`
  - `q4_lock.json`: `e5b2088b64e30c0157d172d2c2f8b28f692712d281c9945caba611edc2d75e08` (payload `518df27be03d453809112f3cea1334fef58cf9fa8af1bcb8f8f197a736f2922f`)

---

## Etapa 08 — Experimentos Científicos Definitivos (Manifesto Aprovado · Execução Externa Autorizada no Google Colab)

**Estado geral da Etapa 08:** `Implementada` *(manifesto `c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f` auditado na revisão `828d9e6` e **execução preditiva externa no Google Colab expressamente autorizada pela conversa principal em 08/12/2026**; suíte local de testes aprovada em fixtures sintéticas; notebooks liberados com `AUTHORIZED_BY_MAIN_CONVERSATION = True`, recomendando `USE_GOOGLE_DRIVE = True`; pendente execução real pelo usuário no Google Colab).*

| Tarefa | Notebook / Entrega | Estado | Evidência Local / Critério Pendente no Colab |
|---|---|---|---|
| **08.00** | Manifesto definitivo, motor modular, verificações operacionais (`requires_history`, `assert_no_private_rows`, CPU sem `nvidia-smi`, priorização confirmatória) e suíte de testes | `Testada` *(fixture local)* | [stage08_manifest.json](../configs/stage08_manifest.json) (`c20ded82...`), [stage08.py](../src/stage08.py), [stage08_analysis.py](../src/stage08_analysis.py), [stage08_colab.py](../src/stage08_colab.py) e `tests/test_stage08.py` aprovados localmente (`DEC-039`) |
| **08.01** | `08_01_final_training.ipynb` (`TRAIN` definitivo, OOF, calibração independente e estimadores sem dados privados, priorizando confirmatórios `full_202603`) | `Implementada` | Liberado (`AUTHORIZED_BY_MAIN_CONVERSATION = True`); aguarda execução real no Google Colab e retorno de `QuantumCredit_08_01_final_training.zip` |
| **08.02** | `08_02_oos_retrospective.ipynb` (`OOS 2016` retrospectivo) | `Implementada` | Liberado; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_02_oos_retrospective.zip` |
| **08.03** | `08_03_oot_static.ipynb` (`OOT 2018` modelos estáticos) | `Implementada` | Liberado; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_03_oot_static.zip` |
| **08.04** | `08_04_oot_adaptive.ipynb` (`OOT 2018` modelos adaptativos causais `E2`) | `Implementada` | Liberado; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_04_oot_adaptive.zip` |
| **08.05** | `08_05_oou_static.ipynb` (`OOU 2019→2020` modelos estáticos, validado sem cache de `OOT`) | `Implementada` | Liberado e testado localmente sem `OOT`; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_05_oou_static.zip` |
| **08.06** | `08_06_oou_adaptive.ipynb` (`OOU 2019→2020` modelos adaptativos causais `E2`) | `Implementada` | Liberado; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_06_oou_adaptive.zip` |
| **08.07** | `08_07_adaptation_ablation.ipynb` (`E0`, `E1`, `E2`, `E3` separada, `M4lin`, `M4ang`) | `Implementada` | Liberado; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_07_adaptation_ablation.zip` |
| **08.08** | `08_08_delayed_supervised_update.ipynb` (`OOT 2018Q1 → OOU 2019Q3–Q4`, `F5`) | `Implementada` | Liberado; maturidade estrita testada em fixture; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_08_delayed_supervised_update.zip` |
| **08.09** | `08_09_statistical_inference.ipynb` (inferência `v1.2` `F1`, `F2`–`F5`, blocos e `TOST`) | `Implementada` | Liberado; bootstrap sobre probabilidades alinhadas validado em fixture; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_09_statistical_inference.zip` |
| **08.11** | `08_11_exploratory_075.ipynb` (`04/classic`, `05/original`, `06/hybrid`, `07/hybrid` + controles do lock) | `Implementada` | Liberado; ambiente isolado configurado e separado de `F1`; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_11_exploratory_075.zip` |
| **08.12** | `08_12_quantum_noise_sensitivity.ipynb` (ruído Kraus e shots finitos em `QFM_NC_2L`) | `Implementada` | Liberado; simulador Kraus validado localmente contra statevector; aguarda execução real no Google Colab e retorno de `QuantumCredit_08_12_quantum_noise_sensitivity.zip` |
| **08.10** | `08_10_consolidation.ipynb` (`QuantumCredit_08_consolidation.zip` + `STAGE_08_REPORT.md` sem retreino) | `Implementada` | Liberado; consolidação sem acesso a dados brutos testada em fixture; aguarda execução no Google Colab após os 11 pacotes anteriores |
