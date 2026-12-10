# QuantumCredit

A conversa principal homologou a Etapa 08 com ressalva documental em 10/12/2026. Progresso oficial **8/10**. O protótipo da Etapa 09 aguarda validação funcional e homologação. [Parecer](docs/reports/PARECER_HOMOLOGACAO_ETAPA_08.md) · [Relatório corrigido](docs/reports/STAGE_08_REPORT.md)

Repositório científico compartilhado para desenvolvimento colaborativo entre **OpenAI Codex**, **Google Antigravity** e demais agentes autorizados, sob coordenação da conversa principal de planejamento científico.

## QuantumCredit — Credit Risk Lab

O protótipo Streamlit explora as safras do FM12 Red, os oito contrastes confirmatórios e o circuito QFM_NC_2L. A fonte pública é o ZIP agregado da consolidação 08.10, verificado contra o inventário. A interpretação da RQ2 vem do relatório científico corrigido.

### Executar no computador

Com Python 3.12 ou 3.13, abra um terminal na raiz do repositório e crie um ambiente dedicado.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r app/requirements.txt
python -m streamlit run app/main.py
```

Em Linux ou macOS, ative o ambiente com `source .venv/bin/activate`. Acesse `http://127.0.0.1:8501`. O modo público funciona com os arquivos versionados. Use `QC_PUBLIC_ONLY=1` para restringir uma instalação aos resultados agregados.

### Inferência privada

Na sua máquina ou sessão privada, configure `QC_WORK_ROOT` apontando para a pasta QuantumCredit que contém `stage08_private/` da Etapa 08. O app busca o ZIP original do 08.01 em `results/stage08/<assinatura>/` sob essa raiz e no caminho de equipe definido em `configs/stage08_operations.json`. Para um ZIP guardado em outro local, configure `QC_MODEL_ZIP` com o caminho completo. No PowerShell, use `$env:QC_WORK_ROOT = 'C:\caminho\QuantumCredit'` e, se necessário, `$env:QC_MODEL_ZIP = 'C:\caminho\QuantumCredit_08_01_final_training.zip'` antes de iniciar o Streamlit.

O cache preparado inclui os metadados de partição, covariáveis e desfechos de TRAIN usados na hidratação. Para adaptação, a safra escolhida determina o trimestre histórico e o cache adicional necessário. Os controles RBF e polinomial incluem versões controladas e otimizadas. A interface mantém os modelos em memória privada e exibe somente estimativas para o cenário hipotético inserido. Reserve o modo completo para sessões privadas na interface local.

### Demonstração no Colab

Abra o [notebook 09.01](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/09_01_prototype_demo.ipynb) e execute as células. O Drive vem habilitado. A demonstração embutida mostra inferência quando os artefatos privados são válidos, além da transformação angular e dos contrastes reais. A interface Streamlit pode ser aberta pelo proxy da própria sessão do Colab; disponibilidade de iframe e WebSocket depende do ambiente. A demonstração embutida funciona independentemente do proxy.

## Governança e Navegação Rápida

Antes de qualquer intervenção no repositório, siga o protocolo de início de sessão definido em [AGENTS.md](AGENTS.md):

| Documento | Finalidade |
|---|---|
| [AGENTS.md](AGENTS.md) | Instruções permanentes, regras científicas, restrições de Git e protocolos de sessão |
| [docs/HANDOFF.md](docs/HANDOFF.md) | Estado atual de transferência entre agentes, bloqueadores e próxima ação autorizada |
| [docs/CHECKLIST.md](docs/CHECKLIST.md) | Planejamento numerado por etapas e estado de execução/homologação |
| [docs/CONTEXT.md](docs/CONTEXT.md) | Contexto científico, dataset `FM DataV2` (`FM12 Red`) e arquitetura adaptada ao Colab |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Registro auditável de decisões científicas/técnicas (`DEC-001` a `DEC-023`) |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Revisão bibliográfica crítica (Fourier quântico, substitutos clássicos, TTA tabular e calibração) |
| [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md) | Protocolo científico e experimental congelado da Etapa 03 (`v1.1` — Tarefa `03.9`) |
| [docs/TEMPORAL_AUDIT.md](docs/TEMPORAL_AUDIT.md) | Auditoria cronológica das coortes e viabilidade causal de adaptação temporal (Tarefa 02.3) |
| [docs/reports/STAGE_02_REPORT.md](docs/reports/STAGE_02_REPORT.md) | Relatório consolidado da Etapa 02, avaliação dos Gates `G1`–`G5` e parecer final |
| [docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md](docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md) | Análise científica aprofundada da Etapa 02 para reunião de orientação acadêmica |
| [docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_03.md](docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_03.md) | Parecer científico consolidado da Etapa 03 (`v1.1`) para reunião de orientação acadêmica |
| [docs/DIRETRIZES.md](docs/DIRETRIZES.md) | Texto normativo integral das diretrizes permanentes incorporadas na Etapa 01 |
| [notebooks/README.md](notebooks/README.md) | Especificação técnica dos notebooks Colab e instruções de reutilização de sessão |

## Estrutura do Repositório

```text
quantica_artigos/
├── AGENTS.md                        # Instruções permanentes e protocolos para agentes
├── README.md                        # Visão geral e catálogo de experimentos no Google Colab
├── .gitignore                       # Bloqueio de dados brutos, credenciais e pacotes pesados
├── configs/
│   ├── fm12_red_v3.json             # Offsets HTTP Range, CRCs e metadados verificados (FM12 Red)
│   ├── stage03_experimental_protocol.json    # Especificação versionável do protocolo congelado v1.1
│   └── stage03_protocol_freeze_manifest.json # Hashes SHA-256 dos artefatos congelados na Tarefa 03.9
├── docs/
│   ├── CONTEXT.md                   # Contexto científico e arquitetura experimental consolidada
│   ├── CHECKLIST.md                 # Checklist numerado e estados oficiais (4/10 homologadas)
│   ├── DECISIONS.md                 # Histórico imutável de decisões (DEC-001 a DEC-023)
│   ├── DIRETRIZES.md                # Diretrizes permanentes
│   ├── EXPERIMENTAL_PROTOCOL.md     # Protocolo científico e experimental congelado (v1.1)
│   ├── HANDOFF.md                   # Estado de transferência entre agentes (18 campos)
│   ├── RESEARCH.md                  # Revisão bibliográfica e posicionamento teórico
│   ├── TEMPORAL_AUDIT.md            # Linha do tempo das coortes e análise do Cenário B
│   └── reports/                     # Relatórios científicos das Etapas 02 e 03
├── notebooks/                       # 6 notebooks executáveis e validados no Google Colab (Etapas 02 e 03)
├── results/
│   ├── stage02/                     # Resultados compactos da Etapa 02 (dataset, temporal, classical, quantum)
│   └── stage03/protocol_validation/ # Benchmarks medidos em TRAIN (25k, 50k e 191k) e diagnósticos da Etapa 03
├── src/
│   ├── stage02.py                   # Módulo reproduzível da Etapa 02 (preservado intacto)
│   ├── stage03.py                   # Módulo validado no Colab em 70f5e6a (preservado intacto)
│   └── stage03_frozen_protocol.py   # Pipelines simétricos, controles estáticos/adaptativos e inferência v1.1
└── tests/                           # Testes unitários, estruturais e de congelamento metodológico
```

---

## Experimentos no Google Colab

Todos os experimentos computacionalmente relevantes são executados no **Google Colab da conta do usuário** (sem contratação de serviços pagos adicionais). Repositório oficial: [`https://github.com/Guibas698/QuantumCredit`](https://github.com/Guibas698/QuantumCredit) (branch `main`).

### Padrão Oficial de Botão `Open in Colab`

```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/NOME_DO_NOTEBOOK.ipynb)
```

### Catálogo de Notebooks Experimentais — Etapa 02

| Tarefa | Experimento | Caminho do Notebook | Acesso Colab | Status Atual |
|---|---|---|---|---|
| **02.1** | Aquisição seletiva HTTP 206 (`FM12 Red`), verificação SHA-256/CRC32 e cache Parquet | [notebooks/02_01_dataset_acquisition.ipynb](notebooks/02_01_dataset_acquisition.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/02_01_dataset_acquisition.ipynb) | **`Testada` (Validada no Colab em `732aafa`)** |
| **02.2** | Auditoria em blocos das 1.517 colunas, sentinelas, classes, proxies e vazamentos | [notebooks/02_02_dataset_audit.ipynb](notebooks/02_02_dataset_audit.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/02_02_dataset_audit.ipynb) | **`Testada` (Validada no Colab em `732aafa`)** |
| **02.3** | Auditoria temporal das coortes trimestrais e viabilidade causal de adaptação | [notebooks/02_03_temporal_audit.ipynb](notebooks/02_03_temporal_audit.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/02_03_temporal_audit.ipynb) | **`Testada` (Validada no Colab em `732aafa`)** |
| **02.4** | Piloto clássico (`Dummy`, `LogisticRegression`, `XGBoost`) exclusivamente em `TRAIN` | [notebooks/02_04_classical_pilot.ipynb](notebooks/02_04_classical_pilot.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/02_04_classical_pilot.ipynb) | **`Testada` (Validada no Colab em `732aafa`)** |
| **02.5** | Piloto quântico PennyLane (`4` e `6` qubits, `1` e `2` camadas) + controles clássicos | [notebooks/02_05_quantum_feasibility.ipynb](notebooks/02_05_quantum_feasibility.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/02_05_quantum_feasibility.ipynb) | **`Testada` (Validada no Colab em `732aafa`)** |

### Catálogo de Notebooks Experimentais — Etapa 03

| Tarefa | Experimento | Caminho do Notebook | Acesso Colab | Status Atual |
|---|---|---|---|---|
| **03.7** | Verificação de escala (`25k`, `50k` e `191k` em `TRAIN`), equivalência 1L e sensibilidade `QFM_NC_2L` | [notebooks/03_protocol_validation.ipynb](notebooks/03_protocol_validation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/03_protocol_validation.ipynb) | **`Testada` (Validada no Colab em `70f5e6a`)** |

> **Dica de Reutilização da Mesma Sessão (Zero Downloads Repetidos):** Na Célula 7 de `notebooks/02_01_dataset_acquisition.ipynb`, defina `RUN_ALL_STAGE02_IN_SAME_SESSION = True` para executar sequencialmente `02.1 → 02.2 → 02.3 → 02.4 → 02.5` na mesma VM do Colab aproveitando o cache local `/content/quantumcredit/data/fm12_v3` e baixar um único arquivo consolidado `quantumcredit_stage02_complete_results.zip`.

### Etapa 04 — Preparação definitiva dos dados

Abra o notebook pelo botão abaixo e selecione **Ambiente de execução → Executar tudo**.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/04_data_preparation.ipynb)

### Etapa 05 — Baselines clássicos em TRAIN

Execute em ordem. As três buscas podem usar sessões independentes. Guarde cada ZIP para a calibração e a consolidação. O cache persistente do Drive é opcional. Para comparar CUDA e CPU no XGBoost, selecione uma GPU disponível na sua conta do Colab.

| Ordem | Notebook | Acesso |
|---|---|---|
| 05.01 | DummyClassifier | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/05_01_dummy_classifier.ipynb) |
| 05.02 | Regressão logística | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/05_02_logistic_regression.ipynb) |
| 05.03 | XGBoost | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/05_03_xgboost.ipynb) |
| 05.04 | Calibração | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/05_04_calibration.ipynb) |
| 05.05 | Consolidação | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/05_05_consolidation.ipynb) |

[Plano de busca e separação temporal](docs/STAGE_05_SEARCH_AMENDMENT.md) · [Emenda estatística v1.2 para homologação](docs/STATISTICAL_AMENDMENT_V1_2.md) · [Manifesto v1.2](configs/statistical_amendment_v1_2_manifest.json)

### Fechamento 05.06 — Margens confirmatórias

Executar em CPU após a consolidação dos cinco ZIPs. O notebook calcula as margens da v1.2 em TRAIN Q4 inteiro.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/05_06_confirmatory_margins.ipynb) · [Relatório da Etapa 05](docs/reports/STAGE_05_REPORT.md)

### Etapa 06 — Representações estáticas e controles

Os oito experimentos usam o mesmo TRAIN e a mesma grade de 48 combinações. Guarde cada ZIP. Abra a consolidação depois dos oito experimentos. Para retomar em outra sessão, habilite o Drive no início.

| Ordem | Experimento | Acesso |
|---|---|---|
| 06.01 | Mapa quântico isolado · R3s | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_01_quantum_only.ipynb) |
| 06.02 | Híbrido estático · M3 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_02_hybrid_static.ipynb) |
| 06.03 | Controle RBF · R4s | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_03_rbf_control.ipynb) |
| 06.04 | Controle polinomial · R5s | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_04_polynomial_control.ipynb) |
| 06.05 | Controle exato clássico · R6s | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_05_exact_classical_control.ipynb) |
| 06.06 | Circuito sem emaranhamento · R7s | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_06_no_entanglement.ipynb) |
| 06.07 | Controle PCA · R2 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_07_pca_control.ipynb) |
| 06.08 | Ablação de quatro qubits · M3 | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_08_qubit_ablation.ipynb) |
| 06.09 | Consolidação | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/06_09_consolidation.ipynb) |

[Protocolo de execução e métricas](docs/reports/STAGE_06_REPORT.md) · [Margens confirmatórias arquivadas](results/stage05/05_06_confirmatory_margins/margin_record.json)

### Registro de Reprodutibilidade — Experimentos Definitivos

| Experimento | Commit Hash | Configuração | Versão dos Dados | Dependências Principais | Relatório / Artefatos |
|---|---|---|---|---|---|
| *A preencher nas etapas definitivas (Etapa 02 constitui estudo piloto de viabilidade)* | — | — | `10.17632/bzr2rxttvz.3` | — | — |

### Etapa 07 — Adaptação temporal

Etapa 07 homologada. Execute 07.01–07.10 em qualquer ordem. A 07.11 recebe os dez ZIPs completos. Para retomar em outra sessão, ative a opção de Drive antes da execução.

| Tarefa | Experimento | Colab |
|---|---|---|
| 07.01 | [M2 · Clássico adaptativo](notebooks/07_01_classical_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_01_classical_adaptive.ipynb) |
| 07.02 | [M4 · Híbrido adaptativo](notebooks/07_02_hybrid_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_02_hybrid_adaptive.ipynb) |
| 07.03 | [R4a · Controle RBF](notebooks/07_03_rbf_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_03_rbf_adaptive.ipynb) |
| 07.04 | [R5a · Controle polinomial](notebooks/07_04_polynomial_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_04_polynomial_adaptive.ipynb) |
| 07.05 | [R6a · Equivalente clássico](notebooks/07_05_exact_classical_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_05_exact_classical_adaptive.ipynb) |
| 07.06 | [R7a · Sem emaranhamento](notebooks/07_06_no_entanglement_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_06_no_entanglement_adaptive.ipynb) |
| 07.07 | [R3a · Quântico isolado](notebooks/07_07_quantum_only_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_07_quantum_only_adaptive.ipynb) |
| 07.08 | [R1a · XGBoost adaptativo](notebooks/07_08_xgboost_adaptive.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_08_xgboost_adaptive.ipynb) |
| 07.09 | [Ablação da adaptação](notebooks/07_09_adaptation_ablation.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_09_adaptation_ablation.ipynb) |
| 07.10 | [Atualização supervisionada defasada](notebooks/07_10_delayed_supervised_update.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_10_delayed_supervised_update.ipynb) |
| 07.11 | [Consolidação](notebooks/07_11_consolidation.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_11_consolidation.ipynb) |

### Etapa 07.5 — Otimização exploratória

Comece pela 01. As tarefas 01–11 são independentes. A 12 recebe os onze ZIPs individuais e a 13 recebe os doze ZIPs anteriores. Use Drive para retomar a busca entre sessões. Cada notebook oferece o download do ZIP ao concluir. [Critérios e orçamentos](docs/reports/STAGE_07_5_REPORT.md) · [Pesquisa direcionada](docs/research/STAGE_07_5_OPTIMIZATION_RESEARCH.md).

| Bloco | Notebook | Colab |
|---|---|---|
| 1 | [07.5.01 · Engenharia de características financeiras](notebooks/07_5_01_financial_feature_engineering.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_01_financial_feature_engineering.ipynb) |
| 1 | [07.5.02 · Seleção supervisionada de entradas](notebooks/07_5_02_supervised_feature_selection.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_02_supervised_feature_selection.ipynb) |
| 1 | [07.5.03 · Escala, portas e observáveis quânticos](notebooks/07_5_03_quantum_feature_optimization.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_03_quantum_feature_optimization.ipynb) |
| 2 | [07.5.04 · Ajuste fino da regressão logística](notebooks/07_5_04_logistic_fine_tuning.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_04_logistic_fine_tuning.ipynb) |
| 2 | [07.5.05 · XGBoost clássico e híbrido](notebooks/07_5_05_xgboost_optimization.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_05_xgboost_optimization.ipynb) |
| 2 | [07.5.06 · CatBoost clássico e híbrido](notebooks/07_5_06_catboost_optimization.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_06_catboost_optimization.ipynb) |
| 2 | [07.5.07 · LightGBM clássico e híbrido](notebooks/07_5_07_lightgbm_optimization.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_07_lightgbm_optimization.ipynb) |
| 3 | [07.5.08 · Splines, GAM e EBM](notebooks/07_5_08_interpretable_models.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_08_interpretable_models.ipynb) |
| 3 | [07.5.09 · MLP clássico e híbrido](notebooks/07_5_09_mlp_optimization.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_09_mlp_optimization.ipynb) |
| 3 | [07.5.10 · Perdas para eventos raros](notebooks/07_5_10_rare_event_losses.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_10_rare_event_losses.ipynb) |
| 3 | [07.5.11 · Otimização da adaptação temporal](notebooks/07_5_11_temporal_adaptation_optimization.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_11_temporal_adaptation_optimization.ipynb) |
| 4 | [07.5.12 · Ensemble e stacking](notebooks/07_5_12_ensemble_stacking.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_12_ensemble_stacking.ipynb) |
| 4 | [07.5.13 · Consolidação exploratória](notebooks/07_5_13_consolidation.ipynb) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/07_5_13_consolidation.ipynb) |

[Parecer de homologação da Etapa 07.5](docs/reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md)

### Etapa 08 — Experimentos científicos definitivos *(Homologada com ressalva documental)*

> **Status e recomendações operacionais (`DEC-039`):**
> - A conversa principal auditou a revisão `828d9e6ac3856894c0b0a1bae4a6041eab22ec5c`, aprovou o manifesto [configs/stage08_manifest.json](configs/stage08_manifest.json) (`SHA-256`: `c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f`) e liberou os 12 notebooks para execução no Google Colab (`AUTHORIZED_BY_MAIN_CONVERSATION = True`).
> - **Recomendação importante:** Altere **`USE_GOOGLE_DRIVE = True`** na primeira célula de código de cada notebook para preservar o cache privado e os checkpoints entre sessões do Google Colab. O motor prioriza automaticamente os **modelos confirmatórios na escala integral (`full_202603`)** antes das sementes secundárias e subescalas (`25k`/`50k`), preservando integralmente todas as execuções previstas.
>
> **Ordem de execução no Google Colab:**
> 1. Execute **`08.01`** primeiro (`TRAIN` definitivo, limiares OOF, calibração independente e pacote de modelos ajustados sem linhas individuais).
> 2. Com `08.01` concluído (via Google Drive com `USE_GOOGLE_DRIVE = True` ou upload de `QuantumCredit_08_01_final_training.zip`), os blocos **`08.02` a `08.07`** podem ser executados em paralelo ou em sequência (inclusive `08.05` sem necessidade de cache de `OOT`).
> 3. Execute **`08.08`** (atualização supervisionada defasada `2018Q1 → 2019Q3–Q4`) após `08.03`–`08.06` (ou diretamente a partir de `08.01`), e **`08.09`** (inferência estatística `v1.2` sobre probabilidades alinhadas pré-calculadas) após `08.02`–`08.08`.
> 4. Os experimentos complementares independentes **`08.11`** (família exploratória homologada da `07.5` + controles do `q4_lock.json`) e **`08.12`** (sensibilidade a ruído quântico Kraus e shots finitos em escala reduzida) não dependem de `08.01` e podem rodar em paralelo.
> 5. Execute **`08.10` (`08_10_consolidation.ipynb`) por último**: ele importa os **11 pacotes `.zip` anteriores sem repetir nenhum treinamento** e gera `QuantumCredit_08_consolidation.zip` + `STAGE_08_REPORT.md`.

| Ordem | Notebook | Dependências | Pacote Exportado | Colab |
|---:|---|---|---|---|
| 1 | [08.01 · Treinamento definitivo em `TRAIN`](notebooks/08_01_final_training.ipynb) | Nenhuma | `QuantumCredit_08_01_final_training.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_01_final_training.ipynb) |
| 2 | [08.02 · Avaliação retrospectiva `OOS` (2016)](notebooks/08_02_oos_retrospective.ipynb) | `08.01` | `QuantumCredit_08_02_oos_retrospective.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_02_oos_retrospective.ipynb) |
| 3 | [08.03 · `OOT` (2018) · Modelos estáticos](notebooks/08_03_oot_static.ipynb) | `08.01` | `QuantumCredit_08_03_oot_static.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_03_oot_static.ipynb) |
| 4 | [08.04 · `OOT` (2018) · Modelos adaptativos (`E2`)](notebooks/08_04_oot_adaptive.ipynb) | `08.01` | `QuantumCredit_08_04_oot_adaptive.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_04_oot_adaptive.ipynb) |
| 5 | [08.05 · `OOU` (2019→2020) · Modelos estáticos](notebooks/08_05_oou_static.ipynb) | `08.01` | `QuantumCredit_08_05_oou_static.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_05_oou_static.ipynb) |
| 6 | [08.06 · `OOU` (2019→2020) · Modelos adaptativos (`E2`)](notebooks/08_06_oou_adaptive.ipynb) | `08.01` | `QuantumCredit_08_06_oou_adaptive.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_06_oou_adaptive.ipynb) |
| 7 | [08.07 · Ablações da adaptação (`E0/E1/E2/E3`, ramos)](notebooks/08_07_adaptation_ablation.ipynb) | `08.01` | `QuantumCredit_08_07_adaptation_ablation.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_07_adaptation_ablation.ipynb) |
| 8 | [08.08 · Atualização supervisionada defasada (`F5`)](notebooks/08_08_delayed_supervised_update.ipynb) | `08.01`, `08.03`–`08.06` | `QuantumCredit_08_08_delayed_supervised_update.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_08_delayed_supervised_update.ipynb) |
| 9 | [08.09 · Inferência estatística `v1.2` (`F1`–`F5`, blocos, `TOST`)](notebooks/08_09_statistical_inference.ipynb) | `08.01`–`08.08` | `QuantumCredit_08_09_statistical_inference.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_09_statistical_inference.ipynb) |
| 10 | [08.11 · Família exploratória `07.5` + controles do lock](notebooks/08_11_exploratory_075.ipynb) | Independente | `QuantumCredit_08_11_exploratory_075.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_11_exploratory_075.ipynb) |
| 11 | [08.12 · Sensibilidade a ruído quântico Kraus e shots](notebooks/08_12_quantum_noise_sensitivity.ipynb) | Independente | `QuantumCredit_08_12_quantum_noise_sensitivity.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_12_quantum_noise_sensitivity.ipynb) |
| 12 | [08.10 · Consolidação final da Etapa 08 *(executar por último)*](notebooks/08_10_consolidation.ipynb) | `08.01`–`08.09`, `08.11`, `08.12` | `QuantumCredit_08_consolidation.zip` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/08_10_consolidation.ipynb) |
