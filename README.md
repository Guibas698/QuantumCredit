# QuantumCredit

Repositório científico compartilhado para desenvolvimento colaborativo entre **OpenAI Codex**, **Google Antigravity** e demais agentes autorizados, sob coordenação da conversa principal de planejamento científico.

## Governança e Navegação Rápida

Antes de qualquer intervenção no repositório, siga o protocolo de início de sessão definido em [AGENTS.md](AGENTS.md):

| Documento | Finalidade |
|---|---|
| [AGENTS.md](AGENTS.md) | Instruções permanentes, regras científicas, restrições de Git e protocolos de sessão |
| [docs/HANDOFF.md](docs/HANDOFF.md) | Estado atual de transferência entre agentes, bloqueadores e próxima ação autorizada |
| [docs/CHECKLIST.md](docs/CHECKLIST.md) | Planejamento numerado por etapas e estado de execução/homologação |
| [docs/CONTEXT.md](docs/CONTEXT.md) | Contexto científico, dataset `FM DataV2` (`FM12 Red`) e arquitetura adaptada ao Colab |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Registro auditável de decisões científicas/técnicas (`DEC-001` a `DEC-019`) |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Revisão bibliográfica crítica (Fourier quântico, concentração, TTA tabular e calibração) |
| [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md) | Protocolo científico e experimental consolidado da Etapa 03 (`v1.0`) |
| [docs/TEMPORAL_AUDIT.md](docs/TEMPORAL_AUDIT.md) | Auditoria cronológica das coortes e viabilidade causal de adaptação temporal (Tarefa 02.3) |
| [docs/reports/STAGE_02_REPORT.md](docs/reports/STAGE_02_REPORT.md) | Relatório consolidado da Etapa 02, avaliação dos Gates `G1`–`G5` e parecer final |
| [docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md](docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md) | Análise científica aprofundada da Etapa 02 para reunião de orientação acadêmica |
| [docs/DIRETRIZES.md](docs/DIRETRIZES.md) | Texto normativo integral das diretrizes permanentes incorporadas na Etapa 01 |
| [notebooks/README.md](notebooks/README.md) | Especificação técnica dos notebooks Colab e instruções de reutilização de sessão |

## Estrutura do Repositório

```text
quantica_artigos/
├── AGENTS.md                        # Instruções permanentes e protocolos para agentes
├── README.md                        # Visão geral e catálogo de experimentos no Google Colab
├── .gitignore                       # Bloqueio de dados brutos, credenciais e pacotes pesados
├── configs/
│   └── fm12_red_v3.json             # Offsets HTTP Range, CRCs e metadados verificados (FM12 Red)
├── docs/
│   ├── CONTEXT.md                   # Contexto científico e arquitetura experimental
│   ├── CHECKLIST.md                 # Checklist numerado e estados oficiais
│   ├── DECISIONS.md                 # Histórico imutável de decisões
│   ├── DIRETRIZES.md                # Diretrizes permanentes
│   ├── HANDOFF.md                   # Estado de transferência entre agentes (18 campos)
│   ├── TEMPORAL_AUDIT.md            # Linha do tempo das coortes e análise do Cenário B
│   └── reports/
│       └── STAGE_02_REPORT.md       # Relatório consolidado da Etapa 02
├── notebooks/                       # 5 notebooks executáveis da Etapa 02 (Google Colab)
├── results/
│   └── stage02/                     # Resultados compactos transferíveis (dataset, temporal, classical, quantum)
├── src/
│   └── stage02.py                   # Módulo modular reproduzível da Etapa 02
└── tests/                           # Testes unitários leves e validação estrutural dos notebooks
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
| **03.7** | Verificação de escala (`25k` e `50k` em `TRAIN`), equivalência 1L e sensibilidade `QFM_NC_2L` | [notebooks/03_protocol_validation.ipynb](notebooks/03_protocol_validation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/QuantumCredit/blob/main/notebooks/03_protocol_validation.ipynb) | `Implementada` localmente (`pytest` 24/24 OK) · **Aguardando `push` autorizado e execução no Colab** |

> **Dica de Reutilização da Mesma Sessão (Zero Downloads Repetidos):** Na Célula 7 de `notebooks/02_01_dataset_acquisition.ipynb`, defina `RUN_ALL_STAGE02_IN_SAME_SESSION = True` para executar sequencialmente `02.1 → 02.2 → 02.3 → 02.4 → 02.5` na mesma VM do Colab aproveitando o cache local `/content/quantumcredit/data/fm12_v3` e baixar um único arquivo consolidado `quantumcredit_stage02_complete_results.zip`.

### Registro de Reprodutibilidade — Experimentos Definitivos

| Experimento | Commit Hash | Configuração | Versão dos Dados | Dependências Principais | Relatório / Artefatos |
|---|---|---|---|---|---|
| *A preencher nas etapas definitivas (Etapa 02 constitui estudo piloto de viabilidade)* | — | — | `10.17632/bzr2rxttvz.3` | — | — |
