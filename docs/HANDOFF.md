# Transferência entre agentes — QuantumCredit

1. **Data** — 29/11/2026.
2. **Agente** — OpenAI Codex.
3. Revisão — notebooks publicados em `472f3a5`, motor experimental fixado em `4103934`.
4. **Estado** — Etapa 03 homologada. Etapa 04 homologada. Progresso oficial 4/10.
5. Objetivo — formalizar a emenda v1.2 e executar os baselines em TRAIN.
6. Concluído — Etapa 04 homologada. Cinco notebooks de baselines publicados e pacote estatístico preparado para homologação.
7. Parcial — baselines reais e margens confirmatórias aguardam execução interna e registro.
8. Arquivos — ver docs/STATISTICAL_AMENDMENT_V1_2.md, configs/statistical_amendment_v1_2_manifest.json e docs/STAGE_05_SEARCH_AMENDMENT.md.
9. **Comandos** — `python -m pytest -q`, verificação de hashes e estrutura do notebook, `git status --short`.
10. Testes — suíte local de regressão, testes dos baselines e dos critérios v1.2 executados sobre exemplos pequenos.
11. **Resultados** — Os seis arquivos congelados conferem. A suíte verifica projeção, ordem, separação, amostragem, janelas e equivalência angular.
12. **Artefatos** — Relatório em `docs/reports/`. Manifesto, testes e resumo do ZIP recebido em `results/stage04/data_preparation/`.
13. Pendente no Colab — executar 05.01–05.05 e devolver os ZIPs.
14. Questões conhecidas — justificar e arquivar margens operacionais finitas e positivas antes da avaliação externa.
15. Bloqueadores — homologação documental v1.2 para uso confirmatório; resultados internos para definir margens.
16. **Próxima ação autorizada** — Submeter a versão documental v1.2 à conversa principal.
17. **Aceite pendente** — Homologação documental da emenda v1.2.
18. Git — publicação dos notebooks e das evidências da Etapa 04 concluída. O pacote v1.2 segue como candidato documental.

## Atualização da Etapa 05 — 29/11/2026

O usuário autorizou ampliar as buscas em TRAIN, organizar cinco notebooks e publicar os arquivos. A conta Colab é paga e oferece mais de um modelo de GPU. Revisão do código fixada no bootstrap de cada notebook. O registro recebido na tarefa 05.1 confirmou a homologação da Etapa 04 e o progresso de 4/10.

O módulo stage05 e a interface stage05_colab implementam a emenda operacional em docs/STAGE_05_SEARCH_AMENDMENT.md. O manifesto congelado permanece intacto. O registro textual de aprovação foi incorporado em docs/records/. Redação candidata, módulo inferencial, testes e novo manifesto estão identificados em docs/STATISTICAL_AMENDMENT_V1_2.md. A conversa principal homologará a entrega documental.

A suíte local cobre o fluxo completo com uma base pequena. As execuções reais, a GPU vencedora, as métricas e a escolha de hiperparâmetros aguardam o Colab. Executar 05.01, 05.02, 05.03, 05.04 e 05.05. Cada execução entrega um ZIP. A calibração usa os três primeiros, e a consolidação usa os quatro anteriores. O relatório final usa apenas artefatos agregados. A próxima etapa depende de autorização.

## Histórico preservado da transição anterior

# Documento de Transferência entre Agentes (`HANDOFF.md`)

Registro obrigatório para continuidade auditável entre **OpenAI Codex**, **Google Antigravity** e demais agentes.

- **1. Data da última atualização:** 2026-11-29 (00:20 BRT / UTC-3)
- **2. Agente responsável pela última execução:** Google Antigravity
- **3. Branch e commit de referência:** Branch `main` | Remoto `origin`: `https://github.com/Guibas698/QuantumCredit.git` | Etapa 02 auditada em `732aafa` (`732aafacb82cafbe95476cedcdd348e1226dfc76`); validação de escala da Etapa 03 executada no Google Colab em `70f5e6a` (`70f5e6a553c4962f51f6113a46ce097a52a8fdeb`); protocolo `v1.1` congelado na Tarefa `03.9` e sincronizado em `origin/main`. Repositório `Guibas698/QuantumAML` preservado intacto.
- **4. Etapa e tarefa atuais:** **Etapa 03 (`03.9`) concluída — Protocolo `v1.1` congelado** (**progresso 3/10 etapas**, condicionado à confirmação final da conversa principal). **Etapa 04 NÃO iniciada** *(vedado iniciar automaticamente)*.
- **5. Objetivo da tarefa:** Executar a Tarefa `03.9` (homologação e congelamento do protocolo experimental `v1.1`), incorporando e verificando integralmente os 10 ajustes metodológicos obrigatórios determinados pela conversa principal sem modificar o dataset, sem rodar experimentos preditivos externos e sem iniciar a Etapa 04.
- **6. Atividades concluídas:**
  - Implementação de [src/stage03_frozen_protocol.py](../src/stage03_frozen_protocol.py) preservando [src/stage03.py](../src/stage03.py) byte a byte idêntico ao hash `SHA-256` validado no Google Colab em `70f5e6a`:
    - `AdaptiveLinearStandardizer` (adapta apenas atributos numéricos contínuos do ramo linear clássico, mantendo indicadores *one-hot*/binários inalterados e corrigindo o fato de que na `v1.0` `M2` seria idêntico a `M1`);
    - Controles estáticos e adaptativos iso-dimensionais ($d + 2n - 1$): `R4s/R4a` (`IsoDimRBFTransformer` com regra `scale`), `R5s/R5a` (`IsoDimPolyTransformer` grau 2), `R6s/R6a` (equivalente exato 1L) e `R7s/R7a` (`QFM_NC_Prod` sem emaranhamento), todos consumindo exatamente os mesmos ângulos e a mesma janela histórica $\mathcal{H}_{<t}$ via `set_adaptation_history`;
    - Inferência confirmatória (`paired_bootstrap_contrasts`, `oriented_contrast` com interação `(M4 - M3) - (M2 - M1)` orientada para melhoria em maximização e minimização, `holm_bonferroni`, `derive_margins_from_internal_validation`, `tost_equivalence` e `classify_contrast_outcome`).
  - Reescrita de [docs/EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) para a versão congelada **`v1.1`** (17 seções) e atualização de [configs/stage03_experimental_protocol.json](../configs/stage03_experimental_protocol.json).
  - Geração do manifesto criptográfico de congelamento [configs/stage03_protocol_freeze_manifest.json](../configs/stage03_protocol_freeze_manifest.json) com hashes `SHA-256` dos 6 artefatos normativos/código antes de qualquer consulta a métricas preditivas externas.
  - Revisão e moderação de afirmações em `EXPERIMENTAL_PROTOCOL.md`, `CONTEXT.md`, `RESEARCH.md`, `README.md` e `docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_03.md` (remoção de qualquer afirmação de optimalidade dos 6 qubits, concentração de medida em 8 qubits, *concept drift* comprovado por marginais, causalidade da pandemia ou vantagem quântica, e rotulagem explícita de projeções lineares vs. medições diretas).
  - Registro das decisões `DEC-020` a `DEC-023` em [docs/DECISIONS.md](DECISIONS.md) (preservando intactas `DEC-001` a `DEC-019`) e atualização de [docs/CHECKLIST.md](CHECKLIST.md) e deste `HANDOFF.md`.
- **7. Atividades parcialmente concluídas:**
  - Nenhuma pendência técnica na Etapa 03. O progresso de **3/10 etapas** aguarda apenas a confirmação final da conversa principal para autorizar a Etapa 04.
- **8. Arquivos criados ou modificados:**
  - *Preservados sem qualquer modificação (integridade auditada por SHA-256):* `src/stage02.py`, `src/stage03.py`, `configs/fm12_red_v3.json`, `notebooks/02_01_*.ipynb` .. `02_05_*.ipynb`, `notebooks/03_protocol_validation.ipynb`, `results/stage02/**`, `results/stage03/protocol_validation/**`, `docs/TEMPORAL_AUDIT.md`, `docs/reports/STAGE_02_REPORT.md`, `docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_02.md`.
  - *Criados na Tarefa `03.9`:* `src/stage03_frozen_protocol.py`, `tests/test_stage03_frozen_protocol.py`, `configs/stage03_protocol_freeze_manifest.json`.
  - *Atualizados na Tarefa `03.9`:* `docs/EXPERIMENTAL_PROTOCOL.md` (`v1.1`), `configs/stage03_experimental_protocol.json` (`v1.1`), `docs/DECISIONS.md` (`DEC-020`–`DEC-023`), `docs/CHECKLIST.md`, `docs/CONTEXT.md`, `docs/RESEARCH.md`, `docs/reports/PARECER_CIENTIFICO_ORIENTADOR_ETAPA_03.md`, `README.md`, `docs/HANDOFF.md`.
- **9. Comandos relevantes executados:**
  - Geração determinística de `configs/stage03_protocol_freeze_manifest.json` com verificação de hashes `SHA-256`.
  - Execução completa da suíte `python -m pytest tests/ -q` (`34 passed`).
  - Verificação de estado Git (`git status -sb`, `git diff results/`).
- **10. Testes realizados:**
  - **`34/34` testes automatizados aprovados em `pytest`**:
    - `5` em `tests/test_notebooks_structure.py` (estrutura e integridade dos notebooks Colab);
    - `10` em `tests/test_stage02_unit.py` (módulo da Etapa 02);
    - `9` em `tests/test_stage03_protocol.py` (equivalência exata 1L, sensibilidade `QFM_NC_2L`, saturação, CV sem vazamento e hash de `03_protocol_validation.ipynb`);
    - `10` em `tests/test_stage03_frozen_protocol.py` (adaptação restrita a numéricos no ramo linear, orçamento iso-dimensional $d+2n-1$, propagação idêntica de $\mathcal{H}_{<t}$ e igualdade exata de ângulos em `M4/R4a/R5a/R6a/R7a`, orientação da interação para `AP` e `Brier`, Holm-Bonferroni em 16 hipóteses, distinção entre inconclusivo e equivalência TOST, margens de `10%` do *skill* interno e integridade SHA-256 do manifesto de congelamento).
- **11. Resultados efetivamente obtidos:**
  - **Medidos anteriormente no Google Colab (`03.7`, `70f5e6a`, apenas `TRAIN`):** equivalência 1L com $\max|\Delta| = 6{,}66\times 10^{-16}$; `QFM_NC_2L (6q)` com correlação máxima `0,4865` e tempos medidos de `1,8503 s` (`25k`), `3,7108 s` (`50k`) e `14,1952 s` (`191.072` contratos de desenvolvimento, RSS pico `940,2 MiB`). *(Tempos para `263.029` contratos de `TRAIN` completo `≈ 19,5 s`, `OOT` `≈ 31 s` e `OOU` `≈ 39 s` registrados explicitamente como **projeções lineares**).*
  - **Na Tarefa `03.9`:** nenhum novo experimento preditivo foi executado (conforme instrução expressa); protocolo `v1.1` integralmente verificado e congelado antes de consultar métricas externas.
- **12. Localização dos artefatos:**
  - Protocolo congelado e manifesto: [docs/EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md), [configs/stage03_experimental_protocol.json](../configs/stage03_experimental_protocol.json), [configs/stage03_protocol_freeze_manifest.json](../configs/stage03_protocol_freeze_manifest.json).
  - Código congelado para a Etapa 04: [src/stage03_frozen_protocol.py](../src/stage03_frozen_protocol.py) (usar `build_factorial_feature_pipeline` e `set_adaptation_history` na Etapa 04).
  - Benchmarks empíricos da Etapa 03: `results/stage03/protocol_validation/` e `resultados_experimentos_colab/03_07_validacao_escala_protocolo_25k_50k/`.
- **13. Experimentos pendentes no Colab:**
  - **Nenhum** nas Etapas 01–03 (`6/6` notebooks existentes já validados no Google Colab). Os notebooks da Etapa 04 somente serão criados e executados no Google Colab após autorização explícita da conversa principal.
- **14. Erros conhecidos:**
  - Nenhum erro conhecido. *(Nota importante para o agente da Etapa 04: construir os pipelines fatoriais sempre via `stage03_frozen_protocol.build_factorial_feature_pipeline`, jamais via `stage03.build_leakfree_feature_pipeline` legado).*
- **15. Bloqueadores:**
  - Nenhum bloqueador técnico; aguarda-se apenas a confirmação da conversa principal sobre o congelamento `03.9` e a instrução de abertura da Etapa 04.
- **16. Próxima ação autorizada:**
  - Apresentar o relatório breve de conclusão da Tarefa `03.9` à conversa principal para confirmação de **3/10 etapas** e liberação formal da Etapa 04.
- **17. Critérios de aceite ainda pendentes:**
  - Confirmação final da conversa principal de planejamento científico homologando o fechamento da Etapa 03 (`3/10`).
- **18. Alterações locais não commitadas:**
  - Nenhuma alteração rastreável pendente: árvore local limpa e sincronizada com `origin/main` (`https://github.com/Guibas698/QuantumCredit`).
