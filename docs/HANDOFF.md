# Transferência entre agentes — QuantumCredit

1. Atualização em 07/12/2026 (BRT).
2. Google Antigravity, assumindo a continuidade do OpenAI Codex (limite de tokens em a9dc3db).
3. Branch main. Base recebida: a9dc3dbb6fe48dc1791132b7d19da17654ac110f. Motor e manifesto da Etapa 08: 23d872ce05f9cf13efa5a86e67b5b2a63b8fc72a. Notebooks 08_* vinculados a essa revisão. Os 13 notebooks da 07.5 permanecem vinculados ao motor 0c930a3.
4. Etapas 01–07 homologadas (7/10). Etapa 07.5 homologada pela conversa principal em 07/12/2026. Etapa 08 preparada, sem execução preditiva externa.
5. Preparar integralmente a Etapa 08 (experimentos científicos definitivos) e encerrar documentalmente a 07.5.
6. Parecer arquivado em docs/reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md (cópia byte a byte, SHA-256 96ab8513…f90a). STAGE_07_5_REPORT.md finalizado com ressalvas (orçamento do otimizador de M4: max_iter=2147483647 com teto de 1,0 h na 07.5.13; tempos globais dos ZIPs). 13 ZIPs, q4_lock.json e SHA256.json publicados em resultados_experimentos_colab/etapa_07_5/ (14/14 hashes conferidos). Agregados extraídos em results/stage07/ e results/stage07_5/. Manifesto configs/stage08_manifest.json (58 modelos: M1–M4, referências R0–R7, M3_4q, M1_enriched e 15 entradas exploratory_075 dos candidatos 04/classic, 05/original, 06/hybrid e 07/hybrid com seus controles do q4_lock). Motor src/stage08.py, src/stage08_analysis.py e src/stage08_colab.py; 12 notebooks 08_01–08_12; DEC-037 e DEC-038.
7. Nenhuma tarefa parcial. A execução da Etapa 08 depende de autorização.
8. Criados: configs/stage08_manifest.json, src/stage08*.py, tests/test_stage08.py, notebooks/08_*.ipynb, docs/reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md, resultados_experimentos_colab/etapa_07_5/*, results/stage07*/. Atualizados: AGENTS.md, README.md, notebooks/README.md, docs/CHECKLIST.md, docs/CONTEXT.md, docs/DECISIONS.md, docs/HANDOFF.md, docs/reports/STAGE_07_5_REPORT.md, .gitignore, .gitattributes. Nenhum arquivo congelado foi alterado.
9. python -m pytest --ignore=tests/test_stage075.py -q; stage08.verify(); geração dos notebooks pelo script do agente com a revisão 23d872ce05f9cf13efa5a86e67b5b2a63b8fc72a.
10. Suíte local (sem PennyLane, XGBoost, CatBoost, LightGBM e Optuna): 115 aprovados, 1 ignorado, 0 falhas em 07/12/2026 (18/18 em tests/test_stage08.py). tests/test_stage075.py exige dependências do Colab.
11. Nenhum resultado preditivo externo foi produzido. Resultados medidos da 07.5 constam do parecer e do relatório (1.680 tentativas, 1.591 válidas, 89 inválidas).
12. Manifesto: configs/stage08_manifest.json (assinatura stage08.KEY = c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f). Notebooks: notebooks/08_*.ipynb. Consolidação: QuantumCredit_08_consolidation.zip (gerado pelo 08_10).
13. Etapa 08 no Colab, na ordem: 08_01 → 08_02 → 08_03 → 08_04 → 08_05 → 08_06 → 08_07 → 08_08 → 08_09 → 08_11 → 08_12 → 08_10 (ordem do manifesto; 08_11 e 08_12 são independentes). Nenhum notebook foi validado no Colab até o momento.
14. Nenhum erro conhecido. Correção aplicada: stage05.logits recebe arrays NumPy em stage08_analysis (pandas 2.2).
15. Bloqueio intencional: AUTHORIZED_BY_MAIN_CONVERSATION = False em src/stage08.py e src/stage08_colab.py até a homologação do manifesto.
16. Submeter configs/stage08_manifest.json e a assinatura à conversa principal; após liberação, ativar a autorização e executar a ordem do item 13.
17. Homologação do manifesto da Etapa 08 e execução real no Colab.
18. Árvore limpa e sincronizada com origin/main após a publicação.

## Registro anterior (Codex, 07/12/2026)

1. Atualização de entrega em 07/12/2026.
2. Codex.
3. Arquivos auditados em 3a0825d; consolidador 274d771. Os 13 notebooks da 07.5 usam o motor 0c930a3.
4. Etapas 01–07 homologadas (7/10). A auditoria da conversa principal conferiu os 11 manifestos da Etapa 07, as assinaturas dos dez relatórios, as divisões e o registro integral das margens. A 07.5 foi concluída em TRAIN e homologada pela conversa principal em 07/12/2026 (13/13 ZIPs, q4_lock.json íntegro; ver docs/reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md). A Etapa 08 está preparada em 12 notebooks com bloqueio de autorização; iniciar a avaliação externa somente após homologação expressa do manifesto configs/stage08_manifest.json pela conversa principal.
5. Otimizar AP com controle de Brier e calibração em validação temporal.
6. Dez execuções da Etapa 07 no Colab, consolidação local e auditoria homologada. Pesquisa e implementação da 07.5 concluídas.
7. 07.5.01–07.5.13 conferidas e arquivadas. A 12 terminou com blend e stacking rejeitados pelo critério de Q3. ZIP 13 completo, com as 12 entradas e o registro de Q4 verificados.
8. Motor em src/stage075_*.py, plano e manifesto em configs/stage075_*. Referências históricas em resultados_experimentos_colab/07_etapa_adaptativa.
9. 1.032 configurações, 906 válidas, 126 inválidas.
10. Suíte local: 119 testes aprovados em 05/12/2026. Os testes em tests/test_stage075.py cobrem NumPy/PennyLane, gradientes, folds, modelos, retomada e consolidação em fixtures pequenas.
11. M4: C=0,1, fração L1=0,25, alpha=0,5. AP reservada 0,03601028.
12. Fontes primárias: ZIPs da etapa e STAGE_07_REPORT.md.
13. Colab pago, Drive opcional. ZIPs públicos contêm agregados.
14. Q4 já inspecionado; usar só após fixar candidatos.
15. Preservar protocolo v1.1 e emenda v1.2.
16. Submeter o relatório final da 07.5 e configs/stage08_manifest.json à homologação. Seguir o catálogo no README após liberação. As 13 entregas estão arquivadas.
17. Somente a conversa principal homologa resultados e autoriza 08.
18. Conservar as revisões imutáveis dos produtores.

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
