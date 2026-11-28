# Documento de Transferência entre Agentes (`HANDOFF.md`)

Registro obrigatório para continuidade auditável entre **OpenAI Codex**, **Google Antigravity** e demais agentes.

- **1. Data da última atualização:** 2026-11-28 (20:51 BRT / UTC-3)
- **2. Agente responsável pela última execução:** Google Antigravity *(em continuidade à inspeção inicial de offsets/rascunho realizada pelo OpenAI Codex entre 19:59 e 20:08 BRT)*
- **3. Branch e commit de referência:** Branch `main` | Sem commits realizados (`No commits yet on main`) e sem repositório remoto configurado (em respeito estrito à proibição de commits, pushes ou alterações remotas sem autorização explícita).
- **4. Etapa e tarefa atuais:** **Etapa 02** — Tarefas `02.1` a `02.5` no estado **`Implementada`** (código, auditoria estrutural/documental, testes unitários `15/15` e 5 notebooks Colab concluídos localmente); Tarefa `02.6` **`Bloqueada`** aguardando execução dos notebooks na conta Google Colab do usuário e retorno do `.zip` de resultados reais. **Etapa 03 não iniciada.**
- **5. Objetivo da tarefa:** Executar todas as atividades locais autorizadas e viáveis da Etapa 02 (auditoria de acessibilidade, esquema, vazamentos e cronologia temporal do `FM DataV2` / `FM12 Red`, código modular, testes matemáticos/unitários leves e os 5 notebooks executáveis no Google Colab) sem baixar grandes datasets localmente nem inventar resultados empíricos.
- **6. Atividades concluídas:**
  - Protocolo de início de sessão cumprido integralmente, com registro explícito das inconsistências da Etapa 01 e da execução anterior interrompida do Codex (Seção 2 de [docs/reports/STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md)).
  - Reconciliação completa do artigo primário Mushava & Murray (2024, `PMC11220865`, DOI `10.1016/j.dib.2024.110262`) e verificação leve via `HTTP 206 Range` (`< 200 KB` em memória, zero download pesado) dos diretórios centrais de `FM DataV2.zip` (`1,002 GiB`) e `OutOfUniverse.zip` (`47,62 MiB`), confirmando os offsets/CRCs de [configs/fm12_red_v3.json](../configs/fm12_red_v3.json) (`40,89 MiB` compactados para as 4 partições SAS de `FM12 Red`).
  - Descoberta estrutural direta nos cabeçalhos SAS: `TRAIN/OOS/OOT` possuem `1.468` colunas, enquanto `OOU` (`oouandoot_12_red.sas7bdat`) possui `1.517` colunas (+`47 servicer_*` pós-concessão com alto risco de *target leakage*, +`Prepayment_penalty_mortgage`, +`Orgination_year`), além de `1.385` indicadores geográficos (`postalcode_*`, `msa_*`, `is_property_state_*`) com risco de *redlining*.
  - Refatoração completa de [src/stage02.py](../src/stage02.py) corrigindo `NameError: SPEC`, adicionando cache seletivo `.parquet`, auditoria A–E completa, linha do tempo causal, piloto clássico (`M0` Dummy, `M1` LogReg, `M2` XGBoost com limiares OOF estritamente no treino) e piloto quântico em PennyLane (`4` e `6` qubits, `1` e `2` camadas + controles não lineares clássicos + simulador analítico NumPy de verificação cruzada).
  - Criação e aprovação de **15 testes automatizados (`pytest`)** em [tests/test_stage02_unit.py](../tests/test_stage02_unit.py) e [tests/test_notebooks_structure.py](../tests/test_notebooks_structure.py).
  - Geração dos **5 notebooks autocontidos e verificados por `SHA-256`** em `notebooks/02_01_*.ipynb` a `02_05_*.ipynb` (incluindo modo opcional de sessão única na Célula 7 de `02_01` para evitar downloads repetidos).
  - Elaboração de [docs/TEMPORAL_AUDIT.md](TEMPORAL_AUDIT.md) (classificando o dataset no **Cenário B**) e do relatório consolidado preliminar [docs/reports/STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md), além da atualização de `README.md`, `notebooks/README.md`, `docs/CONTEXT.md`, `docs/DECISIONS.md` (`DEC-010`–`DEC-013`) e `docs/CHECKLIST.md`.
- **7. Atividades parcialmente concluídas:**
  - Avaliação empírica final dos Gates `G1`–`G5` e preenchimento das tabelas de métricas reais em [docs/reports/STAGE_02_REPORT.md](reports/STAGE_02_REPORT.md), que dependem obrigatoriamente da execução dos 5 notebooks no Google Colab do usuário.
- **8. Arquivos criados ou modificados:**
  - *Preservados:* `AGENTS.md` (com `DEC-009` do Codex), `docs/DIRETRIZES.md`.
  - *Refinados/atualizados sobre base anterior:* `.gitignore`, `README.md`, `notebooks/README.md`, `configs/fm12_red_v3.json`, `src/stage02.py`, `docs/CONTEXT.md`, `docs/DECISIONS.md`, `docs/CHECKLIST.md`, `docs/HANDOFF.md`.
  - *Criados nesta sessão:* `docs/TEMPORAL_AUDIT.md`, `docs/reports/STAGE_02_REPORT.md`, `notebooks/02_01_dataset_acquisition.ipynb`, `notebooks/02_02_dataset_audit.ipynb`, `notebooks/02_03_temporal_audit.ipynb`, `notebooks/02_04_classical_pilot.ipynb`, `notebooks/02_05_quantum_feasibility.ipynb`, `tests/test_stage02_unit.py`, `tests/test_notebooks_structure.py`, `results/stage02/{dataset,temporal,classical,quantum}/.gitkeep`.
- **9. Comandos relevantes executados:**
  - Inspeção do estado do repositório e Git (`git status -sb`, `git remote -v`).
  - Consulta à API aberta do NCBI PMC (`PMC11220865`) e leitura pontual via `HTTP Range` (`< 200 KB` em memória) dos diretórios centrais ZIP e cabeçalhos de colunas SAS.
  - Geração determinística dos notebooks e execução da suíte `python -m pytest tests/ -v` (`15 passed in 5.56s`).
  - Verificação automatizada de links Markdown e regras `.gitignore`.
- **10. Testes realizados:**
  - `tests/test_stage02_unit.py` (`10/10` aprovados): integridade de `SPEC`, taxonomia A–E e bloqueio de `servicer_*`/proxies, extração trimestral de `Loanref`, limpeza de códigos especiais Freddie Mac (`9999`, `999`, `99`), seleção de limiar OOF sem consultar validação, 8 propriedades matemáticas dos circuitos quânticos (`4q/1L`, `4q/2L`, `6q/1L`, `6q/2L`) e controles clássicos não lineares.
  - `tests/test_notebooks_structure.py` (`5/5` aprovados): JSON `nbformat=4`, sintaxe AST de todas as células, ausência de caminhos locais absolutos e credenciais, `outputs=[]` limpos e correspondência exata do `SHA-256` de `src/stage02.py`.
- **11. Resultados efetivamente obtidos:**
  - Confirmação de acesso `HTTP 206` ao `FM DataV2` v3 (`CC BY 4.0`); identificação exata de `1.468` colunas em `TRAIN/OOS/OOT` e `1.517` em `OOU` (detectando 47 variáveis `servicer_*` de vazamento pós-concessão em `OOU`); enquadramento temporal fundamentado no **Cenário B**; infraestrutura completa de código e 5 notebooks pronta para execução imediata no Colab. **Nenhum número experimental de modelo clássico ou benchmark quântico em dados reais foi produzido ainda (aguarda Colab).**
- **12. Localização dos artefatos:**
  - Código e config: `src/stage02.py`, `configs/fm12_red_v3.json`.
  - Notebooks Colab: `notebooks/02_01_dataset_acquisition.ipynb` .. `notebooks/02_05_quantum_feasibility.ipynb`.
  - Auditoria e relatórios: `docs/TEMPORAL_AUDIT.md`, `docs/reports/STAGE_02_REPORT.md`.
  - Destino dos resultados retornados do Colab: `results/stage02/{dataset,temporal,classical,quantum}/`.
- **13. Experimentos pendentes no Colab:**
  1. `notebooks/02_01_dataset_acquisition.ipynb` *(pode executar toda a sequência `02.1 → 02.5` na mesma sessão ativando `RUN_ALL_STAGE02_IN_SAME_SESSION = True` na Célula 7)*
  2. `notebooks/02_02_dataset_audit.ipynb`
  3. `notebooks/02_03_temporal_audit.ipynb`
  4. `notebooks/02_04_classical_pilot.ipynb`
  5. `notebooks/02_05_quantum_feasibility.ipynb`
- **14. Erros conhecidos:**
  - Nenhum erro conhecido no código, testes ou notebooks.
- **15. Bloqueadores:**
  - **B-01 (Execução no Colab):** Necessária intervenção do usuário para executar os notebooks em sua conta Google Colab e disponibilizar o pacote `.zip` resultante em `results/stage02/`.
  - **B-02 (Publicação Git / Open in Colab):** Sem autorização explícita para `git commit`/`git push` e sem URL de repositório remoto GitHub configurada para ativar badges `Open in Colab` clicáveis no `README.md`.
- **16. Próxima ação autorizada:**
  - Assim que o usuário depositar os resultados exportados do Colab em `results/stage02/` (ou enviar o `.zip`), o próximo agente (Codex ou Antigravity) deve: (1) inspecionar todos os manifestos, CSVs, JSONs e gráficos reais; (2) atualizar as seções empíricas e os Gates `G3`/`G4` em `docs/reports/STAGE_02_REPORT.md` e `docs/TEMPORAL_AUDIT.md`; (3) promover `02.1`–`02.6` para `Testada` / `Aguardando homologação` em `docs/CHECKLIST.md`; e (4) submeter o parecer consolidado à conversa principal (sem iniciar a Etapa 03). Caso o usuário autorize commit/push e informe o repositório remoto GitHub, publicar checkpoint e atualizar os links `Open in Colab` no `README.md` preservando `QuantumAML`.
- **17. Critérios de aceite ainda pendentes:**
  - Execução real dos 5 notebooks no Google Colab e incorporação das métricas medidas em `results/stage02/` e `docs/reports/STAGE_02_REPORT.md`.
  - Homologação formal das Etapas 01 e 02 pela conversa principal de planejamento científico.
- **18. Alterações locais não commitadas:**
  - Branch `main` sem commits (`No commits yet on main`); todos os arquivos do projeto encontram-se na árvore de trabalho local não rastreada (`??`): `.gitignore`, `AGENTS.md`, `README.md`, `configs/`, `docs/`, `notebooks/`, `results/`, `src/`, `tests/`.
