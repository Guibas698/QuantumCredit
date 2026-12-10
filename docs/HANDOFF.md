# Transferência entre agentes — QuantumCredit

A conversa principal homologou a Etapa 08 com ressalva documental em 10/12/2026. Progresso oficial **8/10**. A Etapa 09 (**QuantumCredit — Credit Risk Lab**) foi reconstruída como aplicação local independente para Windows, validada em navegador real (modo completo com inferência privada e modo público `QC_PUBLIC_ONLY=1`) e aguarda homologação pela conversa principal. [Parecer](reports/PARECER_HOMOLOGACAO_ETAPA_08.md) · [Relatório corrigido](reports/STAGE_08_REPORT.md)

## Registro atual (Google Antigravity, 10/12/2026)

- **1. Data da última atualização:** 2026-12-10 (BRT / UTC-3)
- **2. Agente responsável pela última execução:** Google Antigravity
- **3. Branch e commit de referência:** Branch `main` | Remoto `origin`: `https://github.com/Guibas698/QuantumCredit.git` | Base anterior: `2e262f3f5e9994986eb00ab76ef05bc5ac771633` | Manifesto científico preservado intacto (`c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f`). `QuantumAML` preservado intocado.
- **4. Etapa e tarefa atuais:** **Etapa 09 (`Credit Risk Lab`) reconstruída e validada localmente — `Aguardando homologação`** (progresso oficial permanece **8/10**; Etapa 10 não iniciada).
- **5. Objetivo da tarefa:** Reconstruir integralmente a camada de aplicação da Etapa 09 como software Python/Streamlit + Plotly local no Windows (execução em CPU, sem Colab obrigatório), resolver o erro de ambiente/espaço em disco, preservar integralmente os experimentos homologados da Etapa 08 e validar a interface real no navegador.
- **6. Atividades concluídas:**
  - Diagnóstico da limitação física do volume `C:` (espaço livre crítico) e criação de ambiente virtual dedicado fora do OneDrive em `C:\Users\games\.quantumcredit_venv` (`--system-site-packages`, `plotly 6.9.0`, `scikit-learn 1.6.1`, `streamlit 1.67.0`, com compactação NTFS transparente sem apagar arquivos do usuário).
  - Reconstrução modular de `app/`: `config.py`, `assets/lab.css`, `components/design.py`, `services/artifacts.py`, `services/results.py`, `services/inference.py`, `check_env.py`, `main.py` e os cinco módulos (`views/dashboard.py`, `views/risk.py`, `views/temporal.py`, `views/quantum.py`, `views/science.py`).
  - Implementação de descoberta automática e verificação criptográfica `SHA-256` do pacote privado `QuantumCredit_08_01_final_training.zip`, carregamento sob demanda por estimador (`@lru_cache`), hidratação causal exata (`erro 0.0` em `float64`) via momentos agregados verificados (`08.04`/`08.06`) e Raio-X ao vivo do pipeline (`z-scores`, PCA 6D, ângulos `θ` estáticos vs. adaptados e 11 observáveis `⟨Z⟩`/`⟨ZZ⟩`).
  - Criação de `requirements-app.txt`, atualização de `app/requirements.txt` e scripts Windows `setup.bat` e `start.bat`.
  - Validação real no navegador em `http://localhost:8501` (5 módulos, 0 exceções, simulação ao vivo em `M1`–`M4`) e `http://localhost:8502` (modo público `QC_PUBLIC_ONLY=1`).
- **7. Atividades parcialmente concluídas:** Nenhuma pendência técnica na Etapa 09; aguarda homologação da conversa principal.
- **8. Arquivos criados ou modificados:** `app/config.py`, `app/assets/lab.css`, `app/components/design.py`, `app/services/artifacts.py`, `app/services/results.py`, `app/services/inference.py`, `app/check_env.py`, `app/main.py`, `app/views/{dashboard,risk,temporal,quantum,science}.py`, `app/requirements.txt`, `requirements-app.txt`, `setup.bat`, `start.bat`, `README.md`, `docs/DECISIONS.md`, `docs/CHECKLIST.md`, `docs/CONTEXT.md`, `docs/HANDOFF.md`. *(Arquivos em `src/`, `configs/`, `results/` e `resultados_experimentos_colab/` permaneceram 100% intocados).*
- **9. Comandos relevantes executados:** `cmd /c setup.bat`, validação CLI de inferência (`simulate_contract`) e modo público, execução do servidor Streamlit (`8501` e `8502`) e inspeção automatizada no navegador.
- **10. Testes realizados:** Verificação de `stage08.verify()`, imports do ambiente virtual, execução de `setup.bat`, inferência real em `controlled_M1..M4` + `controlled_R4a/R5a/R7a`, verificação de `QC_PUBLIC_ONLY=1` e renderização real dos 5 módulos no navegador com zero exceções.
- **11. Resultados efetivamente obtidos:** Aplicação local operacional em modo completo e público, preservando integralmente os achados homologados da Etapa 08 (5/8 contrastes com superioridade em Brier + NI em AP, 0/8 superioridade em AP após Holm, 2/8 NI em ambas, `C5` inferioridade, ausência de vantagem quântica e distinção obrigatória de BSS em `RQ2`).
- **12. Localização dos artefatos:** Repositório em `C:\Users\games\OneDrive\Documentos\quantica_artigos`; pacote privado homologado `08.01` localizado em `C:\Users\games\Downloads\QuantumCredit_Etapa_08\ZIPs_completos\QuantumCredit_08_01_final_training.zip` (`SHA-256: 681c881595b305021b244e9de746fb1c293d39a5b760d2f2997653c47d55a83e`); ambiente virtual em `C:\Users\games\.quantumcredit_venv`.
- **13. Experimentos pendentes no Colab:** Nenhum. Todas as etapas científicas (01–08) estão concluídas e homologadas; a Etapa 09 é software local em CPU.
- **14. Erros conhecidos:** Espaço físico muito reduzido no volume `C:` do usuário (`~28–68 MiB` livres; cache HTTP do pip em `AppData\Local\pip\Cache` ocupa `~787 MB`, não apagado por regra de segurança — o usuário pode executar `python -m pip cache purge` se desejar liberar espaço).
- **15. Bloqueadores:** Nenhum bloqueador de software; aguarda-se apenas a homologação da Etapa 09 pela conversa principal.
- **16. Próxima ação autorizada:** Submeter o protótipo reconstruído da Etapa 09 à homologação da conversa principal (não iniciar a Etapa 10 sem autorização).
- **17. Critérios de aceite ainda pendentes:** Homologação formal da Etapa 09 pela conversa principal (`8/10 → 9/10`).
- **18. Alterações locais não commitadas:** Sincronizadas em `origin/main` após o commit da Etapa 09 (mantendo arquivos privados fora do Git conforme `.gitignore`).

## Registro anterior (Antigravity, 07/12/2026)

1. Atualização em 07/12/2026 (BRT).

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