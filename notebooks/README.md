# Padrão Obrigatório de Notebooks — Google Colab (`QuantumCredit`)

Todo experimento computacionalmente relevante do **QuantumCredit** deve possuir um notebook executável neste diretório (`notebooks/`), projetado para o **Google Colab da conta do usuário** (sem contratação de serviços pagos adicionais).

---

## 1. Notebooks Existentes (Etapas 02 e 03)

1. `02_01_dataset_acquisition.ipynb` — Aquisição seletiva HTTP 206 (`FM12 Red`), verificação de integridade CRC32/SHA-256, recursos da VM e cache seletivo Parquet *(validado no Colab)*.
2. `02_02_dataset_audit.ipynb` — Auditoria completa em *chunks* das 1.468/1.517 colunas, dicionário de dados, sentinelas Freddie Mac, sobreposição de IDs e relatório de vazamentos/proxies *(validado no Colab)*.
3. `02_03_temporal_audit.ipynb` — Extração cronológica de `Loanref`, linha do tempo de concessão/maturação de 12 meses e enquadramento nos Cenários A/B/C *(validado no Colab)*.
4. `02_04_classical_pilot.ipynb` — Piloto clássico (`Dummy`, `LogisticRegression`, `XGBoost`) exclusivamente em `TRAIN` com limiares OOF sem vazamento *(validado no Colab)*.
5. `02_05_quantum_feasibility.ipynb` — Piloto de Quantum Feature Maps em PennyLane (`4` e `6` qubits, `1` e `2` camadas) e controles clássicos não lineares *(validado no Colab)*.
6. `03_protocol_validation.ipynb` — Verificação matemática da equivalência exata 1L, visibilidade de fase em `QFM_NC_2L` (`4q`, `6q`, `8q`) e benchmark real de escala em `25.000`, `50.000` e `191.072` contratos de `TRAIN` sem consultar `OOS`/`OOT`/`OOU` *(validado no Colab em `70f5e6a`)*.
7. `04_data_preparation.ipynb`, `05_01`–`05_06`, `06_01`–`06_09`, `07_01`–`07_11` e `07_5_01`–`07_5_13` — Notebooks modulares das Etapas 04, 05, 06, 07 e 07.5 *(todos executados no Google Colab e homologados até 7/10 + 07.5)*.
8. `08_01_final_training.ipynb` a `08_12_quantum_noise_sensitivity.ipynb` (12 notebooks da **Etapa 08**, sendo `08_10_consolidation.ipynb` executado por último após os outros 11) — Vinculados à revisão imutável do motor corrigido, manifesto homologado `configs/stage08_manifest.json` (`c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f`) e liberados para execução no Google Colab (`AUTHORIZED_BY_MAIN_CONVERSATION = True`, recomendando-se `USE_GOOGLE_DRIVE = True` para preservar checkpoints; pendentes de execução real no Colab).

---

## 2. Avaliação de Reutilização de Sessão no Google Colab

No Google Colab, **abrir múltiplos notebooks em abas separadas instancia máquinas virtuais efêmeras independentes**, o que faria `/content` não ser compartilhado entre abas. Para evitar downloads repetidos dos ~40,9 MiB compactados:

- **Estratégia Recomendada A (Sessão Única sem montar Google Drive):** Abrir `02_01_dataset_acquisition.ipynb` no Colab, alterar `RUN_ALL_STAGE02_IN_SAME_SESSION = True` na Célula 7 e acionar **Ambiente de execução → Executar tudo**. Todas as 5 tarefas usarão o mesmo cache `/content/quantumcredit/data/fm12_v3` e exportarão `quantumcredit_stage02_complete_results.zip`.
- **Estratégia Alternativa B (Execução em Abas Separadas com Cache em Drive Autorizado):** Alterar `USE_GOOGLE_DRIVE = True` na Célula 1 de cada notebook (somente se o usuário desejar autorizar montagem do Google Drive), persistindo o cache verificado por `SHA-256` em `/content/drive/MyDrive/QuantumCredit/cache/fm12_v3`.

---

## 3. Estrutura Sequencial Obrigatória (`Executar tudo`)

Cada notebook cumpre rigorosamente os 15 requisitos operacionais do projeto:
1. Identificação da etapa, tarefa e objetivo científico.
2. Verificação de CPU, RAM, disco livre e GPU alocada (`nvidia-smi`), registrando modelo, VRAM, backend e dispositivo efetivamente utilizado.
3. Instalação automática de dependências e obtenção de código vinculado a revisão identificável (`git clone` por branch/commit quando remoto configurado, ou módulo verificado criptograficamente por `SHA-256`).
4. Configuração determinística de sementes aleatórias (`SEED = 202602`).
5. Aquisição seletiva de dados sem credenciais embutidas e sem caminhos locais absolutos.
6. Checkpoints/cache de sessão com retomada automática e persistência opcional no Google Drive desativada por padrão.
7. Monitoramento de tempo de execução e pico de memória RSS (`psutil`).
8. Exportação padronizada (`CSV`, `JSON`, `Parquet`, `PNG`), relatório resumido `.md` e download `.zip`.
9. **Regra inegociável:** criação ou validação sintática local (`pytest`) **não** equivale a validação no Colab; o status só muda após execução real e inspeção dos artefatos retornados.
