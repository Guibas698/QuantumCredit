# QuantumCredit — Instruções Permanentes para Agentes (`AGENTS.md`)

## Operação da Etapa 08 · 08/12/2026

Preserve o manifesto científico da Etapa 08. Use `configs/stage08_operations.json` para as origens no Drive. Mantenha estimadores, checkpoints e resultados individuais privados.


Etapas 01–07 homologadas (7/10). A auditoria da conversa principal conferiu os 11 manifestos da Etapa 07, as assinaturas dos dez relatórios, as divisões e o registro integral das margens. A 07.5 foi concluída em TRAIN e homologada pela conversa principal em 07/12/2026 (13/13 ZIPs, q4_lock.json íntegro; ver docs/reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md). O manifesto da Etapa 08 (configs/stage08_manifest.json, assinatura c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f) foi auditado na revisão 828d9e6 e a execução preditiva externa dos 12 notebooks no Google Colab está expressamente autorizada pela conversa principal desde 08/12/2026 (recomenda-se USE_GOOGLE_DRIVE = True; não iniciar a Etapa 09).

Instruções obrigatórias e concisas para **OpenAI Codex**, **Google Antigravity** e demais agentes. O repositório é a fonte primária de contexto compartilhado; nunca dependa apenas do histórico da conversa.

## 1. Objetivos do Projeto
Desenvolver e avaliar de forma estritamente reproduzível os experimentos científicos do **QuantumCredit** (Machine Learning clássico, Quantum Feature Maps, circuitos quânticos, modelos híbridos e adaptação temporal), mantendo continuidade auditável entre agentes. Referência integral: [docs/DIRETRIZES.md](docs/DIRETRIZES.md).

## 2. Regras Científicas
- Registrar sementes aleatórias, versões de bibliotecas, versão dos dados, parâmetros e hash do commit em todo experimento definitivo.
- **Nunca afirmar que um notebook foi validado no Colab apenas por ter sido criado ou testado localmente.**
- Não repetir pesquisas, downloads, implementações ou testes já validados sem justificativa técnica explícita.
- Não alterar decisões anteriores silenciosamente em [docs/DECISIONS.md](docs/DECISIONS.md); registrar data, evidências e alternativas descartadas.
- Não avançar para etapa não autorizada.

## 3. Ambiente Obrigatório de Experimentação
- **Google Colab da conta do usuário (obrigatório, sem contratar serviços pagos):** aquisição/processamento de datasets, EDA em grandes volumes, treino de ML, simulação de circuitos quânticos, Quantum Feature Maps, treino de modelos híbridos, adaptação temporal, experimentos definitivos e benchmarks computacionais.
- **Ambiente local:** apenas código modular (`src/`), configurações (`configs/`), documentação (`docs/`), revisão e testes unitários leves (`tests/`). Proibido exigir downloads grandes, treinos pesados ou simulações quânticas extensas localmente.
- **Sessões e Drive:** sessões do Colab são efêmeras; usar checkpoints, retomada e exportação em `.zip` (`CSV`, `JSON`, `Parquet`, `PNG` + relatório). Persistência no Google Drive é opcional e depende de autorização explícita do usuário.

## 4. Convenções de Desenvolvimento e Notebooks
- Todo experimento relevante exige notebook em `notebooks/` seguindo [notebooks/README.md](notebooks/README.md): execução sequencial via *Executar tudo*, instalação automática de dependências, código vinculado a revisão identificável do repositório, download seletivo de dados, verificação de RAM/disco/recursos, medição de tempo/memória, sem caminhos absolutos locais e **sem credenciais embutidas**.
- Manter botões `Open in Colab` no [README.md](README.md) **apenas para notebooks realmente existentes**, atualizando links em mudanças de nome, caminho ou branch.

## 5. Documentos de Consulta Obrigatória
- [AGENTS.md](AGENTS.md): regras permanentes e protocolos operacionais.
- [docs/HANDOFF.md](docs/HANDOFF.md): estado vivo de transferência entre agentes (18 campos obrigatórios).
- [docs/CHECKLIST.md](docs/CHECKLIST.md): tarefas numeradas, critérios de aceite e estados.
- [docs/CONTEXT.md](docs/CONTEXT.md): contexto científico, hipóteses, dataset, arquitetura e plano experimental adaptado ao Colab.
- [docs/DECISIONS.md](docs/DECISIONS.md): histórico imutável de decisões científicas e técnicas.

## 6. Restrições de Git e Segurança
- **Não excluir o `QuantumAML`** (preservar integralmente qualquer repositório/artefato desse projeto).
- **Proibido executar commits, pushes, renomeações ou alterações remotas sem autorização explícita.**
- Quando autorizado, publicar checkpoints pequenos e identificáveis; verificar conflitos e modificações locais antes de sincronizar.
- **Nunca usar `git push --force` como solução automática.**
- Nunca publicar datasets brutos, credenciais ou grandes artefatos no GitHub (respeitar `.gitignore`).

## 7. Processo de Atualização do Checklist
Estados permitidos em [docs/CHECKLIST.md](docs/CHECKLIST.md): `Pendente` | `Em andamento` | `Implementada` | `Testada` | `Aguardando homologação` | `Homologada` | `Bloqueada`.
- Registrar evidência objetiva a cada mudança de estado.
- **Somente a conversa principal de planejamento científico pode homologar etapas completas.**

## 8. Protocolo de Transição entre Agentes (Um Agente por Vez)
- **Ao iniciar sessão (8 passos):** (1) ler `AGENTS.md`; (2) ler `docs/HANDOFF.md`; (3) ler `docs/CHECKLIST.md`; (4) consultar `docs/CONTEXT.md` e `docs/DECISIONS.md`; (5) verificar estado do Git; (6) identificar alterações não commitadas; (7) confirmar a tarefa autorizada; (8) continuar exatamente de onde o agente anterior parou.
- **Ao encerrar/pausar sessão (9 passos):** (1) preservar código produzido; (2) registrar resultados e limitações; (3) atualizar `docs/CHECKLIST.md`; (4) atualizar todos os campos de `docs/HANDOFF.md`; (5) informar arquivos alterados; (6) registrar testes realizados; (7) listar experimentos pendentes no Colab; (8) informar estado do Git; (9) apresentar resumo curto para a conversa principal.

O usuário dispõe de Colab pago com seleção entre modelos de GPU. A T4 de 15.360 MiB foi observada na Etapa 04. Registrar modelo, VRAM, backend e dispositivo efetivamente usados em cada sessão. Medir o benefício de CUDA para XGBoost e priorizar CPU para regressão logística. Novas compras dependem de autorização.

Da Etapa 05 em diante, organizar um notebook por modelo ou grupo experimental, com botão no README, código compartilhado em src/, checkpoint verificável e ZIP agregado por execução. Aplicar a mesma organização às futuras etapas quânticas e adaptativas. Manter orçamento comparável, seleção, calibração e avaliação separadas e registrar tentativas malsucedidas.

Para retomar a 07.5, consultar o [plano](docs/reports/STAGE_07_5_REPORT.md), a [pesquisa](docs/research/STAGE_07_5_OPTIMIZATION_RESEARCH.md) e o catálogo do README. Registrar cada ZIP recebido e suas assinaturas no checklist. A 13 gera a versão medida do relatório. As hipóteses e margens confirmatórias anteriores continuam congeladas.

A revisão de execução dos 13 notebooks da 07.5 é 0c930a3. O estado de cada entrega deve distinguir validação local em fixture, execução real no Colab e homologação da conversa principal.
