# QuantumCredit — Diretrizes permanentes de execução e colaboração entre agentes

Este documento complementa o planejamento mestre do QuantumCredit e deve ser incorporado à Etapa 01.

## 1. Ambiente obrigatório de experimentação

O computador local possui limitações de hardware.

Todos os experimentos computacionalmente relevantes deverão ser executados no Google Colab:

- Aquisição e processamento dos datasets.
- Análise exploratória em grandes volumes.
- Treinamento de Machine Learning.
- Simulação de circuitos quânticos.
- Quantum Feature Maps.
- Treinamento de modelos híbridos.
- Experimentos de adaptação temporal.
- Experimentos científicos definitivos.
- Benchmarks computacionais.

O ambiente local deverá ser utilizado prioritariamente para desenvolvimento de código, documentação, revisão e testes unitários leves.

Não exigir downloads grandes, treinamentos pesados ou simulações quânticas extensas no computador local.

Priorizar o Colab gratuito. Não contratar serviços pagos.

## 2. Notebooks executáveis no Colab

Todo experimento relevante deverá possuir um notebook correspondente no diretório notebooks/.

Os notebooks deverão:

- Ser compatíveis com Google Colab.
- Instalar automaticamente as dependências necessárias.
- Registrar as versões das bibliotecas utilizadas.
- Obter o código correspondente a uma versão identificável do repositório.
- Obter seletivamente os dados necessários.
- Verificar memória, armazenamento e recursos disponíveis.
- Configurar sementes aleatórias.
- Permitir execução sequencial por meio de Executar tudo.
- Evitar caminhos absolutos do computador local.
- Utilizar checkpoints quando necessário.
- Permitir retomada de experimentos interrompidos quando os artefatos estiverem disponíveis.
- Registrar tempo e consumo de recursos.
- Exportar resultados em formatos como CSV, JSON, Parquet e PNG.
- Gerar um relatório resumido da execução.
- Permitir o download dos resultados compactados em ZIP.

As sessões do Colab são temporárias. Não assumir que os arquivos permanecerão disponíveis após o encerramento da sessão.

Quando necessário, oferecer persistência opcional dos checkpoints no Google Drive, mediante autorização do usuário.

Não armazenar credenciais diretamente nos notebooks.

Não afirmar que um notebook foi validado no Colab apenas porque foi criado ou testado localmente.

## 3. Integração GitHub e Google Colab

Adicionar ao README.md uma seção de experimentos com os respectivos botões Open in Colab.

Utilizar o padrão:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USUARIO/REPOSITORIO/blob/BRANCH/CAMINHO_NOTEBOOK.ipynb)

Substituir os valores pelo endereço efetivo do repositório.

Adicionar botões apenas para notebooks que realmente existam.

Atualizar os links sempre que houver mudanças de nome, localização ou branch.

Para experimentos definitivos, registrar o hash do commit utilizado, configurações, versão dos dados e dependências.

Não publicar datasets brutos, credenciais ou grandes artefatos desnecessários no GitHub.

## 4. Colaboração entre Codex e Antigravity

O desenvolvimento poderá alternar entre diferentes agentes:

- OpenAI Codex.
- Google Antigravity.
- Outros agentes de desenvolvimento, caso necessário.

Nenhum agente deverá depender exclusivamente da memória de sua conversa anterior.

O repositório será a fonte principal de contexto compartilhado.

Criar e manter os seguintes documentos:

### AGENTS.md

Instruções permanentes e comuns a todos os agentes.

Deverá conter:

- Objetivos do projeto.
- Regras científicas.
- Ambiente obrigatório de experimentação.
- Convenções de desenvolvimento.
- Documentos que precisam ser consultados.
- Restrições de Git.
- Processo de atualização do checklist.
- Processo de transição entre agentes.

Manter esse arquivo objetivo para reduzir o consumo de tokens.

### docs/CONTEXT.md

Contexto científico, objetivos, arquitetura, hipóteses, dataset e escopo.

### docs/CHECKLIST.md

Planejamento completo, tarefas numeradas e estado de execução.

Diferenciar:

- Pendente.
- Em andamento.
- Implementada.
- Testada.
- Aguardando homologação.
- Homologada.
- Bloqueada.

Somente a conversa principal de planejamento científico poderá homologar etapas completas.

### docs/DECISIONS.md

Decisões científicas e técnicas, justificativas, evidências e alternativas descartadas.

Não alterar decisões anteriores silenciosamente.

### docs/HANDOFF.md

Documento obrigatório de transferência de contexto entre agentes.

Deverá conter:

- Data da última atualização.
- Agente responsável pela última execução.
- Branch e commit de referência.
- Etapa e tarefa atuais.
- Objetivo da tarefa.
- Atividades concluídas.
- Atividades parcialmente concluídas.
- Arquivos criados ou modificados.
- Comandos relevantes executados.
- Testes realizados.
- Resultados efetivamente obtidos.
- Localização dos artefatos.
- Experimentos pendentes no Colab.
- Erros conhecidos.
- Bloqueadores.
- Próxima ação autorizada.
- Critérios de aceite ainda pendentes.
- Alterações locais não commitadas.

Atualizar esse arquivo ao terminar cada tarefa, antes de interromper uma atividade e sempre que houver uma transição planejada para outro agente.

## 5. Protocolo de início de sessão

Ao iniciar uma nova sessão:

1. Ler AGENTS.md.
2. Ler docs/HANDOFF.md.
3. Ler docs/CHECKLIST.md.
4. Consultar CONTEXT.md e DECISIONS.md conforme a tarefa.
5. Verificar o estado do Git.
6. Identificar alterações não commitadas.
7. Confirmar qual tarefa está autorizada.
8. Continuar de onde o agente anterior parou.

Não repetir pesquisas, downloads, implementações ou testes já validados, salvo quando houver justificativa técnica.

Não avançar automaticamente para uma etapa que não foi autorizada.

## 6. Protocolo de encerramento

Ao finalizar ou interromper uma atividade:

1. Preservar o código produzido.
2. Registrar resultados e limitações.
3. Atualizar o checklist.
4. Atualizar HANDOFF.md.
5. Informar quais arquivos foram alterados.
6. Registrar os testes realizados.
7. Informar quais experimentos precisam ser executados no Colab.
8. Informar o estado do Git.
9. Apresentar um resumo curto para a conversa principal.

Não depender de mensagens anteriores para permitir a continuidade.

## 7. Controle de versões

Não excluir o QuantumAML.

Não realizar commits, pushes, renomeações ou alterações remotas sem autorização.

Quando autorizado, publicar checkpoints pequenos e identificáveis para permitir a continuidade em outro ambiente.

Antes de sincronizar alterações, verificar conflitos e modificações locais.

Nunca utilizar git push --force como solução automática.

## 8. Aplicação imediata

Incorporar essas diretrizes à Etapa 01 atualmente em execução.

Atualizar o planejamento, a estrutura do repositório e as instruções permanentes.

Não iniciar a Etapa 02.

Ao concluir a Etapa 01, apresentar os documentos produzidos, a situação do repositório e a confirmação de que o planejamento experimental foi adaptado ao Google Colab.