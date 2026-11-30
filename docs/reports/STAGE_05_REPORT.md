# Etapa 05 — Baselines clássicos e fechamento para homologação

A conversa principal aprovou a redação da emenda estatística v1.2. Os cinco notebooks de baselines foram executados no Colab. As margens foram arquivadas e conferidas. O pacote está pronto para homologação pela conversa principal. Progresso oficial 4/10.

## Evidências incorporadas

O [inventário dos cinco ZIPs](../../configs/stage05_closure_inputs.json) registra caminho, SHA-256, revisão e hashes de ordem das divisões. Os manifestos internos identificam os membros de cada ZIP. A calibração identifica os três relatórios de origem, e a consolidação identifica os quatro anteriores. Todos usam o motor `41039347a65d72fc749751fa4b2c2c2be7d0ed6e`. A seleção reproduzida a partir das tentativas válidas coincide com a configuração usada na calibração.

## Divisões operacionais

Ajuste em 191.072 contratos TRAIN 2016Q1–Q3. Em Q4, o hash do Loanref com prefixo fixo atribui aproximadamente 60% à seleção (43.275), 20% ao ajuste da sigmoide (14.448) e 20% à avaliação interna (14.234). Essa subdivisão foi uma alteração operacional do desenho original de validação sobre Q4. A função de partição, as sementes e os hashes de ordem passam a ser critérios de compatibilidade para todas as representações futuras. Uma divergência de identidade, ordem ou tamanho interrompe a comparação.

## Avaliação interna reservada

| Baseline | AP original e calibrada | Brier original | Brier calibrado |
|---|---:|---:|---:|
| Dummy | 0,014964 | 0,014761 | 0,014741 |
| Logística | 0,035183 | 0,014658 | 0,014628 |
| XGBoost | 0,032354 | 0,014672 | 0,014639 |

A reserva contém 213 positivos. A logística selecionada usou L2, C=1, sem pesos de classe. No XGBoost foram selecionadas 150 árvores de profundidade 2, taxa 0,1 e peso positivo 1. O ZIP registra todos os dez hiperparâmetros. A NVIDIA L4 foi aproximadamente 2,7 vezes mais rápida que a CPU no pequeno benchmark da busca. A consolidação reconciliou 205 configurações válidas e 37 registros para escala e estabilidade. Estes resultados descrevem TRAIN. [Relatório produzido no Colab](../../results/stage05/05_05_consolidation/resumo.md)

## Quatro tentativas inválidas de regressão logística

Todos os casos abaixo usaram SAGA, semente 202603, nenhuma ponderação de classe e limite de 1.500 iterações. O estimador emitiu ConvergenceWarning ao atingir esse limite. O procedimento pré-especificado registrou erro e excluiu essas tentativas da seleção. As outras 44 combinações da grade convergiram.

| C | l1_ratio | Penalidade |
|---:|---:|---|
| 0,1 | 0,75 | Elastic Net |
| 1 | 0,25 | Elastic Net |
| 1 | 0,75 | Elastic Net |
| 1 | 1 | L1 |

## Margens confirmatórias

O fechamento usa exclusivamente as probabilidades originais de M1 e R0 pré-fixados. O ajuste usa Q1–Q3. As predições dos três grupos de Q4 são recompostas por Loanref na ordem dos 71.957 contratos auditados. O notebook confere, adicionalmente, AP e Brier de seleção e avaliação contra os relatórios existentes. As margens operacionais são 10% dos ganhos de M1 sobre R0, na direção de melhora de cada métrica, com sensibilidades descritivas de 5% e 15%. A tolerância expressa uma fração do ganho interno de discriminação ou acurácia probabilística. Uma interpretação econômica precisaria de custos de decisão.

O Colab produziu o registro em 30/11/2026 às 22h38 UTC. As chaves e a ordem dos 71.957 contratos coincidiram com a auditoria. As diferenças de AP e Brier na reprodução dos grupos de seleção e avaliação foram zero para os dois modelos.

| Métrica em TRAIN Q4 integral | M1 | R0 | Margem primária (10%) | Sensibilidade 5% | Sensibilidade 15% |
|---|---:|---:|---:|---:|---:|
| AP | 0,0360491921 | 0,0144113846 | 0,002163780754 | 0,001081890377 | 0,003245671130 |
| Brier | 0,0141111388 | 0,0142194598 | 0,000010832102 | 0,000005416051 | 0,000016248153 |

A conferência reproduziu os cálculos com precisão integral a partir das quatro métricas registradas. SHA-256 do ZIP: `0c01903d7d893a94af6ec89816fc32082ce508bddbc4d501ef6c05a55df386ef`. [Registro de margens](../../results/stage05/05_06_confirmatory_margins/margin_record.json).

## Continuidade

Etapa 05 submetida para homologação. A infraestrutura estática da Etapa 06 usa as mesmas divisões verificadas e armazena seus resultados em diretório separado.
