# Parecer de homologação da Etapa 08 — QuantumCredit

Registro da decisão comunicada pela conversa principal em 10/12/2026.

A conversa principal auditou e homologou a Etapa 08 com ressalva documental. O progresso oficial passa a **8/10**. O encerramento abrange os 12 experimentos. A consolidação 08.10 registrou `COMPLETE` e reconciliou os hashes dos 11 pacotes de entrada.

## Ressalva sobre a RQ2

Em OOU 2019Q2–Q4, a referência do Brier Skill Score que se tornou negativo é a climatologia da própria coorte. A tabela trimestral do consolidado distingue essa referência do prior histórico de TRAIN. Por exemplo, para `controlled_M4` com probabilidades originais:

| Trimestre OOU | BSS relativo à climatologia da coorte | BSS relativo ao prior histórico de TRAIN |
|---|---:|---:|
| 2019Q2 | −0,009745 | 0,010385 |
| 2019Q3 | −0,037916 | 0,006413 |
| 2019Q4 | −0,041415 | 0,006421 |

A redação corrigida consta do [relatório científico](STAGE_08_REPORT.md) e do gerador de consolidação. O [inventário](../../resultados_experimentos_colab/etapa_08/inventario.json) registra as assinaturas dos pacotes originais, inclusive o ZIP privado de estimadores do 08.01. O arquivo histórico do 08.10 conserva a versão emitida pelo Colab.

A Etapa 09 aguarda o planejamento da conversa principal.
