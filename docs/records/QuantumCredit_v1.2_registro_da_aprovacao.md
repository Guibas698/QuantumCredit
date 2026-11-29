# QuantumCredit — Emenda estatística v1.2

**Natureza deste documento:** registro textual da decisão metodológica e da instrução de implementação aprovadas na conversa de planejamento. Não é a versão final da emenda implementada ou homologada.

**Referência:** homologação da Etapa 04 e autorização da tarefa 05.1, em 29/11/2026.

## 1. Registro da decisão — transcrição

O próprio Codex identificou uma questão estatística relevante: a correção de Holm-Bonferroni está sendo aplicada aos testes de superioridade, mas não integralmente às decisões de não inferioridade.

Minha decisão é aceitar a correção sugerida por ele:

| Família de testes | Nível de significância familiar |
|---|---:|
| Superioridade | 2,5% |
| Não inferioridade | 2,5% |
| Limite global | 5% |

Isso torna nossos critérios confirmatórios mais conservadores e pode dificultar a demonstração de ganhos, mas reduz o risco de conclusões falso-positivas.

Vamos registrar essa alteração em uma emenda v1.2 do protocolo, preservando a versão anterior. As margens de não inferioridade também deverão ser calculadas exclusivamente com dados internos de desenvolvimento e justificadas antes da avaliação externa.

Não precisamos de uma etapa separada para isso. Vamos resolver junto com a Etapa 05.

## 2. Tarefa 05.1 — transcrição da instrução autorizada

A conversa principal aprovou a correção inferencial proposta no relatório da Etapa 04.

Implementar:

- Família de superioridade com alfa familiar 0,025.
- Família de não inferioridade com alfa familiar 0,025.
- Correção de Holm dentro de cada família.
- Testes de não inferioridade orientados pela fronteira de margem negativa.
- Rejeição explícita de margens e entradas não finitas.
- Testes automatizados das novas regras.
- Tratamento de resultados conflitantes e inconclusivos.

Testes de equivalência TOST, caso utilizados, deverão ser exploratórios ou possuir controle de multiplicidade explicitamente previsto.

Manter a fração de 10% do ganho interno de M1 sobre R0 como margem operacional preliminar, desde que positiva, finita e justificável. Não apresentar essa margem como tolerância bancária comprovada.

Registrar análises de sensibilidade às margens sem selecionar a mais favorável após observar os testes externos.

Preservar o protocolo v1.1 e seu manifesto. Criar emenda versionada v1.2 com novo manifesto e justificativa.

Não consultar métricas preditivas externas.

## 3. Estado documental na conferência atual

A decisão metodológica foi aprovada na conversa. A redação final, o código correspondente, os testes e o manifesto da v1.2 ainda precisam ser apresentados para homologação. Não confundir esta transcrição com um protocolo v1.2 congelado.

Fontes no repositório:

- [Proposta da Etapa 04](https://github.com/Guibas698/QuantumCredit/blob/main/docs/reports/STAGE_04_REPORT.md)
- [Protocolo experimental v1.1](https://github.com/Guibas698/QuantumCredit/blob/main/docs/EXPERIMENTAL_PROTOCOL.md)
- [Manifesto do congelamento v1.1](https://github.com/Guibas698/QuantumCredit/blob/main/configs/stage03_protocol_freeze_manifest.json)

A ampliação posterior das buscas de hiperparâmetros é uma decisão distinta e não integra a transcrição da aprovação estatística acima.
