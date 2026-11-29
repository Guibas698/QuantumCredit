# QuantumCredit — Emenda estatística v1.2 · Tarefa 05.1

**Situação em 29/11/2026.** A conversa principal aprovou a correção metodológica e homologou a Etapa 04. O texto, a implementação e o manifesto deste pacote são submetidos à homologação documental da conversa principal. O progresso oficial é 4/10. A transcrição recebida está preservada no [registro da aprovação](records/QuantumCredit_v1.2_registro_da_aprovacao.md).

## Alcance

A emenda substitui as decisões confirmatórias das seções 11–12 da v1.1 quanto à multiplicidade e à não inferioridade. Mantêm-se os oito contrastes C1–C8, incluindo a interação C5, as duas métricas, seus sinais, a coorte OOT 2018Q2–Q4, as comparações pareadas por contrato e a semente 202699. As famílias secundárias da v1.1 continuam com seu papel original. A busca ampliada de hiperparâmetros tem [plano próprio](STAGE_05_SEARCH_AMENDMENT.md). A execução dos notebooks de baselines é exclusivamente interna a TRAIN.

## Duas famílias confirmatórias

Para cada contraste e métrica, T é a estimativa na orientação de melhora. AP maior e Brier menor favorecem o modelo candidato. Usar as mesmas 2.000 réplicas de bootstrap pareado para todos os modelos, com reamostragem dentro de trimestre × DFlag. Seja Eᵦ = T*ᵦ − T.

| Família | Hipótese nula | P-valor bruto | Ajuste |
|---|---|---|---|
| Superioridade / diferença bilateral | θ = 0 | (1 + número de réplicas com abs(Eᵦ) ≥ abs(T)) / 2.001 | Holm sobre 16 testes, α familiar 0,025. O sinal da estimativa determina melhora ou piora. |
| Não inferioridade | θ ≤ −δ | (1 + número de réplicas com Eᵦ ≥ T + δ) / 2.001 | Holm sobre 16 testes, α familiar 0,025. A cauda superior é calculada na fronteira −δ. |

Aplicar Holm sobre cada família completa. O limite global nominal de erro familiar é 0,05 pela soma dos níveis, inclusive com famílias dependentes, sob a validade dos p-valores de cada teste. O bootstrap é aproximado. Com 2.000 réplicas, o menor p bruto possível é 1/2.001; o primeiro limiar de Holm em cada família é 0,025/16. ICs percentílicos de 95% acompanham o tamanho de efeito como descrição.

## Margens operacionais

Fixar previamente M1 e R0 e registrar a revisão que gerou suas probabilidades. Ajustá-los em TRAIN 2016Q1–Q3 e obter probabilidades alinhadas para o TRAIN 2016Q4 completo. A rotina confere a identidade e ordem dos contratos por hash. A margem principal de AP é 0,10 × (AP_M1 − AP_R0). Para Brier é 0,10 × (Brier_R0 − Brier_M1). Ambas devem ser finitas e estritamente positivas. Rejeitar entradas ausentes ou não finitas, probabilidades fora de [0,1], classes inválidas e desalinhamentos. Se um ganho falhar, interromper e devolver a decisão à conversa principal.

A escala de 10% expressa uma perda operacional preliminar de até um décimo do ganho observado sobre o prior. Sua interpretação bancária exigiria evidência de custo de decisão ou utilidade que o FM12 Red não oferece. Antes de consultar resultados externos, arquivar as quatro métricas internas, a identificação dos ajustes e contratos, a justificativa da perda tolerável, as duas margens e o hash do registro. A rotina confirmatória exige um registro compatível e recalcula os limites a partir dos ganhos declarados. A origem do treino de M1/R0 e a data do arquivamento requerem rastreabilidade operacional. A tolerância de seleção usada nos notebooks 05.02 e 05.03 não substitui esse registro confirmatório.

Para homologação, propõem-se sensibilidades descritivas em 5% e 15% do ganho interno, além da fração principal de 10%. Executar e reportar ambas com as mesmas réplicas. Somente a fração principal entra na declaração confirmatória. Eventuais análises TOST são exploratórias. Equivalência exige testar ambas as fronteiras; ausência de significância não sustenta equivalência.

## Decisão conjunta por contraste

- Superioridade nas duas métricas indica sucesso.
- Superioridade em uma métrica e não inferioridade ajustada na outra indicam sucesso, salvo piora significativa nesta última.
- Melhora e piora bilaterais significativas em métricas diferentes configuram conflito, mesmo quando a piora cabe dentro da margem.
- Superioridade isolada sem não inferioridade na outra métrica é registrada como evidência parcial, sem sucesso conjunto.
- Piora significativa sem melhora na outra métrica caracteriza inferioridade. Apenas não inferioridade em ambas é registrada separadamente. As demais combinações são inconclusivas.

## Rastreabilidade

A implementação está em src/inference_v1_2.py. O manifesto configs/statistical_amendment_v1_2_manifest.json registra os SHA-256 do registro recebido, desta redação, da configuração, do código, dos testes e do manifesto anterior. As verificações locais usam dados artificiais. Não foram consultadas métricas preditivas externas, e as margens definitivas do FM12 continuam pendentes. Este registro é um congelamento interno de um pacote candidato à homologação.
