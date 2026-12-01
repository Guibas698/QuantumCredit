# Etapa 07 · Adaptação temporal em TRAIN

**Estado em 01/12/2026** — implementação e testes locais em pequena escala. A execução científica depende dos ZIPs produzidos no Colab. Progresso homologado do projeto **6/10**.

| Notebook | Pergunta / entrega | Avaliação |
|---|---|---|
| 07.01 | M2, adaptação dos atributos contínuos | Seleção conjunta de alpha e regularização, métricas complementares de M1 e dummy |
| 07.02 | M4, adaptação conjunta do ramo clássico e da codificação angular | Sistemas otimizados e comparação em condições iguais |
| 07.03–07.06 | R4a, R5a, R6a e R7a | RBF, polinômios, equivalente clássico de uma camada e circuito sem emaranhamento |
| 07.07 | R3a | Representação quântica isolada |
| 07.08 | R1a | Até 24 combinações, benchmark de dispositivo, referência estática na CPU |
| 07.09 | Ablação da adaptação | E0, E1, E2, adaptação por ramo e sensibilidade E3 separada |
| 07.10 | Atualização supervisionada defasada | Validação controlada de datas, ordenação e recalibração |
| 07.11 | Consolidação | Dez ZIPs, proveniência comum, métricas e contrastes orientados |

Cada notebook exporta um ZIP com manifesto SHA-256, relatório e resumo. Nos experimentos com busca, o relatório inclui parâmetros, falhas e custos por tentativa, hashes e momentos efetivos por grupo, probabilidades avaliadas em agregado e estabilidade nas amostras do protocolo. As predições individuais e os caches de características ficam privados.

A consolidação exporta métricas originais e calibradas, seis contrastes e a interação fatorial nos desenhos otimizado e controlado. Valores positivos de diferença orientada favorecem o primeiro termo para AP e Brier. A 07.11 reconcilia AP e Brier dos três baselines antes de incorporar as métricas complementares. A configuração fixa do contraste controlado e as regras completas constam na [emenda operacional](../STAGE_07_ADAPTATION_AMENDMENT.md).

**Resultados medidos no Colab** — pendentes. Para homologação, conferir os dez manifestos individuais e a consolidação, cobertura da grade, custos, estabilidade, falhas e diagnósticos. Encaminhar à conversa principal para decisão.

Validação local da revisão a2788c4 — 90 testes aprovados. Os onze notebooks passaram pela validação de estrutura e compilação das células. Um ensaio pequeno percorreu seleção de alpha, calibração, avaliação, exportação do ZIP e releitura com verificação de hashes.
