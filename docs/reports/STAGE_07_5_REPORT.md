# Etapa complementar 07.5 · Protocolo de execução e relatório inicial

**02/12/2026 · 7/10 homologadas.** A execução científica no Colab está pendente. O registro da Etapa 07 contém 906 ajustes válidos entre 1.032 e motivou a exploração. AP de 0,047 e ROC-AUC de 0,75 ou 0,80 são referências aspiracionais. O desempenho observado será reportado inclusive quando ficar aquém delas.

## Desenho temporal e custos

A unidade é o contrato FM12 Red. Trabalhar sob prevalência natural. Na busca, ajustar em Q1 e pontuar Q2; na auditoria externa à busca, ajustar em Q1–Q2 e pontuar Q3. No último trimestre de ajuste de cada fold, reservar os buckets determinísticos 80–99 para a sigmoide. Calibrar com as probabilidades disponíveis antes da adaptação à próxima coorte. Os demais registros elegíveis ajustam imputação, one-hot, seleção, PCA, transformações e classificador. A avaliação das sementes usa Q3 completo. A análise de escala reduz apenas o treino a 50%. A janela de histórico usa covariáveis anteriores da população de ajuste. O MLP separa ainda 1/8 de seu ajuste para early stopping. A titularidade temporal dos rótulos FM12 torna este um estudo retrospectivo.

O ponto escolhido em cada braço maximiza AP original em Q2 entre os ajustes com Brier até o menor Brier válido mais a tolerância interna da logística da Etapa 05. Desempatar por Brier, log loss e ordem de tentativa. Relatar ECE de dez intervalos, inclinação e intercepto de calibração, prevalência e probabilidades médias. A sigmoide é complementar. Avaliar o escolhido no Q3, em duas sementes no treino integral e uma em meia amostra. Um estudo persistente por braço guarda tentativas válidas e falhas. O arquivo JSON contém a fronteira de Pareto por número de tentativa.

O benchmark usa 10% do treino de Q1 e Q2 completo. O tempo da segunda execução inclui leitura do cache, fit, calibração, predição e métricas. A comparação de CPU e CUDA ocorre em XGBoost, CatBoost e MLP quando existe GPU. LightGBM usa CPU na distribuição do notebook. A projeção conservadora multiplica o tempo observado por dez e usa o braço mais lento para limitar **igualmente** todos os braços do notebook a uma previsão de quatro horas de busca. Esse limite é estimativo. Custos de seleção, estabilidade e consolidação são adicionais. A triagem TPE usa até 12 tentativas iniciais e depois a informação dos pontos observados. Comparações mecanísticas usam sorteios comuns pareados ou grade curta determinística. O projeto conserva todos os casos inválidos. A logística usa até 4.000 iterações e rejeita alerta de não convergência.

| Bloco | Notebooks independentes | Limite por braço antes do benchmark |
|---|---|---:|
| 1 | 01 finanças, 02 seleção, 03 mapa e controles | 1 combinação fixa, 6 seletores e 20 circuitos, respectivamente |
| 2 | 04 logística, 05 XGBoost, 06 CatBoost, 07 LightGBM | 120, 160, 150 e 150 |
| 3 | 08 splines/GAM/EBM, 09 MLP, 10 perdas, 11 adaptação temporal | 16, 20, 16 e 24 |
| 4 | 12 ensemble usando 01–11; 13 consolidação usando 01–12 | Lista fixada, sem busca em Q4 |

Os estudos Optuna usam SQLite local e exportam um snapshot consistente após cada tentativa. Ativar o Drive para recuperar entre sessões. Usar uma sessão por notebook e manter espaço para matrizes privadas e checkpoints. A ordem entre os três primeiros blocos é de prioridade. Cada notebook de 01 a 11 inicia isoladamente. Os notebooks 12 e 13 encontram os ZIPs no Drive ou abrem o seletor de upload. Usar uma sessão com GPU disponível nas duas últimas tarefas se um classificador escolhido tiver usado CUDA.

## Interpretação das comparações

- **01 e 02.** Usar a lista congelada de concessão. Os derivados incluem amortização estimada, taxa, alavancagem, interações e ausência. A escolha entre PCA, MI, L1, árvores, PLS e seis atributos financeiros ocorre exclusivamente no ajuste. Os braços usam informação original e derivada equivalente. A AP de cada braço mede a utilidade preditiva da projeção.
- **03 e 11.** O mapa original inicia a busca quântica. O simulador usa vetores de estado em lotes de 256, expectativas Z e ZZ, quatro ou seis fios, um ou dois blocos de codificação. Exportar saturação, variância, posto efetivo, correlação, sensibilidade ao sinal e à fase. O controle produto remove CNOT e o trigonométrico mantém a dimensão. A 11 inclui E0, E1, E2, média isolada e, conforme orçamento, a exploração conjunta de alpha, limites, escala, ramo e janela. Em Q2 as janelas de um trimestre e de todo o histórico coincidem. A diferença entre janelas é informativa a partir de Q3.
- **04–10.** Os modelos compartilham entradas por fold. No bloco aditivo, inspecionar termos e importâncias do EBM e coeficientes e nós dos splines. O GAM logístico penaliza também as segundas diferenças de coeficientes dentro de cada atributo. As redes de uma a três camadas usam dropout, AdamW e parada interna. Para focal binária utiliza-se diferenciação automática. A reprodução integral de GEV com focal modificada permanece como proposta distinta.
- **12.** Escolher em Q2 um sistema clássico e um híbrido. Em Q3, ambos têm probabilidades fora do treino. Se a correlação for inferior a 0,995, usar a metade de Q3 definida por hash para estimar pesos ou metamodelo. Nas duas partes restantes exigir simultaneamente AP acima de ambos e Brier dentro da tolerância do melhor. Se dois métodos passarem, preferir a média ponderada. A ausência de complementaridade produz um ZIP com a justificativa. A divisão interna de Q3 é por contrato dentro do trimestre.
- **13.** Verificar as assinaturas usadas no ensemble. Antes de avaliar Q4, fixar as configurações, controles, critérios e entradas no q4_lock.json. Um candidato por notebook pode ser recomendado para revisão a partir de Q2 e das duas sementes integrais de Q3, com AP acima de M1 e Brier até M1 mais a tolerância. O ranking posterior de Q4 é descritivo. A avaliação adicional usa somente a reserva de 14.234 contratos da Etapa 07. A publicação das matrizes de resultados inclui M1–M4, dummy, XGBoost original e controles clássicos e não lineares reajustados nos mesmos folds. Os contrastes identificados como matched transportam o classificador e os parâmetros do braço de referência aos demais braços para isolar os fatores indicados. Sistemas otimizados separadamente respondem a uma pergunta diferente.

## Artefatos e aceite

Cada ZIP público contém somente agregados, proveniência, versões, sementes, resumo e manifesto. Resultados de busca incluem configuração, métricas por fold, custo, erros, estabilidade e fronteira. A 12 registra o diagnóstico e a decisão do ensemble. A 13 exporta tabelas CSV, figura e a versão preenchida de STAGE_07_5_REPORT.md. Arquivar os arquivos após validação dos hashes e registrar resultados negativos e custos. A Etapa 08 exige homologação e autorização específicas.

[Plano executável](../../configs/stage075_design.json) · [Pesquisa direcionada](../research/STAGE_07_5_OPTIMIZATION_RESEARCH.md)

## Validação de entrega · 05/12/2026

Motor experimental em 0c930a327b10f8c1810b516e28296dadc2ee5c80. A suíte local concluiu 119 testes, incluindo 21 da 07.5. Os 13 notebooks passaram pela validação de esquema, compilação das células e conferência da revisão. A entrada 01 exportou um ZIP verificável em uma fixture pequena. A suíte emitiu avisos de bibliotecas, incluindo a opção de exibição iprint do otimizador. Alertas de convergência dos classificadores são tratados como falhas. As métricas científicas e os custos no Colab ainda dependem dos ZIPs reais.
