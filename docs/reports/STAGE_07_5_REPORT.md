# Etapa complementar 07.5 · Relatório final da execução em TRAIN (Homologada)

**07/12/2026 · 13/13 entregas verificadas · Etapa 07.5 oficialmente homologada · progresso oficial 7/10.** Exploração interna no FM12 Red auditada independentemente pela conversa principal ([PARECER_HOMOLOGACAO_ETAPA_07_5.md](PARECER_HOMOLOGACAO_ETAPA_07_5.md)). A reserva Q4 contém 14.234 contratos e 213 eventos. O lock assinado antes da avaliação priorizou quatro sistemas em Q2/Q3. A tabela apresenta probabilidades originais.

| Sistema | AP Q4 ↑ | Brier Q4 ↓ |
|---|---:|---:|
| M1 | 0,035491 | 0,01465825 |
| M4 | 0,036029 | 0,01465000 |
| 04/classic | 0,035746 | 0,01464158 |
| 05/original | 0,032101 | 0,01466966 |
| 06/hybrid | 0,032912 | 0,01467316 |
| 07/hybrid | 0,032456 | 0,01466872 |
| 01/selected | 0,037900 | 0,01468110 |

Entre os quatro pré-selecionados, somente 04/classic melhorou ambas as métricas frente a M1 em Q4. O maior AP descritivo, de 01/selected, veio com pior Brier e não modifica a lista congelada. A combinação de modelos não passou pelo critério de Q3. O relatório descreve comparações internas. A avaliação confirmatória prospectiva depende da homologação final.

Os 13 pacotes originais, seus hashes e o lock estão no [arquivo da etapa](../../resultados_experimentos_colab/etapa_07_5/). O SHA-256 do arquivo original do lock é `e5b2088b64e30c0157d172d2c2f8b28f692712d281c9945caba611edc2d75e08`; o SHA-256 do payload canônico é `518df27be03d453809112f3cea1334fef58cf9fa8af1bcb8f8f197a736f2922f`. O notebook 13 preservou esse registro e admitiu até uma hora por novo ajuste do M4 na consolidação. O ZIP 13 contém 418 linhas de métricas e 120 linhas de efeitos pareados.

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

Motor experimental em 0c930a327b10f8c1810b516e28296dadc2ee5c80. A suíte local concluiu 119 testes, incluindo 21 da 07.5. Os 13 notebooks passaram pela validação de esquema, compilação das células e conferência da revisão. A entrada 01 exportou um ZIP verificável em uma fixture pequena. A suíte emitiu avisos de bibliotecas, incluindo a opção de exibição iprint do otimizador. Alertas de convergência dos classificadores são tratados como falhas. As seções seguintes incorporam os resultados dos ZIPs reais.

## 07.5.01 · Engenharia de características financeiras

Três configurações completas em Q2 e nove avaliações de estabilidade em Q3. AP original em Q2: atributos originais 0,029528; com derivados 0,030084. Em Q3, treino integral e semente principal: originais 0,028208, com derivados 0,028019 e projeção selecionada 0,021386. Tempo registrado de 37,36 s.

## 07.5.02 · Seleção supervisionada

25 de 30 configurações válidas em Q2. Todas as 15 avaliações de estabilidade concluídas. Em Q3, no treino integral com a semente principal, o controle sem emaranhamento com PLS obteve AP de 0,028090, o híbrido com PLS obteve 0,027432 e o quântico isolado com informação mútua obteve 0,016659. Comparação descritiva.

## 07.5.03 · Otimização do mapa quântico

60/60 tentativas válidas em Q2 e 9/9 avaliações de estabilidade completas. Na avaliação de Q3 com treino integral e semente principal, AP e Brier originais foram 0,028201 e 0,01046589 para o controle trigonométrico, 0,027987 e 0,01047039 para o híbrido e 0,027313 e 0,01047011 para o controle sem emaranhamento. Cada braço utilizou a própria configuração escolhida em Q2.

## 07.5.04 · Ajuste fino da regressão logística

33 de 99 tentativas válidas em Q2, com 22 falhas de convergência por braço. As nove avaliações de estabilidade concluíram. Os três braços selecionaram L2, C=4,9069683571857405, alpha=0,75, peso=1 e tolerância 0,00003. Em Q3 com treino integral, AP e Brier originais foram 0,02820223 e 0,01046426 no clássico, 0,02808881 e 0,01046541 no híbrido e 0,02859997 e 0,01046010 no controle trigonométrico.

## 07.5.05 · XGBoost

640/640 tentativas válidas em Q2, 160 por variante, e 12/12 avaliações de estabilidade em Q3. Em treino integral com a semente principal, AP, ROC-AUC e Brier originais foram 0,030424 / 0,72227 / 0,01045679 com atributos derivados, 0,029834 / 0,71706 / 0,01046671 no híbrido, 0,029763 / 0,72042 / 0,01045816 no trigonométrico e 0,029515 / 0,72180 / 0,01045581 com atributos originais. A variante derivada liderou em AP nas três avaliações. Cada variante usou seus próprios hiperparâmetros selecionados em Q2.

## 07.5.06 · CatBoost

300/300 tentativas válidas em Q2 (150 por variante em CPU) e 6/6 avaliações de estabilidade completas. AP das configurações selecionadas em Q2: 0,031674 no clássico e 0,033954 no híbrido. Em Q3, treino integral e semente principal, AP / ROC-AUC / Brier originais foram 0,029637 / 0,721042 / 0,01045835 no clássico e 0,028763 / 0,713794 / 0,01046122 no híbrido. Com a segunda semente integral, o híbrido obteve AP de 0,029853, acima dos 0,029171 do clássico. A ordem por AP variou entre sementes.

## 07.5.07 · LightGBM

300/300 tentativas válidas em Q2, 150 por variante em CPU, e 6/6 avaliações de estabilidade completas. AP em Q2 de 0,029915 no clássico e 0,031946 no híbrido. Em Q3, o clássico teve maior AP nas duas sementes de treino integral (0,030351 e 0,030199 contra 0,030085 e 0,030129). Com meia amostra o híbrido ficou ligeiramente à frente (0,029044 contra 0,028968). Brier original em Q3 com treino integral e semente principal: 0,01045939 no clássico e 0,01045916 no híbrido.

## 07.5.08 · Modelos interpretáveis

64/64 tentativas válidas em Q2 e 12/12 avaliações de estabilidade em Q3. AP original por variante (treino integral nas sementes 202603 e 202613, seguido de meia amostra na semente 202603): ebm 0,027912 / 0,028280 / 0,026707; ebm_pair 0,028495 / 0,028265 / 0,027561; gam 0,029079 / 0,029079 / 0,029150; spline 0,029322 / 0,029322 / 0,029361.

## 07.5.09 · MLP

| Variante | Tentativas válidas / total | AP Q3, primeira semente integral | Brier Q3 |
|---|---:|---:|---:|
| classic | 15/20 | 0.026730 | 0.01046636 |
| hybrid | 19/20 | 0.026568 | 0.01047596 |

## 07.5.10 · Perdas para eventos raros

| Variante | Tentativas válidas / total | AP Q3, primeira semente integral | Brier Q3 |
|---|---:|---:|---:|
| bce | 12/16 | 0.026730 | 0.01046636 |
| focal | 12/16 | 0.027264 | 0.01068061 |
| weighted | 12/16 | 0.027032 | 0.01046883 |

## 07.5.11 · Adaptação temporal

96/96 tentativas válidas em Q2 (24 por variante) e 12/12 avaliações em Q3. AP original por variante (treino integral nas sementes 202603 e 202613, seguido de meia amostra na semente 202603): classic 0,028019 / 0,028019 / 0,027931; hybrid 0,028019 / 0,028019 / 0,027752; product 0,027902 / 0,027902 / 0,027744; trig 0,028069 / 0,028069 / 0,027826.

## 07.5.12 · Ensemble e stacking

Execução completa em TRAIN com as 11 assinaturas de entrada conferidas. O MLP clássico (09) e o CatBoost híbrido (06) tiveram correlação de 0,869681 nas probabilidades em Q3. Tanto a combinação ponderada quanto o stacking falharam na regra de aceitação conjunta nas duas subdivisões de avaliação. Nenhum ensemble foi selecionado para Q4.

## 07.5.13 · Consolidação medida

Estado: complete. Exploração em TRAIN.

Maior AP descritiva em Q4: 01/selected, AP 0.037900, Brier 0.01468110.

Para a Etapa 08, apresentar a lista previamente fixada e as divergências entre Q2, Q3 e Q4 à conversa principal. A família confirmatória original segue o protocolo congelado.

### Referências e candidatos fixados

              model       AP  roc_auc    Brier  log_loss
              Dummy 0.014964 0.500000 0.014761  0.078604
                 M1 0.035491 0.714881 0.014658  0.075005
                R1s 0.032199 0.708739 0.014672  0.075267
                 M2 0.035552 0.714899 0.014652  0.074718
                 M4 0.036029 0.716361 0.014650  0.074734
                R4a 0.035023 0.712095 0.014658  0.074814
                R5a 0.035061 0.712556 0.014652  0.074762
                R6a 0.035339 0.712703 0.014652  0.074803
                R7a 0.035844 0.713857 0.014647  0.074687
                 M3 0.035688 0.715940 0.014657  0.074967
                R4s 0.034571 0.711353 0.014668  0.075163
                R5s 0.034898 0.712470 0.014658  0.075018
                R6s 0.034996 0.711890 0.014659  0.075116
                R7s 0.035735 0.713568 0.014655  0.074988
         01/derived 0.035115 0.712552 0.014659  0.075071
        01/original 0.035467 0.714522 0.014658  0.074997
        01/selected 0.037900 0.672687 0.014681  0.076415
          02/hybrid 0.035605 0.712036 0.014657  0.075064
        02/isolated 0.021103 0.546649 0.014754  0.078604
         02/product 0.034326 0.709279 0.014667  0.075248
        02/selected 0.034503 0.711246 0.014664  0.075154
            02/trig 0.034704 0.714184 0.014662  0.075083
          03/hybrid 0.034175 0.709767 0.014665  0.075159
         03/product 0.035089 0.705232 0.014659  0.075262
            03/trig 0.036625 0.710803 0.014645  0.074961
         04/classic 0.035746 0.714037 0.014642  0.074554
          04/hybrid 0.035838 0.714565 0.014640  0.074545
            04/trig 0.036417 0.715801 0.014634  0.074402
         05/derived 0.031809 0.704763 0.014674  0.075323
          05/hybrid 0.031107 0.701366 0.014682  0.075507
        05/original 0.032101 0.708530 0.014670  0.075219
            05/trig 0.031684 0.703403 0.014676  0.075394
         06/classic 0.032049 0.706371 0.014684  0.075394
          06/hybrid 0.032912 0.708253 0.014673  0.075283
         07/classic 0.031849 0.705313 0.014672  0.075298
          07/hybrid 0.032456 0.709020 0.014669  0.075183
             08/ebm 0.033297 0.710217 0.014662  0.075197
        08/ebm_pair 0.033400 0.710213 0.014662  0.075204
             08/gam 0.032681 0.711692 0.014670  0.075289
          08/spline 0.032736 0.711709 0.014667  0.075209
         09/classic 0.034820 0.712407 0.014654  0.075301
          09/hybrid 0.032314 0.704053 0.014651  0.074817
             10/bce 0.034820 0.712407 0.014654  0.075301
           10/focal 0.032853 0.700154 0.014668  0.075063
        10/weighted 0.033084 0.710711 0.014647  0.074419
         11/classic 0.035115 0.712552 0.014659  0.075071
          11/hybrid 0.035264 0.711776 0.014656  0.075049
         11/product 0.035437 0.713398 0.014653  0.074907
            11/trig 0.036564 0.710670 0.014645  0.074966
 matched/01/derived 0.035115 0.712552 0.014659  0.075071
matched/01/original 0.035467 0.714522 0.014658  0.074997
matched/01/selected 0.037900 0.672687 0.014681  0.076415
  matched/02/hybrid 0.035605 0.712036 0.014657  0.075064
matched/02/isolated 0.017600 0.558974 0.014757  0.078506
 matched/02/product 0.034326 0.709279 0.014667  0.075248
matched/02/selected 0.034503 0.711246 0.014664  0.075154
    matched/02/trig 0.035027 0.712725 0.014654  0.075013
  matched/03/hybrid 0.034175 0.709767 0.014665  0.075159
 matched/03/product 0.035087 0.711927 0.014659  0.075073
    matched/03/trig 0.037107 0.713202 0.014642  0.074862
 matched/04/classic 0.035746 0.714037 0.014642  0.074554
  matched/04/hybrid 0.035838 0.714565 0.014640  0.074545
    matched/04/trig 0.036417 0.715801 0.014634  0.074402
 matched/05/derived 0.032610 0.708867 0.014668  0.075180
  matched/05/hybrid 0.033381 0.709570 0.014663  0.075113
matched/05/original 0.032101 0.708530 0.014670  0.075219
    matched/05/trig 0.032814 0.706830 0.014668  0.075268
 matched/06/classic 0.032049 0.706371 0.014684  0.075394
  matched/06/hybrid 0.031721 0.702703 0.014683  0.075500
 matched/07/classic 0.031849 0.705313 0.014672  0.075298
  matched/07/hybrid 0.032053 0.706771 0.014673  0.075279
 matched/09/classic 0.034820 0.712407 0.014654  0.075301
  matched/09/hybrid 0.033097 0.704514 0.014673  0.076075
     matched/10/bce 0.034820 0.712407 0.014654  0.075301
   matched/10/focal 0.031128 0.692217 0.014744  0.076170
matched/10/weighted 0.031606 0.694480 0.014673  0.076368
 matched/11/classic 0.035115 0.712552 0.014659  0.075071
  matched/11/hybrid 0.035250 0.712244 0.014659  0.075128
 matched/11/product 0.035500 0.709566 0.014659  0.075141
    matched/11/trig 0.035825 0.712712 0.014646  0.074882

As diferenças com o mesmo classificador e parâmetros estão em efeitos_pareados.csv. Valores positivos favorecem o candidato. Comparar direção e tamanho em Q3 e Q4. As escolhas usaram AP e Brier em Q2.

Prioridade para revisão da família exploratória da Etapa 08 segundo a regra fixada em Q2/Q3: 04/classic, 05/original, 06/hybrid, 07/hybrid

## Homologação independente e ressalvas operacionais (07/12/2026)

Conforme auditado em [PARECER_HOMOLOGACAO_ETAPA_07_5.md](PARECER_HOMOLOGACAO_ETAPA_07_5.md):

- **Integridade e reprodução:** `13/13` ZIPs íntegros, `30/30` hashes internos conferidos, `12/12` assinaturas dos relatórios de origem na consolidação (`11/11` no ensemble) e `q4_lock.json` (`e5b2088b64e30c0157d172d2c2f8b28f692712d281c9945caba611edc2d75e08`, payload `518df27be03d453809112f3cea1334fef58cf9fa8af1bcb8f8f197a736f2922f`) idêntico ao registro da consolidação.
- **Contabilidade global da busca:** **`1.680` tentativas** totais (`1.591` válidas e `89` inválidas: `71` avisos de não convergência — `5` em `07.5.02` e `66` em `07.5.04` — e `18` falhas por valores não finitos/`float32` — `6` em `07.5.09` e `12` em `07.5.10`), `35/35` escolhas por braço e `35/35` fronteiras de Pareto recalculadas com exatidão sob a tolerância exploratória de Brier (`0.000009967484125284615`), `105/105` avaliações de estabilidade concluídas e `11/11` decisões de *shortlist* reproduzidas.
- **Candidatos exploratórios aprovados (separados da família confirmatória):** `04/classic`, `05/original`, `06/hybrid` e `07/hybrid`, acompanhados de seus controles correspondentes com os parâmetros exatos do `q4_lock.json` (`ensemble = null`, metas aspiracionais não atingidas, vedada seleção pós-Q4).
- **Ressalvas registradas para a Etapa 08:**
  1. `m4_solver_budget` na consolidação `07.5.13`: o notebook de consolidação admitiu até `2147483647` iterações com teto operacional de `1,0 h` por novo ajuste pendente de `M4` (`l1_ratio = 0,25`, solver `saga`), reaproveitando checkpoints completos e mantendo `ConvergenceWarning` como erro. Na Etapa 08, a família confirmatória principal (`controlled_`, com regularização `L2`, `l1_ratio = 0`, solver `lbfgs`, `C = 0,1`, `max_iter = 1500` e rejeição estrita de não convergência) aplica **tratamento 100% idêntico e simétrico** a todos os braços; nos sistemas otimizados individualmente (`optimized`), conserva-se o estimador histórico sem alterar hiperparâmetros, registrando explicitamente solver, número de iterações efetivas e tempo de convergência de cada ajuste.
  2. Os tempos globais reportados nos ZIPs da `07.5` podem refletir retomadas entre sessões e não devem ser somados ingenuamente como custo total das tentativas individuais.
  3. Os resultados de `Q4` são agregados e descritivos dentro de `TRAIN`, não substituindo a avaliação prospectiva externa da Etapa 08.
