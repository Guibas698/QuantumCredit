# Etapa 05 — Emenda operacional de busca em TRAIN

## Escopo e separação dos dados

A conversa principal autorizou ampliar a robustez dos baselines e publicar notebooks independentes. Este plano regula a busca exploratória interna. O manifesto v1.1 permanece verificável. O pedido informa aprovação dos ajustes estatísticos v1.2. A redação candidata e o código da correção estão documentados na [emenda estatística v1.2](STATISTICAL_AMENDMENT_V1_2.md), aguardando homologação documental. A implementação da Etapa 05 não executa inferência confirmatória nem redefine margens oficiais, famílias de hipóteses, alfa ou regras de não inferioridade.

Usar exclusivamente o FM12 Red TRAIN. O ajuste principal mantém 2016Q1–Q3 inteiros e os transformadores são ajustados exclusivamente nesses contratos. Dentro de 2016Q4, reservar antecipadamente 60% dos contratos para seleção, 20% para ajuste da sigmoide e 20% para comparação interna final. Os percentuais são aproximados. Aplicar SHA-256 a um prefixo fixo e ao identificador, módulo 100, antes de ler os desfechos. A subdivisão reduz o tamanho de validação disponível a cada finalidade e preserva a fronteira temporal. Registrar tamanhos e hashes e manter os mesmos grupos para todos os modelos. A avaliação final representa uma reserva de contratos do mesmo trimestre e não mede generalização para um trimestre posterior.

## Espaços de busca e regra de decisão

| Notebook | Busca e razão |
|---|---|
| 05.01 Dummy | Prior empírico do fold, um ajuste principal. Referência de prevalência e calibração. |
| 05.02 Logística | 48 combinações. Seis C de 0,001 a 100 cobrem quatro valores congelados e duas extremidades. L2 com lbfgs, L1 e duas misturas Elastic Net com saga. Comparar pesos naturais e balanceados. Excluir ajustes sem convergência do conjunto elegível e registrar o erro. CPU. |
| 05.03 XGBoost | Sorteio sem reposição e semente fixa em dez dimensões. Até 160 configurações. Comparar profundidade, número de árvores, taxa, amostragem de linhas/colunas, peso mínimo do nó, L1/L2, gamma e peso positivo de 1 ou 3. O fator 3 testa uma compensação moderada pelo desbalanceamento e a avaliação mantém a prevalência original. |
| 05.04 Calibração | Receber configurações já escolhidas nos três ZIPs, reajustar os modelos em Q1–Q3, ajustar uma sigmoide regularizada fracamente nos log-odds do grupo de calibração e reportar as duas variantes no grupo reservado. Para o Dummy a entrada constante só permite ajustar a taxa de base. |
| 05.05 Consolidação | Importar os quatro ZIPs, conferir hashes, revisão e divisões. Comparar os baselines já escolhidos, estabilidade e efeitos de calibração sem refazer ajustes ou escolher um vencedor na reserva. |

Em cada família, manter candidatos com Brier até o mínimo da família mais a tolerância interna. Maximizar AP entre os elegíveis e desempatar por menor C quando aplicável, menor Brier e chave estável. Para evitar circularidade, a tolerância **da busca** é 10% da melhora em Brier da referência logística fixa (L2, C=1, sem pesos) sobre o prior no grupo de seleção. Exigir também ganho em AP e valores finitos. Interromper se essa referência falhar. Ambos os ganhos ficam no manifesto. A margem confirmatória continuará sujeita ao protocolo científico aprovado. Métricas de seleção, inclusive nas curvas de escala, têm uso descritivo.

## Orçamento, GPU e retomada

Medir uma configuração inicial de logística e Dummy. Para XGBoost medir três configurações da sequência planejada no desenvolvimento principal, com os mesmos dados em CPU e na GPU disponível. Verificar o dispositivo no booster, registrar tempos incluindo transferência e escolher o dispositivo compatível com menor mediana. A meta é 100–160 configurações, com orçamento estimado de quatro horas para busca principal, até 160 tentativas. Se a mediana projetar menos de 100, usar a quantidade viável e registrar a redução. Esse orçamento é uma estimativa e exclui benchmark e sensibilidade. O número de árvores integra a busca. Early stopping exigiria outra reserva de validação e não integra esta revisão.

A conta Colab do usuário é paga e oferece seleção entre modelos de GPU. A alocação anterior comprovada foi uma Tesla T4 de 15.360 MiB; as alternativas e a disponibilidade de cada sessão serão registradas empiricamente. Os notebooks capturam modelo, VRAM, dispositivo efetivo, versões, tempo e memória RSS. RSS mede RAM do processo. A comparação de GPU emprega o backend hist/CUDA do XGBoost. [Documentação oficial](https://xgboost.readthedocs.io/en/stable/gpu/index.html)

Após seleção na escala principal, repetir apenas as configurações escolhidas nas amostras naturais de 25k/50k do TRAIN e usar as cinco sementes congeladas. O ajuste de cada amostra usa apenas os contratos de Q1–Q3 pertencentes à amostra. A avaliação usa o mesmo grupo de seleção de Q4. Registrar n efetivo. Na escala integral repetir sementes apenas para XGBoost e soluções logísticas estocásticas. Os controles futuros e os ramos quânticos devem compartilhar a grade e o orçamento de seleção dos classificadores de saída, os mesmos grupos, métricas e sementes. Declarar separadamente o tempo e grau de busca dedicado a cada família, inclusive o orçamento maior da referência XGBoost.

A pasta de checkpoints armazena registros por configuração e tentativa, com estado, hash, duração e custos. A retomada exige o mesmo contexto de código, dados, dispositivo e bibliotecas. Uma VM efêmera perde os arquivos ao encerrar a sessão. Ativar Drive opcionalmente no início preserva o cache e os checkpoints. Os ZIPs de resultados incluem apenas relatórios agregados. O roteiro de calibração e consolidação aceita upload dos ZIPs de sessões independentes.
