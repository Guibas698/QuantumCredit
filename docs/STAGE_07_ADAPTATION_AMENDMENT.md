# Emenda operacional da Etapa 07 · 01/12/2026

## Escopo e variante confirmatória

A homologação da Etapa 06 levou o progresso oficial a 6/10. A busca ampliada das Etapas 05–06 permitiu L1, elastic net e L2. O M3 selecionou L1, C=0,1, sem ponderação. O protocolo v1.1 especificava regularização L2. Esta emenda registra a divergência e fixa prospectivamente duas leituras para a comparação externa. Os artefatos originais e os manifestos v1.1 e v1.2 permanecem como registros das respectivas decisões.

A variante confirmatória usa probabilidades originais para AP e Brier. A variante complementar usa uma sigmoide ajustada em TRAIN. A tabela global de sistemas usa os parâmetros escolhidos separadamente. Para atribuição à representação, a análise controlada usa C=0,1, L2, sem ponderação, alpha=0,50 para todos os braços adaptativos e o mesmo histórico. A versão estática desse contraste também usa C=0,1 e L2. O efeito fatorial é calculado nos dois desenhos. Na Etapa 07 todos os contrastes são descritivos. As famílias de inferência e as margens seguem a v1.2 em precisão integral.

## Seleção e orçamento

Em 191.072 contratos de desenvolvimento, cada família logística testa 48 configurações por alpha (0,25, 0,50 e 0,75), total de 144 por modelo. R1a testa oito configurações por alpha, total de 24. Incluem a configuração selecionada por R1s e as primeiras sete configurações distintas do mesmo sorteio congelado. O benchmark de três configurações da Etapa 05 usa a amostra natural de 25 mil para escolher CPU ou GPU disponível por mediana de tempo. A simulação analítica NumPy e os classificadores logísticos usam CPU.

A seleção conjunta na reserva de seleção (43.275 contratos) maximiza AP entre ajustes com Brier até o mínimo válido acrescido da tolerância de seleção da respectiva família na Etapa 05. Empates usam menor C, menor alpha, menor Brier e a assinatura dos parâmetros. A logística usa até 1.500 iterações. Alertas de convergência invalidam o ajuste. O XGBoost usa as árvores e os demais parâmetros previstos em cada configuração. Falhas ficam nos checkpoints. A escala amostral repete a configuração selecionada nas dez combinações de tamanho e semente do protocolo.

## Fronteira temporal e diagnósticos

O pré-processamento, o PCA, o mapa, a padronização dos observáveis e o classificador são ajustados em Q1–Q3. Para avaliar Q4, E1 e E2 recebem apenas os preditores de Q3 da amostra de desenvolvimento correspondente. Cada transformação parte de cópia do modelo original. O ramo linear preserva as colunas categóricas codificadas. E2 aplica os limites congelados de 1,5 e o piso de variância do motor. A calibração usa 14.448 contratos. A avaliação usa os mesmos 14.234 contratos reservados nas etapas anteriores.

E0, E1, E2 e as ablações por ramo usam parâmetros comuns. E3 calcula momentos contemporâneos por lote e é exportada em seção exploratória própria. As distribuições, correlações, diferenças nas características e probabilidades e a derivada angular devem ser lidas junto com AP e Brier. A estabilidade das magnitudes no ramo financeiro é avaliada pelas distribuições dos atributos e pela variação do bloco contínuo. A saturação descreve o mecanismo de codificação.

A 07.10 testa datas, maturidade, alinhamento e recalibração em uma fixture isolada. A aplicação a coortes reais futuras requer autorização da Etapa 08.
