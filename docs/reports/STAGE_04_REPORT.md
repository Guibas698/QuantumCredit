# QuantumCredit — Etapa 04 · Preparação dos dados

Em 29/11/2026 a conversa principal confirmou a homologação da Etapa 03. O progresso oficial é **3/10**. A preparação está implementada. A execução integral no Colab foi conferida. A etapa aguarda homologação científica.

## O que foi verificado

| Evidência | Resultado | Alcance |
|---|---|---|
| Manifesto do protocolo | Os seis artefatos coincidem em tamanho e SHA-256 | Arquivos locais do congelamento v1.1 |
| Suíte local | 15 casos da Etapa 04 e 34 casos anteriores aprovados | Dados pequenos de teste, sem avaliação preditiva |
| Cache | Reutilização, reconstrução de Parquet privado corrompido e rejeição de origem adulterada | Teste unitário com origem simulada |
| Separação | Rejeição de IDs em comum, y reordenado, colunas proibidas, ajuste externo e uso de Q4 no ajuste de validação | Fronteiras da API e dos artefatos |
| Representações | Mesmo histórico e mesmos ângulos nos cinco ramos híbridos com parâmetros iguais, 11 saídas adicionais em 6 qubits | Teste numérico por NumPy, categorias inéditas e variância quase nula |
| Colab / FM12 v3 integral | 1.473.200 contratos, 16 coortes, 15 testes aprovados | 427,99 s de preparação em CPU, pico RSS de 1.121,24 MiB, T4 alocada |

## Dados e divisões

A entrada é o FM12 Red, Mendeley v3 (DOI 10.17632/bzr2rxttvz.3). A aquisição reaproveita os membros SAS por HTTP Range e verifica seus SHA-256 contra os medidos na Etapa 02. O congelamento inclui o índice de membros dos ZIPs. A verificação vale para os membros efetivamente lidos. A projeção Parquet é associada ao membro SAS e conferida antes do reúso.

Os 28 atributos de origem geram nove numéricos e seis categóricos. O pipeline conserva a ordem dos contratos, trata sentinelas, reconstrói categorias e guarda identificador, trimestre e DFlag fora de X. Os arquivos privados de desfechos ficam em diretório próprio. O processo de preparação lê os rótulos para validar o domínio e gravá-los. Os ajustes leem apenas TRAIN. A interface separada de atualização tardia admite exclusivamente OOT 2018Q1 para OOU 2019Q3–Q4 a partir de 01/07/2019. Essa separação é lógica no código, dentro da mesma conta Colab.

| Uso | Coorte esperada pela auditoria anterior | Operação de preparação |
|---|---|---|
| Desenvolvimento / validação | TRAIN 2016Q1–Q3 / 2016Q4, 191.072 / 71.957 | Ajustar o transformador no desenvolvimento e verificar o esquema efetivo em Q4 |
| Ajuste final futuro | TRAIN integral, 263.029 | Preparar a partição comum e amostras naturais de 25k e 50k com cada uma das cinco sementes congeladas |
| Retrospectivo | OOS 2016, 263.513 | Usar a referência do ajuste em TRAIN |
| Sensibilidade | OOT 2018Q1, 99.054 | Histórico especial de TRAIN 2016Q4 |
| Confirmatório | OOT 2018Q2–Q4, 321.083 | Histórico de covariáveis do trimestre anterior |
| Complementar | OOU 2019, 526.521 | Histórico de OOT 2018Q4 para o primeiro trimestre e de OOU t−1 nos demais |

A seleção aleatória simples ignora y e restaura a ordem de origem. As prevalências observadas podem variar entre amostras. O manifesto público contém contagens e hashes ordenados. A lista de contratos de cada amostra fica no cache privado. As contagens da tabela vêm da Etapa 02. A Etapa 04 exige concordância com as 16 coortes originais.

O construtor fatorial congelado ajusta imputação, OneHot, escala, PCA, codificação angular e padronização posterior no fold autorizado, conforme o ramo. A transformação mede a dimensão obtida no fold. Cada adaptação parte de uma cópia do ajuste original e recebe o mesmo trimestre elegível. A ausência de um trimestre obrigatório interrompe a operação. OOS usa a referência de TRAIN. E3 transdutivo fica fora da API causal.

## Verificação metodológica prévia à avaliação externa

1. **Multiplicidade.** A função congelada aplica Holm às 16 hipóteses de superioridade, mas usa o limite inferior de IC95% marginal para não inferioridade. O sucesso pode depender desta segunda decisão. Falta demonstração de controle familiar para o conjunto de alegações. Proposta para uma emenda versionada, sujeita à aprovação científica: reservar 0,025 de alfa familiar para os 16 testes bilaterais de superioridade e 0,025 para os 16 testes unilaterais de não inferioridade, com Holm em cada família. Gerar os p-valores de não inferioridade na fronteira −δ com a orientação de melhora de cada métrica e reamostragem pareada. A soma dos níveis limita o erro familiar global a 0,05. Documentar o efeito na potência e submeter a regra antes de abrir métricas externas.
2. **Margens.** O protocolo fixa 10% do ganho de M1 sobre R0 em AP e 10% da redução interna de Brier. Os valores ilustrativos do piloto (0,00204 e 0,000008) são positivos. A positividade definitiva só pode ser verificada com predições da validação interna Q4 após ajuste em Q1–Q3. O código congelado rejeita ganhos ≤0, mas a comparação isolada não rejeita NaN. Exigir entradas e margens finitas e estritamente positivas, registrar sua escala absoluta, prevalência e incerteza do ganho. A fração de 10% preserva 90% do ganho interno como referência operacional. Falta justificar por que essa perda seria tolerável na aplicação. Solicitar decisão científica sobre a justificativa e análises de sensibilidade antes da avaliação externa.
3. **Equivalência dos controles.** As mesmas chaves e ordem definem o histórico dos dois componentes e de todos os controles. O teste mede os ângulos imediatamente antes dos mapas sob o mesmo alfa. Alfas escolhidos separadamente dentro da grade podem produzir ângulos diferentes e devem constar do futuro manifesto.
4. **Natureza do registro.** O manifesto SHA-256 e o commit documentam congelamento interno versionado. Não há evidência de depósito de pré-registro em plataforma científica externa.

## Reprodução e aceite

Abrir o notebook 04 no Colab e usar **Executar tudo** em CPU. O Drive é opcional e vem desativado. O notebook contém os módulos e referências agregadas com hashes, identifica o commit-base e registra o hash do código da Etapa 04. O ZIP exporta por lista explícita o manifesto agregado, o resultado dos testes e o resumo da execução. Manter o cache que contém SAS, Parquet e chaves de contratos na sessão ou no Drive privado.

A conferência do ZIP confirmou os hashes do pacote incorporado no notebook publicado em `420609f`, do módulo da Etapa 04 e dos quatro membros SAS e quatro projeções Parquet da auditoria anterior. As contagens das 16 coortes coincidiram. O ajuste interno usou 191.072 contratos e produziu 27 características para os 71.957 contratos de validação. Em TRAIN houve 3.032 positivos. Nas cinco amostras de 25k houve 290–315 positivos e nas cinco de 50k houve 571–616. Os dez hashes ordenados são distintos. Os identificadores individuais permanecem privados. A conferência local usa as contagens e os hashes exportados pelo Colab.

[Manifesto de execução](../../results/stage04/data_preparation/manifest.json) · [Testes do Colab](../../results/stage04/data_preparation/tests.txt)

SHA-256 do ZIP recebido: `c3a5e0ba23fdd7f368d17f27e4c7d6874611fbfd5c8d1c506113df827e05fa18`.

 A decisão sobre a proposta inferencial cabe à conversa principal antes de qualquer avaliação externa. A homologação da Etapa 04 permanece pendente. O progresso passa a 4/10 somente após homologação.
