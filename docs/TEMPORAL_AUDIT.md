# Auditoria Metodológica Temporal e Viabilidade de Adaptação (`TEMPORAL_AUDIT.md`)

**Etapa / Tarefa:** Etapa 02 — Tarefa 02.3  
**Dataset auditado:** Freddie Mac — `FM DataV2` (`FM12 Red`, horizonte de 12 meses, Mendeley Data v3, DOI `10.17632/bzr2rxttvz.3`)  
**Fonte primária reconciliada:** Mushava & Murray (2024), *Data in Brief*, 54, 110262 (`PMC11220865`, DOI `10.1016/j.dib.2024.110262`) + inspeção estrutural dos cabeçalhos SAS (`configs/fm12_red_v3.json`).  
**Notebook de verificação empírica no Colab:** [02_03_temporal_audit.ipynb](../notebooks/02_03_temporal_audit.ipynb) *(**Executado e validado no Google Colab** em `2026-11-29T00:45:25Z`, commit `732aafa` — artefatos em `results/stage02/temporal/`).*

---

## 1. Objetivo e Regra Fundamental de Causalidade

Esta auditoria avalia se o segmento **`FM12 Red`** (empréstimos hipotecários de taxa fixa com *Credit Score* < 730 e janela de desempenho de 12 meses) sustenta:
1. **Avaliação de generalização temporal (*Out-of-Time* e *Out-of-Universe*)** livre de vazamento futuro; e
2. **Adaptação / recalibração temporal** estritamente compatível com o instante real em que os rótulos de inadimplência se tornam observáveis.

> **Regra fundamental de maturação (horizonte $H = 12$ meses):**  
> Em um contrato concedido na data $t_0$, a confirmação livre de viés do desfecho em 12 meses ($DFlag \in \{0, 1\}$, definido por 3+ parcelas em atraso segundo IFRS 9 / Basileia) **não está disponível imediatamente após $t_0$**. Como o dataset `FM DataV2` disponibiliza exclusivamente o desfecho binário consolidado da janela de 12 meses (sem o mês exato do default e exigindo 12 meses completos para atestar $DFlag = 0$), uma coorte originada no trimestre $q$ só tem seus rótulos integralmente encerrados ao fim do trimestre $q + 4$, tornando-se elegível para atualização supervisionada somente a partir do início de **$q + 5$** (sem defasagem administrativa) ou **$q + 6$** (adotando margem conservadora de 1 trimestre para processamento e reporte de *servicing*).

---

## 2. Campos Temporais Identificados e Construção das Partições

### 2.1. Campos cronológicos presentes nos arquivos
- **`Loanref` (presente nas 4 partições: `TRAIN`, `OOS`, `OOT`, `OOU`):** identificador alfanumérico único no padrão `FYYQQXXXXXX`, onde:
  - `F` indica hipoteca de taxa fixa (*Fixed-Rate Mortgage*);
  - `YY` codifica o **ano civil de concessão** (`16` → `2016`, `18` → `2018`, `19` → `2019`);
  - `QQ` codifica o **trimestre de concessão** (`Q1`, `Q2`, `Q3`, `Q4`);
  - `XXXXXX` é o número sequencial atribuído pela Freddie Mac.
- **`Orgination_year` (presente apenas em `OutOfUniverse/oouandoot_12_red.sas7bdat`):** coluna numérica auxiliar indicando o ano de originação (mantida com a grafia original dos autores). Deve ser usada apenas na auditoria temporal e **excluída das variáveis preditoras $X$**.
- **Incertezas temporais explícitas:**
  1. *Dia/mês exato dentro do trimestre:* `Loanref` identifica o trimestre (`YYYYQ#`), não o mês ou dia exato da assinatura. Por rigor conservador, toda análise de fechamento de janela assume que um empréstimo do trimestre $q$ pode ter sido assinado no **último dia de $q$**.
  2. *Mês exato do default e censura por pré-pagamento:* Nos arquivos tabulares de `FM DataV2`, não há histórico mensal de pagamentos (*Monthly Performance*). Contratos quitados antecipadamente (*prepayment*) sem 3 atrasos recebem `DFlag = 0`, sem flag específica de censura.
  3. *Defasagem operacional de reporte:* A data de publicação institucional da consolidação de cada trimestre não consta no arquivo; por isso reportamos limites com **0 trimestres** e **+1 trimestre** de defasagem administrativa.

### 2.2. Delineamento original das partições (Mushava & Murray, 2024)

| Partição | Arquivo SAS (`FM12 Red`) | Contratos (`N`) | Razão `IR` ($N_0/N_1$) | Prevalência Estimada (`DFlag=1`) | Ano de Concessão | Janela de Desempenho (12m) | Papel no Protocolo |
|---|---|---:|---:|---:|---|---|---|
| **`TRAIN`** | `FM DataV2/SAS/FM12/red/train.sas7bdat` | 263.029 | 86 | ~1,15% | 2016 (`2016Q1`–`2016Q4`) | 2016–2017 (até `2017-12-31`) | Desenvolvimento e validação interna |
| **`OOS`** | `FM DataV2/SAS/FM12/red/oos.sas7bdat` | 263.513 | 85 | ~1,16% | 2016 (`2016Q1`–`2016Q4`) | 2016–2017 (até `2017-12-31`) | Teste estático contemporâneo (divisão 1:1 com `TRAIN`) |
| *(Hiato)* | *(Safra 2017 omitida pelos autores)* | — | — | — | *2017 (ausente no FM12)* | *2017–2018* | Omitida deliberadamente para zerar sobreposição entre 2016 e 2018 |
| **`OOT`** | `FM DataV2/SAS/FM12/red/oot.sas7bdat` | 420.137 | 72 | ~1,37% | 2018 (`2018Q1`–`2018Q4`) | 2018–2019 (até `2019-12-31`) | Teste prospectivo *Out-of-Time* pré-pandemia |
| **`OOU`** | `OutOfUniverse/oouandoot_12_red.sas7bdat` | 526.521 | 19 | ~5,00% | 2019 (`2019Q1`–`2019Q4`) | 2019–2020 (choque COVID-19) | Teste de choque estrutural (*Out-of-Universe* + *Out-of-Time*) |

*(Contagens trimestrais exatas confirmadas empiricamente no Google Colab em [coortes_linha_do_tempo.csv](../results/stage02/temporal/coortes_linha_do_tempo.csv): em `TRAIN`, `2016Q1=51.154` (`0,9911%`), `2016Q2=67.084` (`1,0614%`), `2016Q3=72.834` (`1,0654%`), `2016Q4=71.957` (`1,4411%`); em `OOT`, `2018Q1=99.054` (`1,3306%`), `2018Q2=117.727` (`1,3744%`), `2018Q3=107.975` (`1,3855%`), `2018Q4=95.381` (`1,3766%`); em `OOU` (`Orgination_year = 2019` em 100% dos `526.521` registros), observa-se a transição exata do choque COVID-19: `2019Q1=91.675` (`1,3711%`) → `2019Q2=127.137` (`3,9210%`) → `2019Q3=150.942` (`6,2753%`) → `2019Q4=156.767` (`6,6009%`).)*

---

## 3. Linha do Tempo Causal das Coortes Trimestrais (`FM12 Red`)

Considerando o caso conservador (concessão até o último dia do trimestre $q$ e janela completa de 12 meses encerrada ao final de $q + 4$):

| Partição | Coorte | Período de Concessão | Fim do Acompanhamento (12m) | Rótulos Disponíveis (Sem Lag) | Rótulos Disponíveis (Conservador +1T Lag) | Momento Possível de Treinamento Inicial | Momento Possível de Atualização Supervisionada | Período de Avaliação Sem Vazamento |
|---|---|---|---|---|---|---|---|---|
| `TRAIN` | `2016Q1` | 2016-01-01 a 2016-03-31 | 2017-03-31 | 2017-04-01 (`2017Q2`) | 2017-07-01 (`2017Q3`) | $\ge$ 2017-04-01 | Base histórica inicial | `OOS` (estático), `OOT` ($\ge$ 2018Q1), `OOU` ($\ge$ 2019Q1) |
| `TRAIN` | `2016Q2` | 2016-04-01 a 2016-06-30 | 2017-06-30 | 2017-07-01 (`2017Q3`) | 2017-10-01 (`2017Q4`) | $\ge$ 2017-07-01 | Base histórica inicial | `OOS`, `OOT` ($\ge$ 2018Q1), `OOU` ($\ge$ 2019Q1) |
| `TRAIN` | `2016Q3` | 2016-07-01 a 2016-09-30 | 2017-09-30 | 2017-10-01 (`2017Q4`) | 2018-01-01 (`2018Q1`) | $\ge$ 2017-10-01 | Base histórica inicial | `OOS`, `OOT` ($\ge$ 2018Q1), `OOU` ($\ge$ 2019Q1) |
| `TRAIN` | `2016Q4` | 2016-10-01 a 2016-12-31 | 2017-12-31 | 2018-01-01 (`2018Q1`) | 2018-04-01 (`2018Q2`) | $\ge$ 2018-01-01 (sem lag) | Base consolidada 2016 pronta em 2018-01-01 | `OOS`, `OOT` (`2018Q1+` sem lag; `2018Q2+` com lag), `OOU` (`2019Q1+`) |
| `OOS` | `2016Q1–Q4` | 2016-01-01 a 2016-12-31 | 2017-12-31 | 2018-01-01 | 2018-04-01 | *Vedado (teste estático)* | *Vedado se mantido como holdout OOS* | Avaliação contemporânea 2016 |
| `OOT` | `2018Q1` | 2018-01-01 a 2018-03-31 | 2019-03-31 | **2019-04-01 (`2019Q2`)** | **2019-07-01 (`2019Q3`)** | *Holdout OOT* | Apenas para safras $\ge$ `2019Q2` (sem lag) / `2019Q3` (com lag), **se** destacada do teste | Avaliação OOT em `2018Q1` |
| `OOT` | `2018Q2` | 2018-04-01 a 2018-06-30 | 2019-06-30 | **2019-07-01 (`2019Q3`)** | **2019-10-01 (`2019Q4`)** | *Holdout OOT* | Apenas para safras $\ge$ `2019Q3` (sem lag) / `2019Q4` (com lag), **se** destacada do teste | Avaliação OOT em `2018Q2` |
| `OOT` | `2018Q3` | 2018-07-01 a 2018-09-30 | 2019-09-30 | **2019-10-01 (`2019Q4`)** | 2020-01-01 (`2020Q1`) | *Holdout OOT* | Apenas para `2019Q4` (sem lag); indisponível em 2019 com lag de 1T | Avaliação OOT em `2018Q3` |
| `OOT` | `2018Q4` | 2018-10-01 a 2018-12-31 | 2019-12-31 | 2020-01-01 (`2020Q1`) | 2020-04-01 (`2020Q2`) | *Holdout OOT* | **Indisponível** antes do fim de todas as concessões de `OOU (2019)` | Avaliação OOT em `2018Q4` |
| `OOU` | `2019Q1–Q4` | 2019-01-01 a 2019-12-31 | 2020-03-31 a 2020-12-31 | 2020-04-01 a 2021-01-01 | 2020-07-01 a 2021-04-01 | *Holdout OOU* | Sem coorte posterior publicada em `FM12 Red` | Avaliação de choque COVID-19 (`2019Q1–Q4`) |

---

## 4. Diagnóstico dos Mecanismos de Adaptação e Classificação do Cenário

### 4.1. Verificação das restrições metodológicas
1. **Intra-`TRAIN` (`2016Q1–Q3` → `2016Q4`):** útil como corte de validação interna ordenada para os pilotos das Tarefas 02.4 e 02.5, porém **não representa adaptação temporal causal**, pois os rótulos de `2016Q1` só maturam em `2017-03-31` (após a concessão de `2016Q4`).
2. **Transição `TRAIN (2016)` → `OOT (2018)`:** **não existe coorte intermediária (`2017`)** no `FM12 Red` para recalibração supervisionada antes de 2018. Em compensação, a avaliação estática → temporal (`2016` → `2018`) é metodologicamente exemplar por não possuir nenhuma sobreposição de janelas de acompanhamento.
3. **Transição `OOT (2018)` → `OOU (2019)`:** os rótulos de `2018Q1` (e `2018Q2`) maturam antes das concessões de `2019Q3–2019Q4`. Contudo:
   - `2019Q1` não dispõe de nenhum rótulo de `2018` maduro;
   - Utilizar `2018Q1–2018Q2` para atualização supervisionada consome metade do conjunto `OOT`, exigindo separação explícita entre *buffer de atualização (`2018Q1–Q2`)* e *avaliação posterior (`2019Q3–Q4`)* para não calibrar e avaliar nos mesmos exemplos.

### 4.2. Parecer de enquadramento: **Cenário B — Avaliação temporal viável, adaptação limitada**

> **Classificação preliminar fundamentada (documental e estrutural):** **Cenário B**.

- **Por que NÃO é Cenário C:** O dataset contém codificação cronológica trimestral verificável (`Loanref`) e separação rigorosa entre `Train/OOS (2016)`, `OOT (2018)` e `OOU (2019)`, sustentando plenamente testes prospectivos de degradação temporal e choque macroeconômico.
- **Por que é Cenário B (e não Cenário A pleno sem ajustes de protocolo):** No recorte publicado `FM12 Red`, não há uma coorte intermediária dedicada de recalibração entre `Train (2016)` e `OOT (2018)` devido à exclusão proposital da safra `2017` pelos autores.

### 4.3. Opções metodológicas válidas e sem vazamento para a Etapa 03+ (para deliberação da conversa principal)

1. **Opção B.1 — Adaptação Não Supervisionada a *Covariate Shift* + Avaliação Pura em `OOT` e `OOU` (Zero novos downloads, preserva 100% dos testes):**
   - Ajustar pesos de importância / alinhamento de distribuição ou recalibração de representação utilizando **exclusivamente os atributos de concessão $X_t$** das coortes recentes (disponíveis no instante exato do pedido de crédito, sem tocar em $DFlag$).
2. **Opção B.2 — Adaptação Supervisionada com Defasagem Realista (`Lag = 4 a 5 trimestres`) em Janela Escalonada (`2018Q1–Q2` → `2019Q3–Q4`):**
   - Manter a avaliação estática/OOT intacta para `Train (2016) → OOT (2018)` e, em um experimento específico de adaptação ao regime pré/pós-choque, permitir atualização supervisionada em `2019Q3` usando apenas `TRAIN (2016)` + `2018Q1` (cujos 12 meses fecharam em `2019-03-31`, respeitando +1 trimestre de lag operacional), avaliando exclusivamente em `2019Q3–2019Q4` (`OOU` tardio).
3. **Opção B.3 — Complementação Documentada via Base Institucional Freddie Mac SFLLD (sem download automático nesta etapa):**
   - Extrair da base primária da Freddie Mac (`https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset` ou espelho Zenodo `10.5281/zenodo.8401978` citado em `PMC11220865`) safras trimestrais contíguas (`2015Q1`–`2020Q4`) com o mesmo critério (*Credit Score* < 730, *Fixed-Rate*, 3+ atrasos em 12 meses), habilitando um protocolo *rolling-origin* completo respeitando o atraso obrigatório de $t - 5$ trimestres para maturação dos rótulos.
