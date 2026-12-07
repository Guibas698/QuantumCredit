# QuantumCredit — Parecer de encerramento da Etapa 07.5

**Decisão:** Etapa complementar 07.5 homologada quanto aos artefatos e resultados exploratórios auditados. Progresso 7/10. Autorizada a preparação da Etapa 08; execução preditiva externa ainda não autorizada. Não realizar nova busca.

## Escopo e integridade

Auditoria independente dos 13 ZIPs enviados e do q4_lock.json, sem novo treinamento. CRC de todos os ZIPs, 30 hashes de arquivos internos, 12 assinaturas dos relatórios de origem na consolidação e 11 assinaturas no ensemble conferem. Os 13 contextos declarados coincidem. O payload do lock coincide integralmente com a consolidação e sua assinatura SHA-256 é 518df27be03d453809112f3cea1334fef58cf9fa8af1bcb8f8f197a736f2922f. Revisão de contexto declarada: `0c930a327b10f8c1810b516e28296dadc2ee5c80`. A igualdade de hashes demonstra consistência, não prova independente de execução científica nem da anterioridade temporal do lock.

## Buscas e estabilidade

| Tarefa | Tentativas | Válidas | Falhas |
|---|---:|---:|---:|
| 01 | 3 | 3 | 0 |
| 02 | 30 | 25 | 5 |
| 03 | 60 | 60 | 0 |
| 04 | 99 | 33 | 66 |
| 05 | 640 | 640 | 0 |
| 06 | 300 | 300 | 0 |
| 07 | 300 | 300 | 0 |
| 08 | 64 | 64 | 0 |
| 09 | 40 | 34 | 6 |
| 10 | 48 | 36 | 12 |
| 11 | 96 | 96 | 0 |
| Total | 1680 | 1591 | 89 |

Recalculadas as 35 escolhas por braço e suas 35 fronteiras de Pareto: todas conferem com os relatórios. As 105 avaliações de estabilidade estão completas e vinculadas às configurações escolhidas. A tolerância exploratória de Brier foi recuperada do `results/stage05/05_02_logistic/report.json` no GitHub: `0.000009967484125284615`, distinta da margem confirmatória v1.2. As 11 decisões de shortlist foram reproduzidas. Falhas: 71 avisos de não convergência (5 na seleção supervisionada, 66 na logística), 18 erros de valores infinitos ou grandes demais para float32 (6 MLP, 12 perdas). Não inferir a causa raiz dos erros sem rastreamento adicional.

## Candidatos autorizados somente como família exploratória

| Candidato | AP Q3 semente 1 | AP Q3 semente 2 | AP Q4 | ROC-AUC Q4 | Brier Q4 |
|---|---:|---:|---:|---:|---:|
| 04/classic | 0.02820223 | 0.02820223 | 0.03574578 | 0.71403659 | 0.0146415771 |
| 05/original | 0.02951501 | 0.03045663 | 0.03210063 | 0.70852959 | 0.0146696636 |
| 06/hybrid | 0.02876276 | 0.02985296 | 0.03291175 | 0.70825318 | 0.0146731562 |
| 07/hybrid | 0.03008548 | 0.03012901 | 0.03245605 | 0.70902031 | 0.0146687248 |

Preservar os quatro candidatos e controles correspondentes com os parâmetros exatos do lock. M1–M4 e controles originais mantidos na família confirmatória. M1 reavaliado: AP 0.0354907213, Brier 0.0146582476. M4 reavaliado: AP 0.0360285877, AUC 0.7163614069, Brier 0.0146500015. Maior AP Q4: 01/selected (0.0379003103), com AUC 0.6726868115 e Brier 0.0146811041. Melhor Brier Q4: 04/trig (0.0146344656). Q4 é exploratório e não deve selecionar novos candidatos. Ensemble rejeitado: ambos os métodos falharam na primeira subdivisão Q3; `ensemble=null` no lock. Metas aspiracionais não atingidas.

## Ressalvas e próxima tarefa

- A consolidação registra `m4_solver_budget`: máximo de 2147483647 iterações, limite de uma hora por novo ajuste e reaproveitamento dos checkpoints completos. Documentar a diferença operacional, convergência e tratamento simétrico dos modelos controlados na Etapa 08; não alterar hiperparâmetros ou repetir experimentos para melhorar números.
- Tempos globais dos ZIPs podem refletir retomadas; não usar sua soma como custo total de todas as tentativas.
- Não houve reprodução de treinamento ou verificação independente de dados individuais. Os resultados são agregados e descritivos.
- O manifesto definitivo `stage08_manifest.json` não foi enviado. Na árvore GitHub consultada (`a9dc3dbb6fe48dc1791132b7d19da17654ac110f`), a infraestrutura da Etapa 08 e os 13 ZIPs novos ainda não estavam publicados.
- Antigravity deve arquivar os artefatos, atualizar documentos de continuidade, concluir notebooks e testes e enviar manifesto definitivo. Preservar protocolo v1.1, emenda v1.2, margens em precisão integral, desenho matched confirmatório e probabilidades originais. Manter a trava de OOS/OOT/OOU até autorização específica.

## Inventário SHA-256 dos arquivos recebidos

| Arquivo | SHA-256 |
|---|---|
| `QuantumCredit_07_5_financial_feature_engineering.zip` | `81f5590e58b3f37689f3e08ce6a2aca64501252fce3e9ed202ae16440d71dcf2` |
| `QuantumCredit_07_5_supervised_feature_selection.zip` | `0273d14455c9dd7c45123e13d1fd51473436286d9de7d5161c06d07b12c7785e` |
| `QuantumCredit_07_5_quantum_feature_optimization.zip` | `f74b32fc8fd19535bfd125bc2c2f708911be097707a98f62e1bc16c509225bfb` |
| `QuantumCredit_07_5_logistic_fine_tuning.zip` | `82d266a4b3a2830f9ae200946ffa4b58e5c8dc0e3fde2ee3a4cab5b107c9e4b4` |
| `QuantumCredit_07_5_xgboost_optimization.zip` | `191499bc2a9688eb19cdcc4af70a9314d1528cca97b158a95265b4015dce73cf` |
| `QuantumCredit_07_5_catboost_optimization.zip` | `92a5254c67e124f966d7d000d113f46dc9393b4cfb63c0ba9febdbf4cfad5c6e` |
| `QuantumCredit_07_5_lightgbm_optimization.zip` | `be14a9517dc5f62198f490e150bc58f49882d6ab226f06667ca6f7d111f2a8a5` |
| `QuantumCredit_07_5_interpretable_models.zip` | `21a31c2555628f336f0b3a9ed389dde3f22a1672db4eac3331c61b74d31e947a` |
| `QuantumCredit_07_5_mlp_optimization.zip` | `743bbc76bac9fbb40bdc003ab7584693ef51f0f3f3271ce2de1ccf264a8f0d57` |
| `QuantumCredit_07_5_rare_event_losses.zip` | `d568294a110cac1c71b6bf0d9d582f08605d9b0fcec13674fe37bb0ea6ecd005` |
| `QuantumCredit_07_5_temporal_adaptation_optimization.zip` | `f7a4e858e4ef4443313e696b64738e4679e25fe7fa211ff6a1b0f7f95eaa14ad` |
| `QuantumCredit_07_5_ensemble_stacking.zip` | `fd928414b26e3655737ab9322d7dc7f1303fe26998b69ecc5e7a9da72b9c9f7f` |
| `QuantumCredit_07_5_consolidation.zip` | `f2662be849698a16a96fd33b2c4b80f19686256e24349239bc27786a3c4b1dab` |
| `q4_lock.json` | `e5b2088b64e30c0157d172d2c2f8b28f692712d281c9945caba611edc2d75e08` |
