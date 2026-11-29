# Relatório de Potenciais Vazamentos e Proxies Sensíveis — FM12 Red

- **Total de colunas auditadas:** 1517 (1468 em `TRAIN/OOS/OOT` e 1517 em `OOU`).
- **Atributos elegíveis (Classe A sem proxy geográfico/institucional):** 28 colunas (8 financeiras numéricas principais + 20 estruturais/indicadores de originação).
- **Atributos excluídos:** 1489 colunas.
- **Vazamento pós-concessão detectado em `OOU` (Classe B):** 47 colunas `servicer_*` presentes exclusivamente em `OutOfUniverse/oouandoot_12_red.sas7bdat` representam o administrador na última atividade do empréstimo (risco severo de *target leakage* por transferência de carteira inadimplente). Bloqueadas integralmente.
- **Proxies geográficos sensíveis (Classe A excluída):** 893 `postalcode_*`, 438 `msa_*` e 54 `is_property_state_*` (1.385 colunas) excluídas preventivamente por risco de *redlining* demográfico e esparsidade.
- **Sobreposição de `loanref` entre partições:** {"TRAIN": {"OOS": 0, "OOT": 0, "OOU": 0}, "OOS": {"TRAIN": 0, "OOT": 0, "OOU": 0}, "OOT": {"TRAIN": 0, "OOS": 0, "OOU": 0}, "OOU": {"TRAIN": 0, "OOS": 0, "OOT": 0}}
