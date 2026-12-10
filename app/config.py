import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ARCHIVES = ROOT / "resultados_experimentos_colab/etapa_08"
INVENTORY = json.loads((ARCHIVES / "inventario.json").read_text(encoding="utf8"))
OPS = json.loads((ROOT / "configs/stage08_operations.json").read_text(encoding="utf8"))
WORK = Path(os.getenv("QC_WORK_ROOT", OPS["private_root"]))
PRIVATE = WORK / "stage08_private"
KEY = "c20ded829dbe6cf7aa6adf8bdd756701dd9bd62e44c2d74d369f32b49520be4f"
CORE = ["controlled_M1", "controlled_M2", "controlled_M3", "controlled_M4"]
EXTRAS = ["controlled_R3s", "controlled_R4a", "controlled_R5a", "controlled_R7a", "R4a", "R5a"]
METRICS = {"AP": "Average precision", "roc_auc": "ROC-AUC", "Brier": "Brier score",
           "log_loss": "Log loss", "ap_lift_over_prevalence": "AP / prevalência"}
