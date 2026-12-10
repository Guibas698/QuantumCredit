"""Utilitário leve de verificação e alinhamento seletivo de dependências para setup.bat."""
from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import shutil
import subprocess
import sys

REQUIRED: list[tuple[str, str | None]] = [
    ("streamlit", None),
    ("plotly", None),
    ("pandas", None),
    ("numpy", None),
    ("pyarrow", None),
    ("packaging", None),
    ("scipy", None),
    ("joblib", None),
    ("filelock", None),
    ("psutil", None),
    ("requests", None),
    ("scikit-learn", "1.6.1"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifica e alinha o ambiente local do Credit Risk Lab.")
    parser.add_argument("--align", action="store_true", help="Instala seletivamente pacotes ausentes/divergentes.")
    parser.add_argument("--base-python", default=sys.executable, help="Interpretador com pip disponível.")
    parser.add_argument("--target", default="", help="Diretório site-packages do ambiente virtual.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    anchor = Path(args.target or root).anchor or "C:\\"
    free_mb = shutil.disk_usage(anchor).free / (1024**2)
    print(f"      Espaço livre detectado em {anchor}: {free_mb:.1f} MiB")

    missing: list[str] = []
    for pkg, exact_ver in REQUIRED:
        try:
            cur = metadata.version(pkg)
            if exact_ver is not None and cur != exact_ver:
                missing.append(f"{pkg}=={exact_ver}")
        except metadata.PackageNotFoundError:
            missing.append(f"{pkg}=={exact_ver}" if exact_ver else pkg)

    if missing:
        if not args.align:
            print(f"[ERRO] Pacotes ausentes ou divergentes: {', '.join(missing)}")
            return 1
        if free_mb < 35:
            print(
                f"[ERRO] Espaço livre insuficiente ({free_mb:.1f} MiB) para instalar: {', '.join(missing)}.\n"
                "       Sugestão: limpe o cache HTTP do pip executando 'python -m pip cache purge'."
            )
            return 2
        print("      Instalando seletivamente pacotes pendentes:", ", ".join(missing))
        cmd = [args.base_python, "-m", "pip", "install", "--no-cache-dir", "--upgrade"]
        if args.target:
            cmd.extend(["--target", args.target])
        cmd.extend(missing)
        rc = subprocess.call(cmd)
        if rc != 0:
            return rc
    else:
        print("      Todas as dependências obrigatórias já estão instaladas e alinhadas.")

    sys.path.insert(0, str(root / "app"))
    import plotly
    import sklearn
    import streamlit
    from services import inference

    st = inference.runtime_status()
    print(
        f"      Runtime verificado: streamlit {streamlit.__version__} | "
        f"plotly {plotly.__version__} | scikit-learn {sklearn.__version__}"
    )
    print(f"      Estado operacional: {st['badge']} — {st['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
