"""Utilitário leve chamado por setup.bat para alinhar dependências seletivamente e validar o ambiente."""
from __future__ import annotations

import importlib.metadata as meta
from pathlib import Path
import subprocess
import sys

REQUIRED_PACKAGES: list[tuple[str, str | None]] = [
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
    if len(sys.argv) < 3:
        print("[ERRO] Uso: verify_env.py <base_python> <venv_site_packages>")
        return 1

    base_py = sys.argv[1]
    site_dir = sys.argv[2]
    project_root = Path(__file__).resolve().parents[1]

    missing: list[str] = []
    for pkg, exact_ver in REQUIRED_PACKAGES:
        try:
            cur = meta.version(pkg)
            if exact_ver is not None and cur != exact_ver:
                missing.append(f"{pkg}=={exact_ver}")
        except meta.PackageNotFoundError:
            missing.append(f"{pkg}=={exact_ver}" if exact_ver else pkg)

    if not missing:
        print("      Todas as dependencias ja estao alinhadas e prontas.")
    else:
        print("      Instalando seletivamente pacotes pendentes:", ", ".join(missing))
        cmd = [
            base_py,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--target",
            site_dir,
            *missing,
        ]
        rc = subprocess.call(cmd)
        if rc != 0:
            return rc

    sys.path.insert(0, str(project_root / "app"))
    import plotly
    import plotly.express  # noqa: F401
    import sklearn
    import streamlit
    from services import inference

    st = inference.runtime_status()
    print(
        f"      Runtime OK: streamlit {streamlit.__version__} | "
        f"plotly {plotly.__version__} | scikit-learn {sklearn.__version__}"
    )
    print(f"      Estado operacional: {st['badge']} - {st['detail']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
