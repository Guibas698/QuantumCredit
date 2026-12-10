"""Verificação determinística do ambiente virtual, dependências e artefatos da Etapa 08."""
from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
import shutil
import sys

from packaging.version import Version

ESSENTIAL_PACKAGES: list[tuple[str, str]] = [
    ("streamlit", ">=1.42"),
    ("plotly", ">=6.0"),
    ("pandas", ">=2.2"),
    ("numpy", ">=2.0"),
    ("pyarrow", ">=18.0"),
    ("packaging", ">=24.0"),
]

SCIENTIFIC_PACKAGES: list[tuple[str, str]] = [
    ("scikit-learn", "==1.6.1"),
    ("scipy", ">=1.14"),
    ("joblib", ">=1.4"),
    ("filelock", ">=3.13"),
    ("psutil", ">=5.9"),
    ("requests", ">=2.31"),
]


def _check_spec(pkg: str, rule: str) -> str | None:
    try:
        cur_str = metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return f"{pkg} ausente (esperado {rule})"

    cur = Version(cur_str)
    if rule.startswith("=="):
        target = Version(rule[2:])
        if cur != target:
            return f"{pkg}=={cur_str} divergente (exigido {rule})"
    elif rule.startswith(">="):
        target = Version(rule[2:])
        if cur < target:
            return f"{pkg}=={cur_str} desatualizado (exigido {rule})"
    return None


def _ensure_streamlit_credentials() -> None:
    """Evita que o Streamlit bloqueie no primeiro início interativo pedindo e-mail no terminal."""
    try:
        st_dir = Path.home() / ".streamlit"
        cred_file = st_dir / "credentials.toml"
        if not cred_file.exists():
            st_dir.mkdir(parents=True, exist_ok=True)
            cred_file.write_text('[general]\nemail = ""\n', encoding="utf8")
    except OSError:
        pass


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _ensure_streamlit_credentials()
    parser = argparse.ArgumentParser(description="Valida o ambiente virtual do QuantumCredit — Credit Risk Lab.")
    parser.add_argument("--public-only", action="store_true", help="Valida apenas dependências essenciais do modo público.")
    parser.add_argument("--quick", action="store_true", help="Verificação rápida de pré-inicialização para start.bat.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if not args.quick:
        anchor = Path(sys.executable).anchor or str(root.anchor or "C:\\")
        free_gib = shutil.disk_usage(anchor).free / (1024**3)
        print(f"      Python ativo : {sys.executable} ({sys.version.split()[0]})")
        print(f"      Espaço livre : {free_gib:.2f} GiB em {anchor}")

    errors: list[str] = []
    for pkg, rule in ESSENTIAL_PACKAGES:
        err = _check_spec(pkg, rule)
        if err:
            errors.append(err)

    if not args.public_only and not args.quick:
        for pkg, rule in SCIENTIFIC_PACKAGES:
            err = _check_spec(pkg, rule)
            if err:
                errors.append(err)

    if errors:
        print("[ERRO] Problemas de dependências detectados:")
        for item in errors:
            print(f"       - {item}")
        return 1

    sys.path.insert(0, str(root / "app"))
    import plotly
    import plotly.express  # noqa: F401
    import plotly.graph_objects  # noqa: F401
    import streamlit
    from config import INVENTORY
    from services import artifacts, inference

    key = artifacts.verify_manifest_key()
    st_info = inference.runtime_status()

    if not args.quick:
        for task_key in sorted(INVENTORY):
            if task_key == "08_01_final_training":
                continue
            artifacts.public_archive_bytes(task_key)
        sk_info = metadata.version("scikit-learn") if _check_spec("scikit-learn", "==1.6.1") is None else "não instalado (modo público)"
        print(
            f"      Bibliotecas  : streamlit {streamlit.__version__} | "
            f"plotly {plotly.__version__} | scikit-learn {sk_info}"
        )
        print(f"      Manifesto    : {key[:16]}… (verificado)")
        print(f"      Modo ativo   : {st_info['badge']} — {st_info['detail']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
