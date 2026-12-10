"""Descoberta local de artefatos e validação criptográfica SHA-256 (modo público e privado)."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from config import ARCHIVES, ARTIFACTS_DIR, INVENTORY, KEY, OPS, PRIVATE, ROOT, WORK


class ArtifactIntegrityError(ValueError):
    """Erro crítico de integridade criptográfica ou assinatura divergente em artefato científico."""


@lru_cache(maxsize=64)
def _sha256_cached(path_str: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with Path(path_str).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    st = path.stat()
    return _sha256_cached(str(path.resolve()), st.st_size, st.st_mtime_ns)


@lru_cache(maxsize=1)
def verify_manifest_key() -> str:
    """Confirma que o manifesto científico da Etapa 08 permanece intocado na assinatura homologada."""
    import stage08 as stage

    actual = stage.verify()
    if actual != KEY:
        raise ArtifactIntegrityError(
            f"Assinatura do manifesto científico divergente: esperado {KEY}, obtido {actual}."
        )
    return actual


@lru_cache(maxsize=16)
def public_archive_bytes(task_key: str) -> bytes:
    """Lê e valida o SHA-256 de um pacote público da Etapa 08 registrado em inventario.json."""
    if task_key not in INVENTORY:
        raise KeyError(f"Pacote não registrado em inventario.json: {task_key}")
    rec = INVENTORY[task_key]
    path = ARCHIVES / rec["arquivo_original"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Pacote público ausente: {path}. Verifique a pasta resultados_experimentos_colab/etapa_08/."
        )
    data = path.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != rec["sha256"]:
        raise ArtifactIntegrityError(
            f"Falha de integridade SHA-256 em {path.name}: esperado {rec['sha256'][:16]}…, obtido {actual_sha[:16]}…."
        )
    return data


def _private_zip_candidates(filename: str) -> list[Path]:
    """Lista ordenada e contida de locais locais candidatos para o pacote privado 08.01."""
    home = Path.home()
    downloads = home / "Downloads"
    candidates: list[Path] = [
        ARTIFACTS_DIR / filename,
        ROOT / "artifacts" / "private" / filename,
        WORK / "results" / "stage08" / KEY / filename,
        downloads / "QuantumCredit_Etapa_08" / "ZIPs_completos" / filename,
    ]
    if downloads.is_dir():
        for extra in sorted(downloads.glob("QuantumCredit_08_01_final_training*.zip"), reverse=True):
            candidates.append(extra)
    onedrive_docs = home / "OneDrive" / "Documentos"
    if onedrive_docs.is_dir():
        candidates.append(onedrive_docs / filename)

    deduped: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return deduped


@dataclass(frozen=True)
class ArtifactDiscoveryReport:
    public_only_forced: bool
    manifest_key_ok: bool
    manifest_error: str
    public_zips_present: int
    public_zips_expected: int
    private_zip_path: Path | None
    private_zip_verified: bool
    private_zip_error: str
    skipped_mismatched_candidates: tuple[str, ...] = field(default_factory=tuple)
    raw_partitions_available: tuple[str, ...] = field(default_factory=tuple)

    @property
    def full_inference_ready(self) -> bool:
        return (
            not self.public_only_forced
            and self.manifest_key_ok
            and self.private_zip_path is not None
            and self.private_zip_verified
            and not self.private_zip_error
        )


def discover_artifacts() -> ArtifactDiscoveryReport:
    """Inspeciona de forma rápida e sem carregar modelos o estado dos artefatos públicos e privados."""
    public_only = os.getenv("QC_PUBLIC_ONLY", "").strip() == "1"

    manifest_ok = False
    manifest_err = ""
    try:
        verify_manifest_key()
        manifest_ok = True
    except Exception as exc:
        manifest_err = str(exc)

    pub_expected = sum(1 for k, v in INVENTORY.items() if k != "08_01_final_training")
    pub_present = sum(
        1
        for k, v in INVENTORY.items()
        if k != "08_01_final_training" and (ARCHIVES / v["arquivo_original"]).is_file()
    )

    rec_0801 = INVENTORY["08_01_final_training"]
    expected_sha = rec_0801["sha256"]
    filename = rec_0801["arquivo_original"]

    chosen_path: Path | None = None
    verified = False
    priv_err = ""
    skipped: list[str] = []

    if not public_only:
        explicit = os.getenv("QC_MODEL_ZIP", "").strip()
        if explicit:
            exp_path = Path(explicit)
            if not exp_path.is_file():
                priv_err = f"Caminho definido em QC_MODEL_ZIP não encontrado: {exp_path}"
            else:
                sha = file_sha256(exp_path)
                if sha != expected_sha:
                    priv_err = (
                        f"Bloqueio de integridade em QC_MODEL_ZIP ({exp_path.name}): "
                        f"SHA-256 {sha[:16]}… diverge do pacote homologado {expected_sha[:16]}…."
                    )
                else:
                    chosen_path = exp_path
                    verified = True
        else:
            for cand in _private_zip_candidates(filename):
                if not cand.is_file():
                    continue
                try:
                    sha = file_sha256(cand)
                except OSError:
                    continue
                if sha == expected_sha:
                    chosen_path = cand
                    verified = True
                    break
                skipped.append(f"{cand} (SHA-256 parcial/antigo {sha[:12]}… ignorado)")

    raw_parts: list[str] = []
    for part in ("TRAIN", "OOS", "OOT", "OOU"):
        if all((PRIVATE / sub).is_file() for sub in (f"{part}.json", f"features/{part}.parquet")):
            raw_parts.append(part)

    return ArtifactDiscoveryReport(
        public_only_forced=public_only,
        manifest_key_ok=manifest_ok,
        manifest_error=manifest_err,
        public_zips_present=pub_present,
        public_zips_expected=pub_expected,
        private_zip_path=chosen_path,
        private_zip_verified=verified,
        private_zip_error=priv_err,
        skipped_mismatched_candidates=tuple(skipped),
        raw_partitions_available=tuple(raw_parts),
    )


def missing_private_instructions() -> dict[str, str]:
    """Instruções objetivas para habilitar o Simulador de Risco quando o pacote 08.01 está ausente."""
    rec = INVENTORY["08_01_final_training"]
    return {
        "filename": rec["arquivo_original"],
        "sha256": rec["sha256"],
        "target_dir": str(ARTIFACTS_DIR),
        "drive_folder_hint": OPS.get("team_results_dir", "/content/drive/MyDrive/QuantumCredit_Stage08_Results"),
        "drive_datasets_url": OPS.get("drive_folder_url", ""),
    }
