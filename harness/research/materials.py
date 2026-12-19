"""Verified staging for read-only reference materials (e.g. DaP) and historical run log linkage."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Mapping

import numpy as np

from .isolation import assert_path_within

_ABS_HOST_PATH_RE = re.compile(r"/(?:Users|root|home|mnt/pfs)/[^\s\"'`,;)]+")
_CREDENTIAL_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{16,}|Bearer[\s\r\n]+[A-Za-z0-9._-]{16,})\b",
    re.IGNORECASE,
)
_BATCH_REF_RE = re.compile(r"\bbatch_\d+_\d+\b")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _redact_sensitive(text: str) -> str:
    out = _ABS_HOST_PATH_RE.sub("<redacted_path>", str(text or ""))
    return _CREDENTIAL_RE.sub("<redacted_credential>", out)


def extract_pdf_pages_text(pdf_path: str | Path) -> tuple[list[str], str]:
    """Extract per-page UTF-8 text using ``pypdf``, ``pdftotext``, or macOS native ``PDFKit`` (zero extra deps)."""
    pdf = Path(pdf_path).resolve()
    if not pdf.is_file() or pdf.is_symlink():
        raise FileNotFoundError(f"PDF not found: {pdf}")

    errors: list[str] = []

    # 1) Try pypdf if installed in host environment
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(str(pdf))
        return [str(page.extract_text() or "") for page in reader.pages], "pypdf"
    except Exception as exc:
        errors.append(f"pypdf:{type(exc).__name__}:{exc}")

    # 2) Try poppler pdftotext if installed
    if shutil.which("pdftotext"):
        try:
            proc = subprocess.run(
                ["pdftotext", "-enc", "UTF-8", str(pdf), "-"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                pages = proc.stdout.split("\f")
                if pages and not pages[-1].strip():
                    pages = pages[:-1]
                if pages:
                    return pages, "pdftotext"
            errors.append(f"pdftotext:rc={proc.returncode}")
        except Exception as exc:
            errors.append(f"pdftotext:{type(exc).__name__}:{exc}")

    # 3) On macOS, use built-in PDFKit via swift without adding any Python dependency
    if sys.platform == "darwin" and shutil.which("swift"):
        swift_src = (
            "import PDFKit; import Foundation; "
            'guard let p = ProcessInfo.processInfo.environment["SPLINE_PDF_PATH"], '
            "let doc = PDFDocument(url: URL(fileURLWithPath: p)) else { exit(2) }; "
            "var out: [String] = []; "
            'for i in 0..<doc.pageCount { out.append(doc.page(at: i)?.string ?? "") }; '
            "let data = try JSONSerialization.data(withJSONObject: out, options: []); "
            "FileHandle.standardOutput.write(data)"
        )
        try:
            proc = subprocess.run(
                ["swift", "-e", swift_src],
                env={**os.environ, "SPLINE_PDF_PATH": str(pdf)},
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().startswith("["):
                pages = json.loads(proc.stdout)
                if isinstance(pages, list) and pages:
                    return [str(p or "") for p in pages], "macos_pdfkit"
            errors.append(f"macos_pdfkit:rc={proc.returncode}")
        except Exception as exc:
            errors.append(f"macos_pdfkit:{type(exc).__name__}:{exc}")

    raise RuntimeError(f"No PDF text extractor succeeded ({'; '.join(errors)})")


def _assert_no_symlinks(root: Path) -> None:
    if root.is_symlink():
        raise PermissionError(f"Symlink forbidden in material source: {root}")
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise PermissionError(f"Symlink forbidden in material source: {p}")


def stage_dap_research_material(
    source_dir: str | Path,
    dest_dir: str | Path,
    *,
    extract_pdf: bool = True,
) -> dict[str, Any]:
    """Verify mandatory hashes in ``CATALOG.json`` and stage a clean read-only DaP material bundle into ``dest_dir``.

    Enforces ``assert_path_within``, rejects symlinks and object dtypes, requires ``paper.sha256`` and per-column
    ``sha256`` + ``array_sha256``, and swaps destination atomically.
    """
    src_raw = Path(source_dir)
    if src_raw.is_symlink() or not src_raw.is_dir():
        raise FileNotFoundError(f"Material source directory missing or symlink: {source_dir}")
    src = src_raw.resolve()
    dst = Path(dest_dir).resolve()
    readable_src = assert_path_within(src, "readable")
    if not readable_src.is_dir():
        raise FileNotFoundError(f"Missing readable/ under {src}")
    _assert_no_symlinks(readable_src)

    catalog_path = assert_path_within(readable_src, "CATALOG.json")
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Missing readable/CATALOG.json under {src}")

    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    paper_meta = cat.get("paper") or {}
    ds_meta = cat.get("dataset") or {}

    expected_pdf_sha = str(paper_meta.get("sha256") or "").strip()
    if not expected_pdf_sha:
        raise ValueError("CATALOG.json missing mandatory paper.sha256")
    pdf_name = f"{paper_meta.get('version', '2612.14378v1')}.pdf"
    pdf_path = assert_path_within(src, pdf_name)
    if pdf_path.is_symlink() or not pdf_path.is_file():
        raise FileNotFoundError(f"Missing source paper PDF: {pdf_path}")
    actual_pdf_sha = _sha256_file(pdf_path)
    if actual_pdf_sha != expected_pdf_sha:
        raise ValueError(f"PDF sha256 mismatch: expected {expected_pdf_sha}, got {actual_pdf_sha}")

    fields = ds_meta.get("fields") if isinstance(ds_meta.get("fields"), Mapping) else {}
    if not fields:
        raise ValueError("CATALOG.json dataset.fields must be a non-empty mapping")
    verified_fields: dict[str, dict[str, Any]] = {}
    for col_name, spec in fields.items():
        if not isinstance(spec, Mapping):
            raise ValueError(f"Invalid field spec for {col_name!r}")
        rel_col = str(spec.get("path") or "").strip()
        exp_file_sha = str(spec.get("sha256") or "").strip()
        exp_arr_sha = str(spec.get("array_sha256") or "").strip()
        dtype_str = str(spec.get("dtype") or "").strip()
        if not rel_col or not exp_file_sha or not exp_arr_sha or not dtype_str:
            raise ValueError(f"Column {col_name!r} missing mandatory path/dtype/sha256/array_sha256 in CATALOG.json")
        if np.dtype(dtype_str) == object:
            raise ValueError(f"Object dtype forbidden for column {col_name!r}")
        col_file = assert_path_within(readable_src, rel_col)
        if col_file.is_symlink() or not col_file.is_file():
            raise FileNotFoundError(f"Missing numeric field file {rel_col} for {col_name}")
        f_sha = _sha256_file(col_file)
        if f_sha != exp_file_sha:
            raise ValueError(f"Column file sha256 mismatch for {col_name}: {f_sha} != {exp_file_sha}")
        arr = np.asarray(json.loads(col_file.read_text(encoding="utf-8")), dtype=dtype_str)
        if arr.dtype == object:
            raise ValueError(f"Object array forbidden for column {col_name!r}")
        if list(arr.shape) != list(spec["shape"]):
            raise ValueError(f"Column shape mismatch for {col_name}: {list(arr.shape)} != {spec['shape']}")
        if not np.all(np.isfinite(arr.astype(np.float64))):
            raise ValueError(f"Non-finite values in column {col_name}")
        arr_sha = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
        if arr_sha != exp_arr_sha:
            raise ValueError(f"Column array_sha256 mismatch for {col_name}: {arr_sha} != {exp_arr_sha}")
        verified_fields[col_name] = {
            "path": rel_col,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "sha256": f_sha,
            "array_sha256": arr_sha,
        }

    # Stage into temp dir and perform rollback-safe swap
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".stage_{dst.name}_{os.getpid()}.tmp"
    backup_dst = dst.parent / f".backup_{dst.name}_{os.getpid()}.tmp"
    for p_cln in (tmp_dst, backup_dst):
        if p_cln.exists():
            shutil.rmtree(p_cln)
    try:
        shutil.copytree(readable_src, tmp_dst, symlinks=True)
        _assert_no_symlinks(tmp_dst)
        paper_pages_written: list[str] = []
        extractor_used: str | None = None
        if extract_pdf:
            pages, extractor_used = extract_pdf_pages_text(pdf_path)
            paper_dir = tmp_dst / "paper"
            paper_dir.mkdir(parents=True, exist_ok=True)
            for idx, text in enumerate(pages, start=1):
                pf = paper_dir / f"{idx:02d}.txt"
                pf.write_text(text, encoding="utf-8")
                paper_pages_written.append(f"paper/{idx:02d}.txt")

        manifest = {
            "schema": "trajectory.research_staged_material.v1",
            "material_id": "DaP",
            "license": ds_meta.get("license"),
            "non_commercial_only": "NC" in str(ds_meta.get("license") or "").upper(),
            "paper_version": paper_meta.get("version"),
            "paper_sha256": actual_pdf_sha,
            "paper_pages_count": len(paper_pages_written),
            "paper_extractor": extractor_used,
            "dataset_revision": ds_meta.get("revision"),
            "verified_field_count": len(verified_fields),
            "verified_fields": verified_fields,
        }
        (tmp_dst / "MATERIAL_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if dst.exists():
            dst.rename(backup_dst)
        try:
            tmp_dst.rename(dst)
        except Exception:
            if backup_dst.exists() and not dst.exists():
                backup_dst.rename(dst)
            raise
        if backup_dst.exists():
            shutil.rmtree(backup_dst)
        return manifest
    finally:
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst)


def export_dev_history_from_run(
    local_run_dir: str | Path,
    out_dir: str | Path,
    *,
    repair_dir: str | Path | None = None,
    source_family_id: str = "family_0",
) -> dict[str, Any]:
    """Export complete dual-source dev run history (root + relays + optional authoritative ``repair/`` ledger)."""
    from .history_export import export_complete_dev_history

    return export_complete_dev_history(
        local_run_dir=local_run_dir,
        out_dir=out_dir,
        repair_dir=repair_dir,
        source_family_id=source_family_id,
    )


__all__ = ["export_dev_history_from_run", "extract_pdf_pages_text", "stage_dap_research_material"]
