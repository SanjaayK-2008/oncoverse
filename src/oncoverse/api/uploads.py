from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException, UploadFile

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_EXTENSIONS = {
    ".csv", ".tsv", ".txt", ".json", ".jsonl", ".xlsx", ".xls", ".parquet", ".pq",
    ".npy", ".npz", ".h5", ".hdf5", ".fasta", ".fa", ".fastq", ".fq", ".edf",
    ".fif", ".vhdr", ".dcm", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".wav",
}


def read_upload(file: UploadFile, *, max_bytes: int = MAX_UPLOAD_BYTES, extensions: set[str] | None = None) -> tuple[bytes, str]:
    suffix = Path(file.filename or "").suffix.lower()
    allowed = UPLOAD_EXTENSIONS if extensions is None else extensions
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported upload format: {suffix or 'unknown'}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Upload exceeds {max_bytes} bytes")
    file.file.seek(0)
    return content, suffix


__all__ = ["MAX_UPLOAD_BYTES", "UPLOAD_EXTENSIONS", "read_upload"]
