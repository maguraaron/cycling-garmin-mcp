"""Safe in-memory ZIP archive extractor for Garmin activity `.FIT` downloads."""

from __future__ import annotations

import io
import zipfile
from pathlib import PurePosixPath

DEFAULT_MAX_FIT_BYTES = 50 * 1024 * 1024  # 50 MiB ceiling against zip bombs


class FitExtractionError(ValueError):
    """Raised when an activity download ZIP is malformed or exceeds safety limits."""


def is_valid_fit_header(data: bytes) -> bool:
    """Verify standard ANT+ `.FIT` file header signature (`.FIT` at bytes 8..12)."""
    if len(data) < 14:
        return False
    header_size = data[0]
    return header_size in (12, 14) and data[8:12] == b".FIT"


def extract_fit_from_zip_bytes(
    payload: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_FIT_BYTES,
) -> bytes | None:
    """Extract `.fit` binary payload from Garmin download bytes (or direct `.FIT` bytes)."""
    if not payload:
        return None

    # In case an endpoint or local test supplies raw .FIT bytes directly
    if is_valid_fit_header(payload):
        if len(payload) > max_uncompressed_bytes:
            raise FitExtractionError("Raw .FIT payload exceeds maximum allowed size.")
        return payload

    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise FitExtractionError("Activity download is neither a valid ZIP archive nor a .FIT file.") from exc

    with zf_ctx as zf:
        infos = zf.infolist()
        for info in infos:
            if info.is_dir():
                continue
            rel = PurePosixPath(info.filename.replace("\\", "/"))
            if rel.is_absolute() or ".." in rel.parts:
                raise FitExtractionError(f"Unsafe path inside ZIP archive: {info.filename!r}")
            if info.file_size > max_uncompressed_bytes:
                raise FitExtractionError(
                    f"Archive member {info.filename!r} exceeds size limit ({info.file_size} bytes)."
                )

        fit_members = [i for i in infos if not i.is_dir() and i.filename.lower().endswith(".fit")]
        if not fit_members:
            # Activity might be a legacy GPX/TCX or manual upload without a .FIT stream
            return None

        target = fit_members[0]
        with zf.open(target, "r") as fp:
            extracted = fp.read(max_uncompressed_bytes + 1)
        if len(extracted) > max_uncompressed_bytes:
            raise FitExtractionError("Extracted .FIT stream exceeded maximum uncompressed byte limit.")
        if not is_valid_fit_header(extracted):
            raise FitExtractionError(f"Archive member {target.filename!r} does not have a valid .FIT header.")
        return extracted
