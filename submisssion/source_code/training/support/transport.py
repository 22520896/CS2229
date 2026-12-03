"""Resumable, checksum-bound transport for public training inputs."""


import hashlib
import json
import time
import requests
MAX_BYTES = 200 * 1024 * 1024


def replace_with_retry(source, target):
    """Bounded retry for transient Windows sharing violations, not remote jobs."""
    for attempt in range(6):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * 2**attempt)


def range_download(url, identity, target, marker, getter=None, chunk_size=4 * 1024**2):
    """Exact Range+If-Range transport with hashed checkpoints, no URL persisted."""
    getter = requests.get if getter is None else getter
    total = identity["size"]
    assert 0 < total <= MAX_BYTES
    previous = b""
    pending = marker.with_suffix(marker.suffix + ".tmp")
    if target.exists() or marker.exists():
        assert target.exists(), "Preserve incomplete range checkpoint"
        previous = target.read_bytes()
        pin = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else None
        valid = pin is not None and pin["identity"] == identity and pin["bytes"] == len(previous)
        valid = valid and pin["sha256"] == hashlib.sha256(previous).hexdigest()
        if not valid and pending.exists():
            # A sharing violation can occur after append+hashed journal write
            # but before the journal rename. Recover ONLY that fully verified
            # commit, including its prior committed prefix. Never truncate or
            # accept an unjournaled/tampered suffix.
            candidate = json.loads(pending.read_text(encoding="utf-8"))
            assert candidate["identity"] == identity and candidate["bytes"] == len(previous)
            assert candidate["sha256"] == hashlib.sha256(previous).hexdigest(), (
                "Range checkpoint changed"
            )
            if pin is not None:
                assert pin["identity"] == identity and 0 <= pin["bytes"] <= len(previous)
                assert pin["sha256"] == hashlib.sha256(previous[: pin["bytes"]]).hexdigest(), (
                    "Range checkpoint changed"
                )
            replace_with_retry(pending, marker)
            pin = candidate
        assert pin is not None, "Preserve incomplete range checkpoint"
        assert pin["identity"] == identity and pin["bytes"] == len(previous)
        assert pin["sha256"] == hashlib.sha256(previous).hexdigest(), "Range checkpoint changed"
    assert len(previous) <= total
    offset = len(previous)
    while offset < total:
        end = min(total - 1, offset + chunk_size - 1)
        for attempt in range(3):
            try:
                response = getter(
                    url,
                    headers={
                        "Range": "bytes=%d-%d" % (offset, end),
                        "If-Range": identity["validator"],
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(20, 45),
                )
                try:
                    response.raise_for_status()
                    assert response.status_code == 206, "Server did not honor exact range"
                    assert response.headers.get("Content-Range") == "bytes %d-%d/%d" % (
                        offset,
                        end,
                        total,
                    )
                    validator = response.headers.get("ETag") or response.headers.get(
                        "Last-Modified"
                    )
                    assert not validator or validator == identity["validator"], (
                        "Remote object changed"
                    )
                    parts, size = [], 0
                    for part in response.iter_content(64 * 1024):
                        size += len(part)
                        assert size <= end - offset + 1
                        parts.append(part)
                    raw = b"".join(parts)
                    assert len(raw) == end - offset + 1, "Incomplete range"
                finally:
                    response.close()
                break
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise
        previous += raw
        with target.open("ab" if offset else "xb") as f:
            f.write(raw)
        value = dict(
            identity=identity, bytes=len(previous), sha256=hashlib.sha256(previous).hexdigest()
        )
        pending.write_text(json.dumps(value), encoding="utf-8")
        replace_with_retry(pending, marker)
        offset = len(previous)
    return previous
