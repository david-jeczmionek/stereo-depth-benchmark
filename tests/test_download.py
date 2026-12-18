"""Archive list and SHA-256 checks of the downloader, with a fake server (no network)."""

import hashlib
import io
import urllib.request
from pathlib import Path

import pytest

from stereobench import download as dl

PAYLOAD = b"stereo archive bytes " * 1000


class _Response(io.BytesIO):
    def __init__(self, body: bytes):
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@pytest.fixture
def server(monkeypatch):
    """urlopen returns PAYLOAD; counts the GET requests."""
    calls = {"get": 0}

    def urlopen(req, timeout=None):
        if req.get_method() == "GET":
            calls["get"] += 1
        return _Response(PAYLOAD)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def test_every_archive_has_a_sha256():
    names = [Path(rel).name for _, rel in dl.file_list()]
    assert len(set(names)) == len(names) and sorted(names) == sorted(dl.SHA256)
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in dl.SHA256.values())


def test_sha256_of_reads_the_whole_file(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(PAYLOAD * 200)  # several 1 MiB blocks
    assert dl.sha256_of(f) == hashlib.sha256(PAYLOAD * 200).hexdigest()


def test_a_download_with_the_expected_hash_is_kept_and_then_skipped(tmp_path, server):
    dest, good = tmp_path / "x" / "a.zip", hashlib.sha256(PAYLOAD).hexdigest()
    assert dl.fetch("https://example.invalid/a.zip", dest, good)[0] == "done a.zip"
    assert dest.read_bytes() == PAYLOAD
    assert dl.fetch("https://example.invalid/a.zip", dest, good)[0] == "skip a.zip"
    assert server["get"] == 1


def test_a_hash_mismatch_stops_without_retrying_and_leaves_no_file(tmp_path, server):
    dest = tmp_path / "a.zip"
    with pytest.raises(dl.ChecksumError, match="SHA-256"):
        dl.fetch("https://example.invalid/a.zip", dest, "0" * 64)
    assert server["get"] == 1  # a checksum error is not retried
    assert list(tmp_path.iterdir()) == []  # neither the archive nor the .part file


def test_a_complete_but_different_local_copy_is_downloaded_again(tmp_path, server):
    dest = tmp_path / "a.zip"
    dest.write_bytes(b"X" * len(PAYLOAD))  # right size, wrong content
    assert (
        dl.fetch("https://example.invalid/a.zip", dest, hashlib.sha256(PAYLOAD).hexdigest())[0]
        == "done a.zip"
    )
    assert dest.read_bytes() == PAYLOAD


def test_main_passes_each_archive_its_hash(tmp_path, server, monkeypatch):
    monkeypatch.setattr(dl, "file_list", lambda: [("https://example.invalid/a.zip", "sub/a.zip")])
    monkeypatch.setitem(dl.SHA256, "a.zip", hashlib.sha256(PAYLOAD).hexdigest())
    dl.main(["--data", str(tmp_path)])
    assert (tmp_path / "sub" / "a.zip").read_bytes() == PAYLOAD
    monkeypatch.setitem(dl.SHA256, "a.zip", "f" * 64)
    with pytest.raises(dl.ChecksumError):
        dl.main(["--data", str(tmp_path)])  # the complete local copy no longer matches either
