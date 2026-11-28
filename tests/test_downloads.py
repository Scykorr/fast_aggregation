import logging
import zipfile
from pathlib import Path

import pytest

from fast_aggregation.errors import RuntimeError_
from fast_aggregation.runtime.downloads import (
    ensure_runtime,
    executable,
    extract_archive,
    fetch_required_runtimes,
    required_runtime_names,
    runtime_folder_name,
)
from fast_aggregation.runtime.processes import reap_orphaned_servers


def _zip_with_binaries(path: Path, prefix: str = "") -> None:
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr(prefix + "ggml-rpc-server.exe", b"rpc")
        bundle.writestr(prefix + "llama-server.exe", b"srv")


def test_extract_finds_nested_windows_binaries(tmp_path: Path):
    archive = tmp_path / "llama.zip"
    _zip_with_binaries(archive, prefix="build/")
    dest = tmp_path / "out"
    extract_archive(archive, dest)
    assert executable(dest, "Windows", "rpc").read_bytes() == b"rpc"
    assert executable(dest, "Windows", "server").name == "llama-server.exe"


def test_extract_rejects_zip_slip(tmp_path: Path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../evil.txt", b"nope")
    with pytest.raises(RuntimeError_):
        extract_archive(archive, tmp_path / "out")
    assert not (tmp_path.parent / "evil.txt").exists()


def test_staged_zip_is_not_the_extract_directory(tmp_path: Path):
    asset = "llama-b12359-bin-win-cuda-13.5-x64.zip"
    folder = tmp_path / "b12359"
    folder.mkdir()
    archive = folder / asset
    _zip_with_binaries(archive)
    result = ensure_runtime("b12359", "Windows", "x64", "cuda", tmp_path, role="rpc", cuda_build="13.5")
    assert result.name == runtime_folder_name(asset)
    assert result.is_dir()
    assert archive.is_file()
    assert executable(result, "Windows", "rpc").is_file()


def test_missing_runtime_names_the_folder_and_cudart(tmp_path: Path):
    with pytest.raises(RuntimeError_, match="cudart-llama-bin-win-cuda-13.5-x64.zip"):
        ensure_runtime("b12359", "Windows", "x64", "cuda", tmp_path, role="rpc", cuda_build="13.5")


def test_ensure_runtime_uses_downloader_once(tmp_path: Path):
    calls: list[str] = []

    def download(url: str, dest: Path) -> None:
        calls.append(url)
        _zip_with_binaries(dest)

    folder = ensure_runtime(
        "b12359",
        "Windows",
        "x64",
        "vulkan",
        tmp_path,
        role="rpc",
        downloader=download,
        allow_download=True,
    )
    again = ensure_runtime(
        "b12359",
        "Windows",
        "x64",
        "vulkan",
        tmp_path,
        role="server",
        downloader=download,
        allow_download=True,
    )
    assert folder == again
    assert len(calls) == 1
    assert calls[0].endswith("llama-b12359-bin-win-vulkan-x64.zip")
    assert executable(folder, "Windows", "rpc").is_file()


def test_required_archives_name_cpu_cuda_and_cudart():
    rows = required_runtime_names(
        "b12359",
        "Windows",
        "x64",
        include_server=True,
        rpc_backend="cuda",
        cuda_build="12.4",
    )
    names = [name for name, _purpose in rows]
    assert names == [
        "llama-b12359-bin-win-cpu-x64.zip",
        "llama-b12359-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]


def test_fetch_required_runtimes_downloads_only_the_machine_set(tmp_path: Path):
    calls: list[str] = []

    def download(url: str, dest: Path) -> None:
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"zip")

    saved = fetch_required_runtimes(
        tmp_path,
        "b12359",
        "Windows",
        "x64",
        include_server=True,
        rpc_backend="cuda",
        cuda_build="12.4",
        downloader=download,
    )
    assert [path.name for path in saved] == [
        "llama-b12359-bin-win-cpu-x64.zip",
        "llama-b12359-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]
    assert all(url.startswith("https://github.com/ggml-org/llama.cpp/releases/download/b12359/") for url in calls)
    again = fetch_required_runtimes(
        tmp_path,
        "b12359",
        "Windows",
        "x64",
        include_server=True,
        rpc_backend="cuda",
        cuda_build="12.4",
        downloader=download,
    )
    assert len(again) == 3
    assert len(calls) == 3


def test_runtimes_fetch_command_downloads_the_windows_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    def download(url: str, dest: Path) -> None:
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"zip")

    monkeypatch.setattr("fast_aggregation.runtime.downloads.default_downloader", download)
    monkeypatch.setattr("fast_aggregation.cli.platform.system", lambda: "Windows")
    monkeypatch.setattr("fast_aggregation.cli.platform.machine", lambda: "AMD64")
    from fast_aggregation.cli import main

    code = main(
        [
            "runtimes",
            "fetch",
            "--data-dir",
            str(tmp_path),
            "--release",
            "b12359",
            "--backend",
            "cuda",
            "--cuda-build",
            "12.4",
        ]
    )
    assert code == 0
    names = [url.rsplit("/", 1)[-1] for url in calls]
    assert names == [
        "llama-b12359-bin-win-cpu-x64.zip",
        "llama-b12359-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]
    script = Path("scripts/fetch-runtimes.ps1").read_text(encoding="utf-8")
    assert "runtimes" in script and "fetch" in script


def test_reap_kills_only_runtime_servers_under_the_data_folder(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    root = tmp_path / "runtimes"
    ours = root / "b12359"
    ours.mkdir(parents=True)
    killed: list[int] = []
    listing = [
        (11, str(ours / "llama-server.exe")),
        (12, str(ours / "ggml-rpc-server.exe")),
        (13, str(tmp_path / "other" / "llama-server.exe")),
        (14, str(ours / "python.exe")),
    ]
    with caplog.at_level(logging.INFO, logger="fast_aggregation"):
        stopped = reap_orphaned_servers(root, listing=lambda: listing, kill=killed.append)
    assert stopped == [11, 12]
    assert killed == [11, 12]
    assert "pid 11" in caplog.text
    assert "pid 12" in caplog.text
