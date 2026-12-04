from fast_aggregation.node.service import endpoint_from_log

import struct
from pathlib import Path

import pytest

from fast_aggregation.cluster.fit import GGUFParseError, estimate_need, kv_bytes_per_token, read_gguf_metadata


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _string(key) + struct.pack("<I", vtype) + payload


def _header(pairs: list[bytes]) -> bytes:
    blob = bytearray(b"GGUF")
    blob += struct.pack("<I", 3)
    blob += struct.pack("<Q", 0)
    blob += struct.pack("<Q", len(pairs))
    for pair in pairs:
        blob += pair
    return bytes(blob)


def test_header_parses_bool_signed_ints_uint64_and_arrays(tmp_path: Path):
    scores = struct.pack("<3f", 0.1, 0.2, 0.3)
    blob = _header(
        [
            _kv("llama.flag", 7, b"\x01"),
            _kv("llama.neg", 5, struct.pack("<i", -2)),
            _kv("llama.big", 10, struct.pack("<Q", 2**40)),
            _kv("llama.tokenizer.ggml.tokens", 9, struct.pack("<I", 8) + struct.pack("<Q", 2) + _string("да") + _string("нет")),
            _kv("llama.tokenizer.ggml.scores", 9, struct.pack("<I", 6) + struct.pack("<Q", 3) + scores),
            _kv("qwen3.attention.key_length", 4, struct.pack("<I", 256)),
            _kv("qwen3.attention.value_length", 4, struct.pack("<I", 256)),
            _kv("qwen3.embedding_length", 4, struct.pack("<I", 4096)),
            _kv("qwen3.attention.head_count", 4, struct.pack("<I", 32)),
            _kv("qwen3.block_count", 4, struct.pack("<I", 4)),
        ]
    )
    path = tmp_path / "mixed.gguf"
    path.write_bytes(blob)
    meta = read_gguf_metadata(path)
    assert meta["block_count"] == 4
    assert meta["key_length"] == 256
    assert meta["embedding_length"] == 4096
    assert meta["head_count"] == 32
    need = estimate_need(str(path), ctx_size=1, parallel=1)
    assert need is not None
    # head_dim из key_length, а не 4096/32.
    fallback = 4 * 1 * 32 * (4096 / 32) * 4 / (1024 * 1024)
    assert need.kv_mb != pytest.approx(fallback)


def test_huge_string_length_is_rejected(tmp_path: Path):
    blob = bytearray(b"GGUF")
    blob += struct.pack("<I", 3)
    blob += struct.pack("<Q", 0)
    blob += struct.pack("<Q", 1)
    blob += struct.pack("<Q", 20_000_000)
    path = tmp_path / "corrupt.gguf"
    path.write_bytes(blob)
    with pytest.raises(GGUFParseError, match="16 МиБ"):
        read_gguf_metadata(path)


def test_metadata_does_not_read_the_whole_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    blob = _header([_kv("llama.block_count", 4, struct.pack("<I", 4))])
    path = tmp_path / "padded.gguf"
    path.write_bytes(blob)
    with path.open("ab") as handle:
        handle.seek(64 * 1024 * 1024)
        handle.write(b"\0")

    def fail_read_bytes(self):
        raise AssertionError("весь файл читать нельзя")

    monkeypatch.setattr(Path, "read_bytes", fail_read_bytes)
    assert read_gguf_metadata(path)["block_count"] == 4
    assert path.stat().st_size > len(blob)


def test_large_fixed_array_is_skipped(tmp_path: Path):
    count = 200_000
    blob = _header(
        [
            _kv("llama.tokenizer.ggml.scores", 9, struct.pack("<I", 4) + struct.pack("<Q", count)),
            _kv("llama.block_count", 4, struct.pack("<I", 7)),
        ]
    )
    # Массив uint32 не записан целиком: после объявления длины сразу следующий ключ не сойдётся,
    # поэтому дописываем нули нужного размера и ключ после них.
    array_bytes = b"\0" * (count * 4)
    key = _kv("llama.block_count", 4, struct.pack("<I", 7))
    # Пересобираем: первый kv без второго, потом байты массива, потом ключ.
    first = _kv("llama.tokenizer.ggml.scores", 9, struct.pack("<I", 4) + struct.pack("<Q", count))
    path = tmp_path / "wide.gguf"
    path.write_bytes(_header([first]) + array_bytes + key)
    # Заголовок уже включил оба ключа в счётчик. Перепишем счётчик на 2.
    raw = bytearray(path.read_bytes())
    # kv count sits at offset 4+4+8 = 16
    raw[16:24] = struct.pack("<Q", 2)
    path.write_bytes(raw)
    assert read_gguf_metadata(path)["block_count"] == 7


def test_kv_q8_is_about_half_of_f16():
    meta = {"block_count": 64, "head_count": 40, "head_count_kv": 8, "key_length": 128, "value_length": 128, "embedding_length": 5120}
    full = kv_bytes_per_token(meta, "f16")
    compact = kv_bytes_per_token(meta, "q8_0")
    assert full == 64 * 8 * (128 + 128) * 2
    assert compact * 2 == full


def test_prompt_cache_is_added_when_missing():
    from fast_aggregation.coordinator.app import _with_prompt_cache

    raw = _with_prompt_cache(b'{"messages":[{"role":"user","content":"hi"}]}')
    assert b'"cache_prompt": true' in raw or b'"cache_prompt":true' in raw


def test_pairing_qr_svg_is_black_on_a_white_square():
    import re

    from fast_aggregation.coordinator.service import pairing_qr_svg

    svg = pairing_qr_svg("fastagg://192.168.2.102:47080?code=Q9TD93RU&fp=aa")
    assert 'fill="#fff"' in svg
    assert 'stroke="#000"' in svg or 'fill="#000"' in svg
    assert 'fill="none"' not in svg
    width = int(re.search(r'width="(\d+)"', svg).group(1))
    assert 220 <= width <= 260
    # Белый прямоугольник покрывает код и тихую зону: рисунок модулей начинается с M4.
    assert "M4 " in svg


def test_rpc_log_endpoint_is_reported():
    lines = ["hello", "Starting RPC server v1.0.0 endpoint : 192.168.56.1:50160"]
    assert endpoint_from_log(lines) == "192.168.56.1:50160"
