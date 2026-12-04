"""0.8.0: очередь, документы, ключи, квант, пробуждение, сравнение режимов, выпуск по тегу."""

from __future__ import annotations

import io
import threading
import zipfile
from xml.etree import ElementTree as ET

from fastapi.testclient import TestClient

from fast_aggregation.api.queue import GenerationQueue
from fast_aggregation.cluster.apikeys import match_key, new_key
from fast_aggregation.cluster.documents import chunk_document, citation_block, extract_text, top_chunks
from fast_aggregation.cluster.modebench import compare_modes
from fast_aggregation.cluster.quants import suggest_quants
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.release_pick import choose_artifact
from fast_aggregation.cluster.wol import magic_packet, normalize_mac
from fast_aggregation.coordinator.app import create_coordinator_app
from fast_aggregation.coordinator.service import CoordinatorService


def test_queue_lets_the_new_client_ahead_of_a_repeat():
    gate = GenerationQueue(limit=1, max_waiting=4)
    assert gate.acquire("alice")
    order = []

    def run(name: str) -> None:
        assert gate.acquire(name)
        order.append(name)
        gate.release(name)

    bob = threading.Thread(target=run, args=("bob",))
    bob.start()
    deadline = 0
    while gate.waiting < 1 and deadline < 50:
        deadline += 1
        threading.Event().wait(0.02)
    again = threading.Thread(target=run, args=("alice",))
    again.start()
    deadline = 0
    while gate.waiting < 2 and deadline < 50:
        deadline += 1
        threading.Event().wait(0.02)
    gate.release("alice")
    bob.join(timeout=2)
    again.join(timeout=2)
    assert order[0] == "bob"
    snap = gate.snapshot()
    assert snap["active"] == 0


def test_release_pick_skips_the_tag_rebuild():
    picked = choose_artifact(
        [
            {
                "id": 2,
                "head_branch": "v0.8.0",
                "conclusion": "success",
                "status": "completed",
                "artifacts": [{"name": "fastagg-setup-0.8.0-b2"}],
            },
            {
                "id": 30,
                "head_branch": "cursor/lan-llm-mvp-7fd0",
                "conclusion": "success",
                "status": "completed",
                "artifacts": [
                    {"name": "fastagg-setup-cuda-0.8.0-b30"},
                    {"name": "fastagg-setup-0.8.0-b30"},
                ],
            },
        ],
        tag="v0.8.0",
    )
    assert picked["name"] == "fastagg-setup-0.8.0-b30"
    assert picked["run_id"] == 30


def test_documents_extract_chunk_and_cite():
    text = extract_text("note.txt", "Альфа бета".encode())
    assert text[0]["page"] == 1
    md = extract_text("note.md", b"# Title")
    assert "Title" in md[0]["text"]
    pdf = extract_text("scan.pdf", b"BT (Hello page) Tj ET")
    assert "Hello page" in pdf[0]["text"]
    xml = (
        "<?xml version='1.0' encoding='UTF-8'?>"
        "<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>"
        "<w:p><w:r><w:t>Первая</w:t></w:r><w:r><w:br w:type='page'/></w:r></w:p>"
        "<w:p><w:r><w:t>Вторая</w:t></w:r></w:p>"
        "</w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("word/document.xml", xml)
    pages = extract_text("book.docx", buf.getvalue())
    assert pages[0]["text"] == "Первая"
    assert pages[1]["text"] == "Вторая"
    chunks = chunk_document("book.docx", pages, size=100, overlap=0)
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    top = top_chunks([0.0, 1.0], chunks, vectors, k=1)
    assert top[0]["text"] == "Вторая"
    assert "book.docx, стр. 2" in citation_block(top)
    ET.fromstring(xml)


def test_quant_prefers_the_largest_that_fits():
    files = [
        {"name": "qwen-7b-q4_k_m.gguf", "size_mib": 4400},
        {"name": "qwen-7b-q5_k_m.gguf", "size_mib": 5100},
        {"name": "qwen-7b-q8_0.gguf", "size_mib": 7700},
    ]
    both = suggest_quants(files, usable_mib=12000)[0]
    assert both["bucket"] == "Q8"
    tight = suggest_quants(files, usable_mib=6000)[0]
    assert tight["bucket"] == "Q5"
    assert tight["max_context"] > 0


def test_magic_packet_and_first_mac_sticks(tmp_path):
    packet = magic_packet("AA-BB-CC-DD-EE-FF")
    assert len(packet) == 102
    assert packet[:6] == b"\xff" * 6
    assert normalize_mac("00:00:00:00:00:00") == ""
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.registry.upsert_details("n1", name="DOD-TC1", host="10.32.237.50", http_port=47000, mac="aa:bb:cc:dd:ee:ff")
    service.registry.upsert_details("n1", mac="11:22:33:44:55:66", seen=False)
    assert service.registry.get("n1").mac == "aa:bb:cc:dd:ee:ff"
    sent = {}

    def fake_send(mac, broadcast="255.255.255.255", port=9):
        sent["mac"] = mac

    import fast_aggregation.cluster.wol as wol

    wol.send_magic = fake_send
    first = service.wake_node("n1")
    second = service.wake_node("n1", automatic=True)
    assert first["sent"] is True and sent["mac"] == "aa:bb:cc:dd:ee:ff"
    assert second["sent"] is False


def test_slow_link_prefers_replica():
    result = compare_modes(single_tps=40, single_ttft_ms=300, link_mbps=1, embd=4096, nodes=3, replica_possible=True)
    assert result["winner"] == "replica"
    assert result["split"]["tps"] < result["replica"]["tps"]
    forced = compare_modes(single_tps=40, single_ttft_ms=300, link_mbps=100, embd=4096, nodes=3, replica_possible=False)
    assert forced["winner"] == "split"


def test_api_key_roundtrip_and_document_route(tmp_path):
    raw, record = new_key("ноутбук")
    assert match_key([record], raw)["name"] == "ноутбук"
    assert match_key([record], "fa-nope") is None
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service._embedder = lambda texts: [[float(len(text)), 1.0] for text in texts]
    service._reranker = lambda query, docs: {"results": [{"index": 0, "relevance_score": 0.8}]}
    app = create_coordinator_app(service)
    with TestClient(app) as client:
        created = client.post("/api/keys", json={"name": "ноутбук"})
        assert created.status_code == 200
        secret = created.json()["key"]
        assert client.get("/v1/models", headers={"Authorization": f"Bearer {secret}"}).status_code == 200
        assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
        uploaded = client.post("/api/documents", content="Секретный абзац про кластер".encode(), headers={"X-File-Name": "note.txt"})
        assert uploaded.status_code == 200, uploaded.text
        context = client.post("/api/documents/context", json={"query": "кластер"})
        assert context.status_code == 200
        assert "note.txt" in context.json()["prompt"]
        listed = client.get("/api/keys").json()["keys"]
        revoked = client.delete(f"/api/keys/{listed[0]['id']}")
        assert revoked.json()["keys"] == []


def test_page_keeps_code_copy_off_the_first_line():
    from pathlib import Path

    html = Path("src/fast_aggregation/web/index.html").read_text(encoding="utf-8")
    assert "code-head" in html
    assert "data-copy-code" in html
    assert "Разбудить" in html
    assert "Сравнить разделение и копии" in html
    assert "paintMessages" in html
    assert "http://" not in html.lower()
