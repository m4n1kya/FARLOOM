"""Unit tests for SQLite-backed DocumentStore."""

from __future__ import annotations

from pathlib import Path

from graphrag_knowledge_engine.models import Chunk, Document, Triple
from graphrag_knowledge_engine.store.documents import DocumentStore


def test_get_chunks_handles_large_batches_and_duplicates(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "store.sqlite")
    try:
        chunks = [
            Chunk(
                chunk_id=f"doc1:{i:04d}",
                doc_id="doc1",
                text=f"Chunk payload {i}",
                source="big.md",
                page=None,
                section="Sec",
                position=i,
                strategy="heading",
            )
            for i in range(1200)
        ]
        doc = Document(
            doc_id="doc1",
            source="big.md",
            title="Big Doc",
            fmt="markdown",
            num_chunks=len(chunks),
        )
        store.upsert_document(doc, chunks)

        ids = [c.chunk_id for c in chunks] + [chunks[0].chunk_id, "missing-id"]
        fetched = store.get_chunks(ids)
        assert len(fetched) == 1200
        assert fetched["doc1:0000"].text == "Chunk payload 0"
        assert fetched["doc1:1199"].text == "Chunk payload 1199"
        assert store.get_chunks([]) == {}
    finally:
        store.close()


def test_delete_document_cascades_triples_and_mentions(tmp_path: Path) -> None:
    store = DocumentStore(tmp_path / "cascade.sqlite")
    try:
        chunk = Chunk(
            chunk_id="d1:0000",
            doc_id="d1",
            text="Helios Sync runs on Meridian.",
            source="helios.md",
            page=None,
            section=None,
            position=0,
            strategy="recursive",
        )
        doc = Document(
            doc_id="d1",
            source="helios.md",
            title="Helios",
            fmt="markdown",
            num_chunks=1,
        )
        store.upsert_document(doc, [chunk])
        store.add_triples(
            [Triple(subject="Helios Sync", relation="runs_on", obj="Meridian", chunk_id="d1:0000", doc_id="d1")]
        )
        store.add_mentions([("Helios Sync", "d1:0000")])

        assert len(store.all_triples()) == 1
        assert len(store.all_mentions()) == 1

        assert store.delete_document("helios.md") is True
        assert store.delete_document("helios.md") is False
        assert store.all_chunks() == []
        assert store.all_triples() == []
        assert store.all_mentions() == []
    finally:
        store.close()
