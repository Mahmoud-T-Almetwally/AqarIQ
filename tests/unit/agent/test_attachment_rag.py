"""Tests for the attachment → RAG path (semantic search over files).

Covers the fixes of 2026-12-06:

* resolved attachment descriptors reach the semantic_search tool through
  ``ToolContext.shared['attachments']`` (the API layer threads them);
* image attachments are read back (lake ``.gz`` keys decompressed;
  ``local://`` dev keys from the process registry), converted to
  ``inline_data`` parts (downscaled, base64), and embedded together
  with the query text — the multimodal seam Agent-Core §8 promised;
* non-image files (PDF/WebP) are skipped without failing the turn;
* storage or embedding trouble degrades to text-only embedding.
"""

from __future__ import annotations

import base64
import gzip
from typing import Any

from src.agent.tools.base import ToolContext
from src.agent.tools.semantic_search import (
    QueryEmbedder,
    _attachment_parts,
    _EXT_TO_MIME,
    _read_attachment_bytes,
    hybrid_search,
)
from src.core.config import MAX_CHAT_ATTACHMENTS


class _FakeStorage:
    """Lake stand-in with the StorageClient's read surface."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def get_bytes_gz(self, key: str) -> bytes | None:
        raw = self.objects.get(key)
        return None if raw is None else gzip.decompress(raw)

    async def put_bytes_gz(self, key: str, body: bytes, **_: Any) -> bytes:
        compressed = gzip.compress(body)
        self.objects[key] = compressed
        return compressed


class _FakeEmbeddingClient:
    """Captures the request payload; answers a fixed 768-dim vector."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self.model = "gemini-embedding-2"
        self.dimensions = 768

    async def batch_embed(self, requests: list[dict[str, Any]]):
        from src.etl.embedder import BatchEmbedResult

        self.calls.append(requests[0]["content"]["parts"])
        return BatchEmbedResult(
            vectors=[[0.1] * 768],
            prompt_tokens=10,
            text_tokens=10,
            image_tokens=0,
        )


def _context(storage: Any = None, shared: dict[str, Any] | None = None) -> ToolContext:
    merged = {"storage": storage, "attachments": []}
    merged.update(shared or {})
    return ToolContext(
        session_factory=None,
        settings=None,
        shared=merged,
    )


def _png_bytes() -> bytes:
    # A minimal real PNG (1×1) so Pillow (when present) accepts it and
    # the magic-byte path recognizes it without Pillow.
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4"
        "nGNgYGBgAAAABQABh6FO1AAAAABJRU5ErkJggg=="
    )


class TestImagePart:
    def test_png_bytes_become_inline_part(self):
        part = QueryEmbedder.image_part(_png_bytes(), mime_type="image/png")
        assert part is not None
        assert part["inline_data"]["mime_type"] == "image/png"
        # base64 payload decodes to image bytes
        decoded = base64.b64decode(part["inline_data"]["data"])
        assert len(decoded) > 0

    def test_rejects_webp(self):
        # The embedding API accepts PNG/JPEG only.
        assert (
            QueryEmbedder.image_part(b"RIFF....WEBP", mime_type="image/webp")
            is None
        )

    def test_rejects_corrupt_payload(self):
        assert (
            QueryEmbedder.image_part(b"\x00" * 64, mime_type="image/jpeg")
            is None
        )


class TestAttachmentReader:
    async def test_lake_key_reads_and_decompresses(self):
        storage = _FakeStorage()
        body = _png_bytes()
        await storage.put_bytes_gz("chat/u1/abc.png.gz", body)
        context = _context(storage=storage)
        assert await _read_attachment_bytes(context, "chat/u1/abc.png.gz") == body

    async def test_local_key_reads_registry(self):
        from src.api.chat import _LOCAL_UPLOADS

        body = _png_bytes()
        ticket = "localticket12345"
        _LOCAL_UPLOADS[ticket] = {"ext": ".png", "size": len(body), "body": body}
        try:
            context = _context(storage=None)
            assert (
                await _read_attachment_bytes(
                    context, f"local://{ticket}.png"
                )
                == body
            )
        finally:
            _LOCAL_UPLOADS.pop(ticket, None)

    async def test_missing_lake_object_returns_none(self):
        context = _context(storage=_FakeStorage())
        assert await _read_attachment_bytes(context, "chat/u1/nope.png.gz") is None


class TestAttachmentParts:
    async def test_image_attachments_become_parts(self):
        storage = _FakeStorage()
        body = _png_bytes()
        await storage.put_bytes_gz("chat/u1/a.png.gz", body)
        await storage.put_bytes_gz("chat/u1/b.jpg.gz", body)
        context = _context(storage=storage)
        embedder = QueryEmbedder(None)
        parts = await _attachment_parts(
            context,
            embedder,
            [
                {"key": "chat/u1/a.png.gz", "ext": ".png", "compressed": True},
                {"key": "chat/u1/b.jpg.gz", "ext": ".jpg", "compressed": True},
            ],
        )
        assert len(parts) == 2
        assert parts[0]["inline_data"]["mime_type"] == "image/png"
        assert parts[1]["inline_data"]["mime_type"] == "jpeg" or \
            parts[1]["inline_data"]["mime_type"] == "image/jpeg"

    async def test_pdf_and_webp_skipped(self):
        context = _context(storage=_FakeStorage())
        parts = await _attachment_parts(
            context,
            QueryEmbedder(None),
            [
                {"key": "chat/u1/doc.pdf.gz", "ext": ".pdf", "compressed": True},
                {"key": "chat/u1/img.webp.gz", "ext": ".webp", "compressed": True},
            ],
        )
        assert parts == []

    async def test_cap_at_max_image_parts(self):
        storage = _FakeStorage()
        body = _png_bytes()
        descriptors = []
        for i in range(MAX_CHAT_ATTACHMENTS + 2):
            key = f"chat/u1/f{i}.png.gz"
            await storage.put_bytes_gz(key, body)
            descriptors.append({"key": key, "ext": ".png"})
        parts = await _attachment_parts(
            _context(storage=storage), QueryEmbedder(None), descriptors
        )
        assert len(parts) == QueryEmbedder.MAX_IMAGE_PARTS

    async def test_storage_none_degrades_to_empty(self):
        # No storage configured and a lake-style key: skipped, not raised.
        parts = await _attachment_parts(
            _context(storage=None),
            QueryEmbedder(None),
            [{"key": "chat/u1/a.png.gz", "ext": ".png"}],
        )
        assert parts == []


class TestHybridSearchEmbedsAttachments:
    async def test_attachments_ride_the_embedding_call(self):
        """The end-to-end seam: query text + inline image parts in ONE
        batchEmbedContents request, vector leg enabled."""
        from unittest.mock import patch

        storage = _FakeStorage()
        body = _png_bytes()
        await storage.put_bytes_gz("chat/u1/photo.png.gz", body)
        client = _FakeEmbeddingClient()
        embedder = QueryEmbedder(client)  # type: ignore[arg-type]

        context = _context(storage=storage)
        with patch(
            "src.agent.tools.semantic_search.build_semantic_candidates_select"
        ) as text_select, patch(
            "src.agent.tools.semantic_search.build_semantic_vector_select"
        ) as vector_select, patch(
            "src.agent.tools.semantic_search.reciprocal_rank_fusion",
            return_value=[(1, 0.9)],
        ):
            text_select.return_value = None
            vector_select.return_value = None

            class _Result:
                def __init__(self, rows):
                    self._rows = rows

                def all(self):
                    return self._rows

            class _Session:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def execute(self, stmt):
                    # First call: text leg (no rows); second: vector leg.
                    if text_select.call_count and not vector_select.called:
                        return _Result([])
                    return _Result([])

            context = _context(storage=storage)
            object.__setattr__(context, "session_factory", lambda: _Session())

            result = await hybrid_search(
                context,
                "units like this",
                embedder=embedder,
                attachments=[
                    {"key": "chat/u1/photo.png.gz", "ext": ".png"}
                ],
            )

        # The embedding call carried the text part AND the image part.
        assert len(client.calls) == 1
        parts = client.calls[0]
        assert parts[0] == {"text": "units like this"}
        assert len(parts) == 2
        assert "inline_data" in parts[1]
        # The result reports both embed legs.
        assert result["embed"]["images"] == 1
        assert result["embed"]["text"] is True


class TestExtToMimeTable:
    def test_covers_jpeg_jpg_png_only(self):
        assert _EXT_TO_MIME[".jpg"] == "image/jpeg"
        assert _EXT_TO_MIME[".jpeg"] == "image/jpeg"
        assert _EXT_TO_MIME[".png"] == "image/png"
        assert ".pdf" not in _EXT_TO_MIME
        assert ".webp" not in _EXT_TO_MIME


__all__ = [
    "TestAttachmentParts",
    "TestAttachmentReader",
    "TestExtToMimeTable",
    "TestHybridSearchEmbedsAttachments",
    "TestImagePart",
]
