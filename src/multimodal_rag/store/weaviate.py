"""Weaviate vector store for SupportChunk objects."""

import logging
from datetime import datetime
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

import weaviate
import weaviate.classes.config as wvc
from langchain_core.embeddings import Embeddings
from weaviate.auth import AuthApiKey
from weaviate.classes.query import Filter, MetadataQuery

from multimodal_rag.models.chunks import SourceType, SupportChunk
from multimodal_rag.store.embeddings import embed_texts

logger = logging.getLogger(__name__)

COLLECTION_NAME = "SupportChunk"
EXPECTED_PROPERTIES = {
    "text": "text",
    "source_type": "text",
    "source_url": "text",
    "source_name": "text",
    "timestamp_seconds": "int",
    "section_heading": "text",
    "url_hash": "text",
    "ingested_at": "date",
}

# Added for content sync (Epic 11). Optional: a collection without them is compatible,
# so the deployed app keeps working while the hosted schema is extended.
OPTIONAL_PROPERTIES = {
    "document_id": "text",
    "content_hash": "text",
    "image_url": "text",
    "source_lastmod": "date",
    "embedded_video_ids": "text[]",
}


class WeaviateStore:
    """Manages SupportChunk storage and retrieval in Weaviate."""

    _read_only = True  # fail closed if __init__ did not run

    def __init__(
        self,
        weaviate_url: str,
        embeddings: Embeddings,
        weaviate_mode: str = "local",
        weaviate_api_key: str = "",
        weaviate_tenant: str = "",
        allow_hosted_write: bool = False,
        grpc_port: int = 50051,
    ) -> None:
        self._embeddings = embeddings
        self._read_only = weaviate_mode == "cloud" and not allow_hosted_write
        self._tenant = weaviate_tenant.strip() or None
        try:
            parsed = urlparse(weaviate_url)
            if weaviate_mode == "cloud":
                if parsed.scheme != "https" or not parsed.hostname:
                    raise ValueError("cloud Weaviate URL must be an https URL")
                if not weaviate_api_key:
                    raise ValueError("Weaviate API key is required in cloud mode")
                self._client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=parsed.hostname,
                    auth_credentials=AuthApiKey(weaviate_api_key),
                )
            elif weaviate_mode == "local":
                if parsed.scheme != "http" or not parsed.hostname:
                    raise ValueError("local Weaviate URL must be an http URL")
                if parsed.hostname.endswith((".weaviate.cloud", ".weaviate.network")):
                    raise ValueError(
                        "local Weaviate points to a hosted endpoint; set "
                        "weaviate_mode='cloud' for a hosted URL"
                    )
                self._client = weaviate.connect_to_local(
                    host=parsed.hostname,
                    port=parsed.port or 8080,
                    grpc_port=grpc_port,
                )
            else:
                raise ValueError(f"Unsupported Weaviate mode: {weaviate_mode}")
        except ValueError:
            raise
        except Exception as exc:
            raise ConnectionError(
                f"Unable to connect to Weaviate ({weaviate_mode}) at "
                f"{weaviate_url}: {exc}"
            ) from exc

    @property
    def client(self) -> Any:
        """The underlying client, for exporting snapshots and reading the schema."""
        return self._client

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "WeaviateStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _require_writable(self, action: str) -> None:
        """Refuse writes to a hosted collection unless the caller opted in.

        Ingestion and the purge commands write to the local collection only; hosted
        content changes through the promotion step, which passes allow_hosted_write.
        """
        if self._read_only:
            raise PermissionError(
                f"Refusing to {action}: the target is the hosted Weaviate cluster."
                " Run against local Docker; hosted content is changed only by"
                " promotion."
            )

    def ensure_collection(self) -> None:
        """Create the SupportChunk collection if it doesn't exist."""
        self._require_writable("create or extend the collection")
        if self._client.collections.exists(COLLECTION_NAME):
            logger.info("Collection %s already exists", COLLECTION_NAME)
            return

        self._client.collections.create(
            name=COLLECTION_NAME,
            vector_config=wvc.Configure.Vectors.self_provided(),
            properties=[
                wvc.Property(name=name, data_type=wvc.DataType(data_type))
                for name, data_type in {
                    **EXPECTED_PROPERTIES,
                    **OPTIONAL_PROPERTIES,
                }.items()
            ],
        )
        logger.info("Created collection %s", COLLECTION_NAME)

    def missing_properties(self) -> list[str]:
        """The optional properties the collection does not have yet. Read-only."""
        have = {str(p.name) for p in self._collection().config.get().properties}
        return [name for name in OPTIONAL_PROPERTIES if name not in have]

    def extend_schema(self) -> list[str]:
        """Add every optional property the collection lacks, with its declared type.

        Properties are created here, never by a write, because Weaviate would guess a
        type (text for a date) that a populated collection cannot change. Weaviate
        cannot remove a property again. Returns the names added.
        """
        self._require_writable("extend the collection schema")
        collection = self._collection()
        added = []
        for name in self.missing_properties():
            collection.config.add_property(
                wvc.Property(
                    name=name, data_type=wvc.DataType(OPTIONAL_PROPERTIES[name])
                )
            )
            added.append(name)
        logger.info("Added properties %s to %s", added, COLLECTION_NAME)
        return added

    def update_metadata(self, updates: dict[str, dict[str, Any]]) -> int:
        """Change properties of existing objects by UUID, leaving text and vector alone.

        ``updates`` maps a UUID to only the properties to set. Returns how many objects
        were updated.
        """
        self._require_writable("update metadata")
        collection = self._collection()
        for uuid, properties in updates.items():
            props = {
                key: (value.isoformat() if isinstance(value, datetime) else value)
                for key, value in properties.items()
            }
            collection.data.update(uuid=uuid, properties=props)
        logger.info("Updated metadata of %d objects", len(updates))
        return len(updates)

    def _collection(self) -> Any:
        collection = self._client.collections.get(COLLECTION_NAME)
        tenant = getattr(self, "_tenant", None)
        return collection.with_tenant(tenant) if tenant else collection

    def validate_compatibility(self, expected_vector_dimension: int = 768) -> None:
        """Validate collection, schema, vectors, and read access before inference."""
        try:
            if not self._client.collections.exists(COLLECTION_NAME):
                raise ValueError(
                    f"Weaviate collection {COLLECTION_NAME} does not exist"
                )
            collection = self._collection()
            config = collection.config.get()
            actual = {
                str(prop.name): str(prop.data_type.value)
                for prop in config.properties
            }
            missing = sorted(set(EXPECTED_PROPERTIES) - set(actual))
            known = {**EXPECTED_PROPERTIES, **OPTIONAL_PROPERTIES}
            wrong_type = {
                name: f"expected {known[name]}, found {actual[name]}"
                for name in sorted(set(known) & set(actual))
                if actual[name] != known[name]
            }
            if missing or wrong_type:
                raise ValueError(
                    "Weaviate collection schema is incompatible: "
                    f"missing properties {missing}, wrong types {wrong_type}"
                )
            objects = collection.query.fetch_objects(limit=1, include_vector=True)
            if not objects.objects:
                raise ValueError(f"Weaviate collection {COLLECTION_NAME} is empty")
            vector = objects.objects[0].vector
            if isinstance(vector, dict):
                vector = vector.get("default")
            stored_dimension = len(vector) if vector is not None else 0
            if stored_dimension != expected_vector_dimension:
                raise ValueError(
                    "Weaviate vector dimension is incompatible: "
                    f"expected {expected_vector_dimension}, found {stored_dimension}"
                )
            query_vector = self._embed(["compatibility check"])[0]
            if len(query_vector) != stored_dimension:
                raise ValueError(
                    "Query embedding dimension is incompatible: "
                    f"expected {stored_dimension}, found {len(query_vector)}"
                )
            collection.aggregate.over_all(total_count=True)
        except ValueError:
            raise
        except Exception as exc:
            tenant = f" for tenant {self._tenant!r}" if self._tenant else ""
            raise ConnectionError(
                "Unable to validate Weaviate collection "
                f"{COLLECTION_NAME}{tenant}: {exc}"
            ) from exc

    def delete_by_source(self, source_url: str) -> int:
        """Delete all chunks matching source_url. Returns count deleted."""
        self._require_writable("delete chunks")
        collection = self._collection()
        result = collection.data.delete_many(
            where=Filter.by_property("source_url").equal(source_url)
        )
        deleted = result.successful if result else 0
        logger.info("Deleted %d chunks for source: %s", deleted, source_url)
        return deleted

    def delete_by_source_type(self, source_type: str) -> int:
        """Delete all chunks matching source_type ('video' or 'web'). Returns count."""
        self._require_writable("delete chunks")
        collection = self._collection()
        result = collection.data.delete_many(
            where=Filter.by_property("source_type").equal(source_type)
        )
        deleted = result.successful if result else 0
        logger.info("Deleted %d chunks of source_type '%s'", deleted, source_type)
        return deleted

    def delete_collection(self) -> None:
        """Delete the SupportChunk collection."""
        self._require_writable("delete the collection")
        if self._client.collections.exists(COLLECTION_NAME):
            self._client.collections.delete(COLLECTION_NAME)
            logger.info("Deleted collection %s", COLLECTION_NAME)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts, embeddings=self._embeddings)

    def add_chunks(self, chunks: list[SupportChunk]) -> int:
        """Add SupportChunks to Weaviate with embeddings. Returns count added."""
        self._require_writable("add chunks")
        if not chunks:
            return 0

        texts = [f"{c.source_name}: {c.text}" for c in chunks]
        vectors = self._embed(texts)

        collection = self._collection()
        added = 0

        with collection.batch.dynamic() as batch:
            for chunk, vector in zip(chunks, vectors):
                props = {
                    "text": chunk.text,
                    "source_type": chunk.source_type.value,
                    "source_url": chunk.source_url,
                    "source_name": chunk.source_name,
                    "timestamp_seconds": chunk.timestamp_seconds,
                    "section_heading": chunk.section_heading or "",
                    "url_hash": chunk.url_hash,
                    "document_id": chunk.document_id,
                    "content_hash": chunk.content_hash,
                    "source_lastmod": (
                        chunk.source_lastmod.isoformat()
                        if chunk.source_lastmod
                        else None
                    ),
                    "embedded_video_ids": chunk.embedded_video_ids,
                    "ingested_at": chunk.ingested_at.isoformat(),
                }
                batch.add_object(
                    properties=props,
                    vector=vector,
                    uuid=chunk.chunk_id,
                )
                added += 1

        # The batch never raises for a rejected object; it records it here.
        failed = list(collection.batch.failed_objects)
        if failed:
            raise RuntimeError(
                f"Weaviate rejected {len(failed)} of {added} chunks;"
                f" first error: {failed[0].message}"
            )
        logger.info("Added %d chunks to %s", added, COLLECTION_NAME)
        return added

    def read_objects(self) -> list[tuple[str, dict[str, Any], list[float]]]:
        """Every object as (uuid, properties, vector). Read-only."""
        out = []
        for obj in self._collection().iterator(include_vector=True):
            raw = obj.vector
            vector = raw["default"] if isinstance(raw, dict) else raw
            out.append((str(obj.uuid), dict(obj.properties), list(vector)))
        return out

    def put_objects(
        self, objects: list[tuple[str, dict[str, Any], list[float]]]
    ) -> int:
        """Write objects verbatim by explicit UUID, vectors included (a full replace).

        Used to copy a collection state as it is, so nothing is embedded here. Raises if
        Weaviate rejects any object.
        """
        self._require_writable("write objects")
        if not objects:
            return 0
        collection = self._collection()
        with collection.batch.dynamic() as batch:
            for uuid, properties, vector in objects:
                props = {
                    key: (value.isoformat() if isinstance(value, datetime) else value)
                    for key, value in properties.items()
                }
                batch.add_object(properties=props, vector=vector, uuid=uuid)
        failed = list(collection.batch.failed_objects)
        if failed:
            raise RuntimeError(
                f"Weaviate rejected {len(failed)} of {len(objects)} objects;"
                f" first error: {failed[0].message}"
            )
        logger.info("Wrote %d objects verbatim to %s", len(objects), COLLECTION_NAME)
        return len(objects)

    def delete_chunks(self, uuids: list[UUID]) -> int:
        """Delete chunks by UUID. A UUID that is already gone is not an error."""
        self._require_writable("delete chunks")
        collection = self._collection()
        deleted = sum(1 for uuid in uuids if collection.data.delete_by_id(uuid))
        logger.info("Deleted %d of %d chunks by id", deleted, len(uuids))
        return deleted

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """Search for similar chunks, returning properties + distance."""
        vectors = self._embed([query])
        if not vectors:
            return []

        collection = self._collection()
        response = collection.query.near_vector(
            near_vector=vectors[0],
            limit=top_k,
            return_metadata=MetadataQuery(distance=True),
        )

        results = []
        for obj in response.objects:
            props = dict(obj.properties)
            props["_distance"] = obj.metadata.distance if obj.metadata else None
            props["_uuid"] = str(obj.uuid)
            # Restore source_type as enum
            if "source_type" in props:
                props["source_type"] = SourceType(str(props["source_type"]))
            results.append(props)

        return results

    def fetch_texts(self, uuids: list[str]) -> dict[str, str]:
        """The text of those of these ids that exist, in one query. Read-only."""
        if not uuids:
            return {}
        response = self._collection().query.fetch_objects(
            filters=Filter.by_id().contains_any(uuids), limit=len(uuids)
        )
        return {
            str(obj.uuid): str(obj.properties.get("text", ""))
            for obj in response.objects
        }

    def count(self) -> int:
        """Return total number of objects in the collection."""
        collection = self._collection()
        result = collection.aggregate.over_all(total_count=True)
        return result.total_count or 0
