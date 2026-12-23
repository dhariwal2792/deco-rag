"""Production PostgreSQL + pgvector + tsvector store with pre-retrieval SQL ACL filters."""

from __future__ import annotations

import json

import numpy as np

from decorag.schemas import (
    AccessControl,
    AuthorityTier,
    DocumentStatus,
    EvidenceChunk,
    EvidenceScope,
    RetrievedEvidence,
)
from decorag.storage.base import BaseVectorStore


class PgVectorStore(BaseVectorStore):
    """PostgreSQL + pgvector backend (requires optional `pgvector` extra & running Postgres)."""

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        self._database_url = database_url
        self._embedding_dim = embedding_dim
        self._conn = psycopg.connect(database_url, autocommit=True)
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        register_vector(self._conn)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        ddl = f"""
        CREATE TABLE IF NOT EXISTS evidence_chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            title TEXT NOT NULL,
            text TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            authority INTEGER NOT NULL,
            status TEXT NOT NULL,
            effective_date DATE NOT NULL,
            version TEXT NOT NULL,
            scope_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            tenant_id TEXT NOT NULL,
            allowed_roles TEXT[] NOT NULL,
            chunk_type TEXT NOT NULL DEFAULT 'prose',
            source_checksum TEXT NOT NULL DEFAULT '',
            metadata_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            embedding vector({self._embedding_dim}) NOT NULL,
            tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_acl ON evidence_chunks (tenant_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_roles ON evidence_chunks USING GIN (allowed_roles);
        CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON evidence_chunks USING GIN (tsv);
        """
        with self._conn.cursor() as cur:
            cur.execute(ddl)

    def clear(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE evidence_chunks;")

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM evidence_chunks;")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def add_chunks(self, chunks: list[EvidenceChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        sql = """
        INSERT INTO evidence_chunks (
            chunk_id, doc_id, title, text, chunk_index, authority, status,
            effective_date, version, scope_json, tenant_id, allowed_roles,
            chunk_type, source_checksum, metadata_json, embedding
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s,
            %s, %s, %s::jsonb, %s, %s,
            %s, %s, %s::jsonb, %s
        )
        ON CONFLICT (chunk_id) DO UPDATE SET
            text = EXCLUDED.text,
            authority = EXCLUDED.authority,
            status = EXCLUDED.status,
            effective_date = EXCLUDED.effective_date,
            version = EXCLUDED.version,
            scope_json = EXCLUDED.scope_json,
            source_checksum = EXCLUDED.source_checksum,
            embedding = EXCLUDED.embedding;
        """
        with self._conn.cursor() as cur:
            for ch, emb in zip(chunks, embeddings, strict=True):
                cur.execute(
                    sql,
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.title,
                        ch.text,
                        ch.chunk_index,
                        int(ch.authority),
                        ch.status.value,
                        ch.effective_date,
                        ch.version,
                        ch.scope.model_dump_json(),
                        ch.acl.tenant_id,
                        ch.acl.allowed_roles,
                        ch.chunk_type,
                        ch.source_checksum,
                        json.dumps(ch.metadata),
                        emb.tolist(),
                    ),
                )

    def dense_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        tenant_id: str | None = None,
        user_role: str | None = None,
        enforce_acl: bool = False,
    ) -> list[RetrievedEvidence]:
        where_clauses: list[str] = []
        params: list[object] = [query_embedding.tolist()]
        if enforce_acl:
            if tenant_id is not None:
                where_clauses.append("tenant_id = %s")
                params.append(tenant_id)
            if user_role is not None:
                where_clauses.append("%s = ANY(allowed_roles)")
                params.append(user_role)
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        params.append(query_embedding.tolist())
        params.append(top_k)
        sql = f"""
        SELECT chunk_id, doc_id, title, text, chunk_index, authority, status,
               effective_date, version, scope_json, tenant_id, allowed_roles,
               chunk_type, source_checksum, metadata_json,
               1 - (embedding <=> %s::vector) AS cosine_sim
        FROM evidence_chunks
        {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """
        results: list[RetrievedEvidence] = []
        with self._conn.cursor() as cur:
            cur.execute(sql, params)
            for rank, row in enumerate(cur.fetchall(), start=1):
                chunk = EvidenceChunk(
                    chunk_id=row[0],
                    doc_id=row[1],
                    title=row[2],
                    text=row[3],
                    chunk_index=row[4],
                    authority=AuthorityTier(row[5]),
                    status=DocumentStatus(row[6]),
                    effective_date=row[7],
                    version=row[8],
                    scope=EvidenceScope.model_validate(row[9]),
                    acl=AccessControl(tenant_id=row[10], allowed_roles=list(row[11])),
                    chunk_type=row[12],
                    source_checksum=row[13],
                    metadata=dict(row[14]),
                )
                sim = float(row[15])
                results.append(
                    RetrievedEvidence(
                        chunk=chunk,
                        score=sim,
                        dense_score=sim,
                        rank=rank,
                    )
                )
        return results
