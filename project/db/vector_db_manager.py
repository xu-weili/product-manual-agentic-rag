import config

from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from rag_agent.retrieval import source_filter
from rag_agent.retrieval_timing import TimedDenseEmbeddings, TimedSparseEmbeddings

class VectorDbManager:
    __client: QdrantClient

    __dense_embeddings: TimedDenseEmbeddings
    __sparse_embeddings: FastEmbedSparse
    def __init__(self):
        self.__client = QdrantClient(path=config.QDRANT_DB_PATH)

        self.__dense_embeddings = TimedDenseEmbeddings(OllamaEmbeddings(model=config.DENSE_MODEL, num_ctx=1024))
        self.__sparse_state = None
        if getattr(config, "SPARSE_IMPL", "fastembed") == "bigram_bm25":
            # 绑定集合时初始化统计，允许空库首次启动。
            self.__sparse_embeddings = None
        else:
            self.__sparse_embeddings = TimedSparseEmbeddings(FastEmbedSparse(model_name=config.SPARSE_MODEL))

    def _ensure_sparse_state(self, collection_name):
        if getattr(config, "SPARSE_IMPL", "fastembed") != "bigram_bm25":
            return
        if self.__sparse_state is None:
            from rag_agent.sparse_state import SparseState
            try:
                self.__sparse_state = SparseState(self.__client, collection_name, config.SPARSE_STATS_PATH,
                    db_path=config.QDRANT_DB_PATH, markdown_dir=config.MARKDOWN_DIR,
                    parent_dir=config.PARENT_STORE_PATH, reference_avgdl=config.SPARSE_REFERENCE_AVGDL)
            except Exception:
                self.__client.close()
                raise
            self.__sparse_embeddings = TimedSparseEmbeddings(self.__sparse_state.encoder)
        elif self.__sparse_state.collection != collection_name:
            raise ValueError("不同集合必须配置独立的BM25统计文件和管理器，不能共享同一统计。")

    def _dense_vector_size(self):
        return len(self.__dense_embeddings.embed_query("test"))

    @staticmethod
    def _collection_vector_size(collection_info):
        vectors_config = collection_info.config.params.vectors
        if hasattr(vectors_config, "size"):
            return vectors_config.size
        if isinstance(vectors_config, dict) and vectors_config:
            first_vector = next(iter(vectors_config.values()))
            return getattr(first_vector, "size", None)
        return None

    def create_collection(self, collection_name):
        self._ensure_sparse_state(collection_name)
        expected_size = self._dense_vector_size()
        if not self.__client.collection_exists(collection_name):
            print(f"Creating collection: {collection_name}...")
            self.__client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(size=expected_size, distance=qmodels.Distance.COSINE),
                sparse_vectors_config={config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams()},
            )
            print(f"✓ Collection created: {collection_name}")
        else:
            collection_info = self.__client.get_collection(collection_name)
            existing_size = self._collection_vector_size(collection_info)
            if existing_size and existing_size != expected_size:
                raise ValueError(
                    f"Qdrant collection '{collection_name}' has dense vector size "
                    f"{existing_size}, but '{config.DENSE_MODEL}' produces size "
                    f"{expected_size}. Clear and re-index the collection after "
                    "changing embedding models. 清理并重新索引集合后更改嵌入模型。"
                )
            print(f"✓ Collection already exists: {collection_name}")

    def clear_collection(self, collection_name):
        """清空集合记录，保留已打开的本地数据库。"""
        try:
            self._ensure_sparse_state(collection_name)
            if self.__sparse_state is not None:
                self.__sparse_state.clear()
                return
            if not self.__client.collection_exists(collection_name):
                raise RuntimeError(f"Collection '{collection_name}' does not exist.")
            self.__client.delete(
                collection_name=collection_name,
                points_selector=qmodels.Filter(),
                wait=True,
            )
            remaining = self.__client.count(collection_name, exact=True).count
            if remaining:
                raise RuntimeError(f"Collection '{collection_name}' still contains {remaining} points.")
        except Exception as exc:
            raise RuntimeError(f"Unable to clear Qdrant collection '{collection_name}'.") from exc

    def delete_collection(self, collection_name):
        """清理关联统计与生成文件后删除集合，失败时允许重试。"""
        try:
            self._ensure_sparse_state(collection_name)
            if self.__sparse_state is not None:
                # 复用清空流程处理统计和恢复记录。
                self.clear_collection(collection_name)
            if self.__client.collection_exists(collection_name):
                print(f"Removing existing Qdrant collection: {collection_name}")
                self.__client.delete_collection(collection_name)
                if self.__client.collection_exists(collection_name):
                    raise RuntimeError(f"Collection '{collection_name}' still exists after deletion.")
        except Exception as e:
            raise RuntimeError(f"Unable to delete Qdrant collection '{collection_name}'.") from e

    def record_sparse_documents(self, texts):
        """提交新增子块统计。"""
        if self.__sparse_state is not None and self.__sparse_state.active:
            return self.__sparse_state.commit_append()
        inner = getattr(self.__sparse_embeddings, "inner", None)
        recorder = getattr(inner, "record_documents", None)
        if recorder is None:
            return None
        texts = list(texts)
        if self.__sparse_state is not None and self.__sparse_state.count() != inner.n_docs + len(texts):
            raise RuntimeError("追加统计必须与实际新写入的子块数量一致。")
        try:
            result = recorder(texts, stats_path=config.SPARSE_STATS_PATH)
        except Exception:
            inner.blocked_reason = "统计提交失败，需回滚或恢复后再查询"
            raise
        inner.blocked_reason = ""
        return result

    def begin_sparse_update(self, collection_name, texts, ids, *, markdown_name, parent_ids):
        self._ensure_sparse_state(collection_name)
        if self.__sparse_state is not None:
            self.__sparse_state.begin_append(texts, ids, markdown_name=markdown_name, parent_ids=parent_ids)

    def abort_sparse_update(self):
        if self.__sparse_state is not None:
            self.__sparse_state.abort_append()

    def _document_delete_state(self, collection_name):
        self._ensure_sparse_state(collection_name)
        if self.__sparse_state is None:
            raise RuntimeError("当前索引未启用支持单文档删除的中文 BM25 状态管理。")
        return self.__sparse_state

    def document_points(self, collection_name, source, *, with_payload=False):
        """读取指定来源的子块 ID 和可选正文。"""
        self._document_delete_state(collection_name).ensure_ready()
        selection = source_filter({"allowed_sources": [source]})
        points = []
        offset = None
        while True:
            batch, offset = self.__client.scroll(
                collection_name, scroll_filter=selection, limit=128, offset=offset,
                with_payload=with_payload, with_vectors=False,
            )
            points.extend(batch)
            if offset is None:
                return points

    def pending_document_delete(self):
        if self.__sparse_state is not None:
            return self.__sparse_state.pending_document_delete()
        return None

    def delete_document(self, collection_name, source, point_ids, texts, *, markdown_name, parent_ids):
        state = self._document_delete_state(collection_name)
        state.delete_document(source, point_ids, texts, markdown_name=markdown_name, parent_ids=parent_ids)

    def resume_document_delete(self, collection_name, source, point_ids):
        self._document_delete_state(collection_name).resume_document_delete(source, point_ids)

    def get_collection(self, collection_name) -> QdrantVectorStore:
        try:
            self._ensure_sparse_state(collection_name)
            if self.__sparse_state is not None:
                self.__sparse_state.ensure_ready()
            return QdrantVectorStore(
                    client=self.__client,
                    collection_name=collection_name,
                    embedding=self.__dense_embeddings,
                    sparse_embedding=self.__sparse_embeddings,
                    retrieval_mode=RetrievalMode.HYBRID,
                    sparse_vector_name=config.SPARSE_VECTOR_NAME
                )
        except Exception as e:
            raise RuntimeError(f"Unable to initialize Qdrant collection '{collection_name}'.") from e
