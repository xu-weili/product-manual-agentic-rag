"""持久化知识库写入意图。

中断后回滚未提交的上传，继续完成已确认的删除。适用于本地单写入进程。"""
import json
import logging
from pathlib import Path

from qdrant_client.http import models as qm
from . import sparse_bigram as sparse
from .retrieval import source_filter


class SparseState:
    def __init__(self, client, collection, stats_path, *, db_path, markdown_dir, parent_dir, reference_avgdl):
        self.client, self.collection = client, collection
        self.path = Path(stats_path)
        self.pending_path = self.path.with_name(self.path.name + ".pending.json")
        self.markdown_dir, self.parent_dir = Path(markdown_dir), Path(parent_dir)
        self.namespace = dict(database=str(Path(db_path).resolve()), collection=collection,
                              markdown=str(self.markdown_dir.resolve()), parents=str(self.parent_dir.resolve()))
        self.reference_avgdl = reference_avgdl
        self.encoder = None
        self.active = None
        if self.pending_path.exists():
            self._recover()
        count = self.count()
        stats = self._disk_state()
        if stats is None:
            if count:
                raise RuntimeError("SPARSE_STATS_MISSING: 已有非空索引缺少统计文件，请恢复匹配的统计备份或显式重建稀疏索引；不会使用空统计。")
            stats = sparse.build_stats([], reference_avgdl=reference_avgdl)
        if stats["n_docs"] != count:
            raise RuntimeError(f"SPARSE_STATS_MISMATCH: 索引有{count}条，统计有{stats['n_docs']}条；请恢复匹配状态或显式重建。")
        self.encoder = sparse.BigramBm25Embeddings(stats=stats, stats_path=self.path)

    def count(self, ids=None):
        if not self.client.collection_exists(self.collection):
            return 0
        query_filter = qm.Filter(must=[qm.HasIdCondition(has_id=ids)]) if ids is not None else None
        return self.client.count(self.collection, count_filter=query_filter, exact=True).count

    def _disk_state(self):
        if not self.path.exists():
            return None
        try:
            return sparse.normalize_stats(json.loads(self.path.read_text(encoding="utf-8")))
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("SPARSE_STATS_INVALID: 统计文件无效，请恢复匹配备份或显式重建。") from exc

    def _read_intent(self):
        value = json.loads(self.pending_path.read_text(encoding="utf-8"))
        if (value.get("format") != 1 or value.get("namespace") != self.namespace
                or value.get("operation") not in ("append", "clear", "delete_document")):
            raise RuntimeError("SPARSE_RECOVERY_INVALID: 写入意图与当前知识库不匹配，不会操作其他路径。")
        sparse.normalize_stats(value["before"])
        sparse.normalize_stats(value["after"])
        return value

    @staticmethod
    def _filename(value):
        if not isinstance(value, str) or not value or value in (".", "..") or any(c in value for c in ("/", "\\", ":", "\0")):
            raise ValueError("Invalid recovery artifact name")
        return value

    def _artifact_paths(self, intent):
        artifacts = intent.get("artifacts") or {}
        files = []
        if artifacts.get("markdown_name"):
            name = self._filename(artifacts["markdown_name"])
            if Path(name).suffix.lower() != ".md":
                raise ValueError("Invalid Markdown recovery artifact")
            files.append(self.markdown_dir / name)
        for pid in artifacts.get("parent_ids", []):
            files.append(self.parent_dir / (self._filename(pid) + ".json"))
        return files

    def _publish(self, value):
        # 原子落盘后更新内存。
        sparse.save_stats(value, self.path)
        if self.encoder is not None:
            self.encoder.install(value)

    def _finish(self, value):
        if self.encoder is not None:
            self.encoder.install(value)
        try:
            self.pending_path.unlink(missing_ok=True)
        except OSError:
            # 保留恢复记录，下次启动核验后清理。
            logging.getLogger(__name__).warning("稀疏状态已提交，但写入意图清理失败；下次启动会核验并清理。")
        self.active = None
        if self.encoder is not None:
            self.encoder.blocked_reason = ""

    def _recover(self):
        intent = self._read_intent()
        if self.encoder is not None:
            self.encoder.blocked_reason = "正在恢复未完成的知识库写入"
        if intent["operation"] == "clear":
            self._complete_clear(intent)
            return
        if intent["operation"] == "delete_document":
            self._complete_document_delete(intent)
            return
        after = sparse.normalize_stats(intent["after"])
        ids = intent["ids"]
        if (self._disk_state() == after and self.count() == after["n_docs"] and self.count(ids) == len(ids)
                and all(path.is_file() for path in self._artifact_paths(intent))):
            self._finish(after)
        else:
            self._rollback(intent)

    def ensure_ready(self):
        if self.active is not None or (self.encoder and self.encoder.blocked_reason):
            raise RuntimeError("SPARSE_STATE_UNAVAILABLE: 知识库写入尚未完成，请重试或重启以恢复。")
        if self.pending_path.exists():
            self._recover()
        if self.count() != self.encoder.n_docs:
            self.encoder.blocked_reason = "索引数量与已提交统计不一致"
            raise RuntimeError("SPARSE_STATS_MISMATCH: 索引数量与统计不一致，请恢复后重试。")

    def begin_append(self, texts, ids, *, markdown_name=None, parent_ids=()):
        self.ensure_ready()
        texts, ids = list(texts), list(ids)
        if not ids or len(texts) != len(ids) or len(set(ids)) != len(ids) or self.count(ids):
            raise ValueError("追加操作必须对应一组全新的独立子块ID")
        before = self.encoder.state()
        after = sparse.merge_stats(before, texts)
        intent = dict(format=1, namespace=self.namespace, operation="append", before=before, after=after,
                      ids=ids, artifacts=dict(markdown_name=markdown_name, parent_ids=list(parent_ids)))
        self._artifact_paths(intent)  # 写入前验证清理路径
        sparse.save_stats(intent, self.pending_path)
        self.active = intent
        self.encoder.blocked_reason = "正在追加文档，索引和统计尚未统一提交"

    def commit_append(self):
        intent = self.active
        if not intent or intent["operation"] != "append":
            raise RuntimeError("No pending sparse append")
        if self.count() != intent["after"]["n_docs"] or self.count(intent["ids"]) != len(intent["ids"]):
            raise RuntimeError("SPARSE_APPEND_INCOMPLETE: 子块未完整写入，不能提交统计。")
        self._publish(intent["after"])
        self._finish(intent["after"])
        return self.encoder.state()

    def _rollback(self, intent):
        if self.client.collection_exists(self.collection) and intent["ids"]:
            self.client.delete(self.collection, points_selector=qm.PointIdsList(points=intent["ids"]), wait=True)
        before = sparse.normalize_stats(intent["before"])
        if self.count(intent["ids"]) or self.count() != before["n_docs"]:
            raise RuntimeError("SPARSE_ROLLBACK_INCOMPLETE: 追加向量回滚未完成，保留恢复意图并暂停查询。")
        for path in self._artifact_paths(intent):
            path.unlink(missing_ok=True)
        if self._disk_state() != before:
            self._publish(before)
        self._finish(before)

    def abort_append(self):
        intent = self.active or (self._read_intent() if self.pending_path.exists() else None)
        if intent is None:
            return
        if intent["operation"] != "append":
            raise RuntimeError("Cannot abort a non-append operation as an append.")
        self._rollback(intent)

    def pending_document_delete(self):
        intent = self.active
        if intent and intent["operation"] == "delete_document":
            return {"source": intent["source"], "point_ids": list(intent["ids"])}
        return None

    def delete_document(self, source, point_ids, texts, *, markdown_name, parent_ids):
        self.ensure_ready()
        ids, texts = list(point_ids), list(texts)
        if not ids or len(ids) != len(texts) or len(set(ids)) != len(ids):
            raise ValueError("删除必须对应一组独立且非空的子块 ID。")
        before = self.encoder.state()
        after = sparse.subtract_stats(before, texts)
        intent = dict(format=1, namespace=self.namespace, operation="delete_document",
                      source=self._filename(source), before=before, after=after, ids=ids,
                      artifacts=dict(markdown_name=markdown_name, parent_ids=list(parent_ids)))
        self._artifact_paths(intent)
        sparse.save_stats(intent, self.pending_path)
        self.active = intent
        self.encoder.blocked_reason = "单文档删除尚未完成"
        self._complete_document_delete(intent)

    def resume_document_delete(self, source, point_ids):
        pending = self.pending_document_delete()
        if (pending is None or source != pending["source"]
                or set(point_ids) != set(pending["point_ids"])):
            raise ValueError("本次确认与待恢复的删除记录不匹配，请刷新文档列表。")
        self._complete_document_delete(self.active)

    def _complete_document_delete(self, intent):
        ids = intent["ids"]
        source = self._filename(intent["source"])
        before = sparse.normalize_stats(intent["before"])
        after = sparse.normalize_stats(intent["after"])
        paths = self._artifact_paths(intent)
        if (not ids or len(set(ids)) != len(ids) or len(ids) != before["n_docs"] - after["n_docs"]
                or len(paths) < 2 or paths[0].name != f"{Path(source).stem}.md"
                or any(before[key] != after[key] for key in ("reference_avgdl", "k1", "b"))):
            raise ValueError("单文档删除记录的子块或文件范围无效。")
        checkpoint = self._disk_state()
        if checkpoint not in (before, after):
            raise RuntimeError("单文档删除记录与已有 BM25 统计不匹配。")

        # 重试前核对剩余切片和文件归属。
        records = self.client.retrieve(self.collection, ids, with_payload=["metadata"], with_vectors=False)
        selection = source_filter({"allowed_sources": [source]})
        source_count = self.client.count(self.collection, count_filter=selection, exact=True).count
        if (len(records) != source_count or self.count() != after["n_docs"] + len(records)
                or any(((point.payload or {}).get("metadata") or {}).get("source") != source for point in records)):
            raise RuntimeError("索引已变化，单文档删除暂停，请检查目标及剩余切片。")
        for path in paths[1:]:
            if path.exists():
                owner = json.loads(path.read_text(encoding="utf-8")).get("metadata", {}).get("source")
                if owner != source:
                    raise RuntimeError("父块的来源已变化，单文档删除暂停。")

        if records:
            self.client.delete(self.collection, points_selector=qm.PointIdsList(points=ids), wait=True)
        if (self.count(ids) or self.client.count(self.collection, count_filter=selection, exact=True).count
                or self.count() != after["n_docs"]):
            raise RuntimeError("单文档子块删除未完成，可重试当前删除。")
        for path in paths:
            path.unlink(missing_ok=True)
        if any(path.exists() for path in paths):
            raise RuntimeError("单文档生成文件清理未完成，可重试当前删除。")
        if checkpoint != after:
            self._publish(after)
            if self._disk_state() != after:
                raise RuntimeError("单文档删除后的 BM25 统计未持久化。")
        self._finish(after)

    def clear(self):
        # 重试完成同一次清空。
        if self.active and self.active["operation"] != "clear":
            raise RuntimeError("请先完成当前的知识库写入，再清空知识库。")
        if self.pending_path.exists():
            self._recover()
        before = self.encoder.state()
        after = sparse.build_stats([], reference_avgdl=self.reference_avgdl)
        intent = dict(format=1, namespace=self.namespace, operation="clear", before=before, after=after, ids=[])
        sparse.save_stats(intent, self.pending_path)
        self.active = intent
        self.encoder.blocked_reason = "正在清空知识库"
        self._complete_clear(intent)

    def _complete_clear(self, intent):
        if self.client.collection_exists(self.collection):
            self.client.delete(self.collection, points_selector=qm.Filter(), wait=True)
        if self.count():
            raise RuntimeError("SPARSE_CLEAR_INCOMPLETE: 集合仍有记录，保留清空意图。")
        # 仅清理当前库生成的 Markdown 和父块。
        for directory, pattern in ((self.markdown_dir, "*.md"), (self.parent_dir, "*.json")):
            for path in directory.glob(pattern):
                path.unlink()
        self._publish(intent["after"])
        self._finish(intent["after"])
