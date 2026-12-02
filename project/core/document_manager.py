from os.path import normcase
from pathlib import Path
import shutil
from threading import Lock
from uuid import uuid4
import config
from utils import pdfs_to_markdowns, clear_directory_contents, validate_markdown_content

class DocumentManager:
    INDEX_BATCH_SIZE = 16

    def __init__(self, rag_system):
        self.rag_system = rag_system
        self.markdown_dir = Path(config.MARKDOWN_DIR)
        self.markdown_dir.mkdir(parents=True, exist_ok=True)
        self._write_lock = Lock()
        self.last_errors = []
        self.last_results = []
        
    def add_documents(self, document_paths, progress_callback=None):
        with self._write_lock:
            self.last_errors = []
            self.last_results = []
            self._ensure_no_pending_delete()
            return self._add_documents(document_paths, progress_callback)

    def _add_documents(self, document_paths, progress_callback):
        if not document_paths:
            return 0, 0
            
        document_paths = [document_paths] if isinstance(document_paths, str) else document_paths
        document_paths = [p for p in document_paths if p and Path(p).suffix.lower() in [".pdf", ".md"]]
        
        if not document_paths:
            return 0, 0
            
        added = 0
        skipped = 0
            
        for i, doc_path in enumerate(document_paths):
            source_path = Path(doc_path)
            doc_name = source_path.stem
            md_path = self.markdown_dir / f"{doc_name}.md"

            def report(value, stage):
                if progress_callback:
                    try:
                        progress_callback(value, f"{stage} · 第 {i + 1}/{len(document_paths)} 份 · {source_path.name}")
                    except Exception as exc:
                        # 进度显示异常时继续入库。
                        print(f"无法更新上传进度: {exc}")

            report((0, None), "正在检查文件")
            
            if md_path.exists():
                skipped += 1
                self.last_results.append({"source": source_path.name, "status": "skipped"})
                report((0, None), "已有同名文档，已跳过")
                continue
                
            parent_ids = []
            point_ids = []
            collection = None
            sparse_update_started = False
            try:
                if source_path.suffix.lower() == ".md":
                    report((0, None), "正在读取 Markdown")
                    shutil.copy(source_path, md_path)
                else:
                    report((0, None), "正在解析 PDF")
                    pdfs_to_markdowns(str(source_path), overwrite=False)
                report((0, None), "正在检查正文")
                validate_markdown_content(md_path.read_text(encoding="utf-8"), source_path.name)
                report((0, None), "正在切分文档")
                parent_chunks, child_chunks = self.rag_system.chunker.create_chunks_single(
                    md_path,
                    source_name=source_path.name,
                )
                
                if not child_chunks:
                    raise ValueError("No child chunks were created.")
                
                parent_ids = [parent_id for parent_id, _ in parent_chunks]
                report((0, None), f"已生成 {len(parent_chunks)} 个父块、{len(child_chunks)} 个子块，正在准备入库")
                collection = self.rag_system.vector_db.get_collection(self.rag_system.collection_name)
                point_ids = [uuid4().hex for _ in child_chunks]
                begin = getattr(self.rag_system.vector_db, "begin_sparse_update", None)
                if begin is not None:
                    begin(self.rag_system.collection_name, [chunk.page_content for chunk in child_chunks], point_ids,
                          markdown_name=md_path.name, parent_ids=parent_ids)
                    sparse_update_started = True
                self.rag_system.parent_store.save_many(parent_chunks)
                total_chunks = len(child_chunks)
                report((0, total_chunks), f"向量化与入库：0/{total_chunks} 个子块")
                for start in range(0, total_chunks, self.INDEX_BATCH_SIZE):
                    end = min(start + self.INDEX_BATCH_SIZE, total_chunks)
                    collection.add_documents(child_chunks[start:end], ids=point_ids[start:end])
                    report((end, total_chunks), f"向量化与入库：{end}/{total_chunks} 个子块")
                
                self._record_sparse_stats(child_chunks)
                added += 1
                self.last_results.append({
                    "source": source_path.name, "status": "added",
                    "parent_chunks": len(parent_chunks), "child_chunks": total_chunks,
                })
                
            except Exception as e:
                report((0, None), "处理失败，正在清理本次数据")
                cleanup_errors = []
                if collection is not None and point_ids:
                    try:
                        if collection.delete(ids=point_ids) is False:
                            raise RuntimeError("本次向量写入回滚未完成")
                    except Exception as cleanup_exc:
                        cleanup_errors.append(str(cleanup_exc))
                try:
                    self.rag_system.parent_store.delete_many(parent_ids)
                    if md_path.exists():
                        md_path.unlink()
                except Exception as cleanup_exc:
                    cleanup_errors.append(str(cleanup_exc))
                if sparse_update_started:
                    try:
                        self.rag_system.vector_db.abort_sparse_update()
                    except Exception as cleanup_exc:
                        cleanup_errors.append("稀疏状态恢复未完成：" + str(cleanup_exc))
                message = str(e)
                if cleanup_errors:
                    message += "；清理异常：" + "；".join(cleanup_errors)
                self.last_errors.append({"source": source_path.name, "error": message})
                self.last_results.append({"source": source_path.name, "status": "failed", "error": message})
                print(f"Error processing {doc_path}: {message}")
                skipped += 1
                report((0, None), "文档处理失败")
            
        return added, skipped
    
    def _record_sparse_stats(self, child_chunks):
        """提交上传对应的 BM25 统计。"""
        recorder = getattr(self.rag_system.vector_db, "record_sparse_documents", None)
        if recorder is not None:
            recorder([chunk.page_content for chunk in child_chunks])

    def list_document_sources(self):
        return self.rag_system.parent_store.list_sources()

    def get_markdown_files(self):
        sources = self.list_document_sources()
        if sources:
            return sources
        return sorted(p.name for p in self.markdown_dir.glob("*.md"))

    def pending_document_delete(self):
        pending = getattr(self.rag_system.vector_db, "pending_document_delete", None)
        return pending() if pending is not None else None

    def _ensure_no_pending_delete(self):
        if self.pending_document_delete() is not None:
            raise RuntimeError("有一份文档的删除尚未完成，请先重试删除或重启以恢复。")

    def _parent_ids_for_delete(self, source):
        if (not isinstance(source, str) or not source.strip() or source in (".", "..")
                or any(char in source for char in ("/", "\\", ":", "\0"))):
            raise ValueError("请选择一份有效的已入库文档。")
        sources = self.rag_system.parent_store.parents_by_source()
        if source not in sources:
            raise ValueError("选中的文档已不存在，请刷新列表。")
        stem = normcase(Path(source).stem)
        if any(other != source and normcase(Path(other).stem) == stem for other in sources):
            raise ValueError("两份资料共用同名 Markdown，请先核对源文件名。")
        return sources[source]

    def prepare_document_delete(self, source):
        with self._write_lock:
            self._ensure_no_pending_delete()
            self._parent_ids_for_delete(source)
            points = self.rag_system.vector_db.document_points(self.rag_system.collection_name, source)
            if not points:
                raise ValueError("该文档缺少索引切片，请核对入库状态。")
            return {"source": source, "point_ids": [point.id for point in points]}

    def delete_document(self, confirmation):
        with self._write_lock:
            if not isinstance(confirmation, dict) or not confirmation.get("point_ids"):
                raise ValueError("请先选择并确认要删除的文档。")
            source, expected_ids = confirmation.get("source"), confirmation["point_ids"]
            database, collection = self.rag_system.vector_db, self.rag_system.collection_name
            if self.pending_document_delete() is not None:
                database.resume_document_delete(collection, source, expected_ids)
                return len(expected_ids)

            parent_ids = self._parent_ids_for_delete(source)
            points = database.document_points(collection, source, with_payload=True)
            if {point.id for point in points} != set(expected_ids):
                raise ValueError("文档已更新，请重新选择并确认删除。")
            expected_parents = set(parent_ids)
            texts = []
            for point in points:
                payload = point.payload or {}
                metadata = payload.get("metadata") or {}
                text = payload.get("page_content")
                if (metadata.get("source") != source or metadata.get("parent_id") not in expected_parents
                        or not isinstance(text, str)):
                    raise ValueError("目标文档的子块与父块不一致，请检查入库状态。")
                texts.append(text)
            database.delete_document(collection, source, [point.id for point in points], texts,
                                     markdown_name=f"{Path(source).stem}.md", parent_ids=parent_ids)
            return len(points)

    def clear_all(self):
        with self._write_lock:
            self._ensure_no_pending_delete()
            self.markdown_dir.mkdir(parents=True, exist_ok=True)
            self.rag_system.vector_db.clear_collection(self.rag_system.collection_name)

            clear_directory_contents(self.markdown_dir)
            self.rag_system.parent_store.clear_store()

