import gradio as gr
from core.chat_interface import ChatInterface
from core.document_manager import DocumentManager
from core.rag_system import RAGSystem
import os
from datetime import datetime
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from html import escape
from queue import Empty, Queue
from threading import Lock
from uuid import uuid4

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets")

BOOK_ICON = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" '
             'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
             '<path d="M12 5.5c-2-1.5-5.5-2-9-1v14c3.5-1 7-.5 9 1 2-1.5 5.5-2 9-1v-14c-3.5-1-7-.5-9 1Z"/>'
             '<path d="M12 5.5v14M6 8h3M6 11h3M15 8h3M15 11h3"/></svg>')

def format_upload_result(results, elapsed_seconds, completed_at):
    added = [item for item in results if item["status"] == "added"]
    skipped = [item for item in results if item["status"] == "skipped"]
    failed = [item for item in results if item["status"] == "failed"]
    seconds = max(0, round(elapsed_seconds))
    headline = "⚠️ 处理已结束，有文件失败" if failed else "✅ 文档处理完成"
    if not results:
        headline = "ℹ️ 未处理任何文档"
    lines = [
        headline,
        f"成功：{len(added)} 份 | 跳过：{len(skipped)} 份 | 失败：{len(failed)} 份",
        f"新增切片：{sum(item['parent_chunks'] for item in added)} 个父块、"
        f"{sum(item['child_chunks'] for item in added)} 个子块",
        f"总耗时：{seconds // 60:02d}:{seconds % 60:02d}",
        f"完成时间：{completed_at:%Y-%m-%d %H:%M:%S}",
        "",
    ]
    if not results:
        lines.append("没有可处理的 PDF 或 Markdown 文件。")
    for item in results:
        if item["status"] == "added":
            lines.append(f"✅ {item['source']}：{item['parent_chunks']} 个父块、{item['child_chunks']} 个子块")
        elif item["status"] == "skipped":
            lines.append(f"⏭️ {item['source']}：已有同名文档，已跳过")
        else:
            lines.append(f"❌ {item['source']}：{item['error']}")
    return "\n".join(lines)


def render_upload_status(description, elapsed_seconds=0, progress=(0, None), state="running"):
    """显示文档处理阶段、进度和耗时。"""
    seconds = max(0, int(elapsed_seconds))
    bar = ""
    details = ""
    if state == "running":
        done, total = progress
        if total is None:
            bar = '<progress aria-label="正在处理，进度暂未知"></progress>'
            details = "正在处理，请等待本阶段完成"
        else:
            bar = f'<progress aria-label="向量化与入库进度" max="{total}" value="{done}"></progress>'
            details = f"阶段进度：{done / total:.0%} · 已完成 {done}/{total} 个子块"
        details += f" · 已用时：{seconds // 60:02d}:{seconds % 60:02d}"
    elif state == "finished":
        bar = '<progress aria-label="本次处理已结束" max="100" value="100"></progress>'
    tag = {"idle": "等待上传", "running": "处理中", "finished": "已完成", "failed": "请检查"}.get(state, "处理状态")
    status_class = state if state in {"idle", "running", "finished", "failed"} else "idle"
    return (
        f'<section role="status" aria-live="polite" class="upload-status-card is-{status_class}">'
        '<div class="upload-status-heading"><span class="upload-status-title">文档处理状态</span>'
        f'<span class="status-tag">{tag}</span></div>'
        f'<div class="upload-status-description">{escape(description)}</div>'
        f'{bar}<div class="upload-status-details">{escape(details)}</div></section>'
    )


def create_gradio_ui():
    rag_system = RAGSystem()
    rag_system.initialize()
    
    doc_manager = DocumentManager(rag_system)
    chat_interface = ChatInterface(rag_system)
    chat_or_delete = Lock()
    
    def format_file_list():
        files = doc_manager.get_markdown_files()
        if not files:
            return "📭 知识库中暂无可用文档"
        return "\n".join([f"{f}" for f in files])

    def delete_confirmation(request=None, *, recovering=False):
        if request is None:
            return None, "", gr.update(visible=False), "", gr.update(value="确认删除"), gr.update(visible=True)
        source = escape(request["source"])
        message = (f"<strong>{source}</strong> 的删除尚未完成，请重试。" if recovering else
                   f"确认从知识库删除 <strong>{source}</strong>？")
        token = uuid4().hex
        return ({**request, "token": token}, token, gr.update(visible=True), message,
                gr.update(value="重试删除" if recovering else "确认删除"), gr.update(visible=not recovering))

    def reset_delete_confirmation():
        pending = doc_manager.pending_document_delete()
        return delete_confirmation(pending, recovering=pending is not None)

    def refresh_library():
        sources = doc_manager.list_document_sources()
        listing = "\n".join(sources) if sources else format_file_list()
        return (listing, gr.update(choices=sources, value=None, interactive=bool(sources)),
                *reset_delete_confirmation())

    def uploaded_view(status):
        listing, dropdown, *confirmation = refresh_library()
        return None, listing, status, dropdown, *confirmation

    def uploading_view(status):
        return gr.skip(), gr.skip(), status, *(gr.skip() for _ in library_outputs[1:])

    def prepare_delete_handler(source):
        if doc_manager.pending_document_delete() is not None:
            return reset_delete_confirmation()
        try:
            request = doc_manager.prepare_document_delete(source)
        except (RuntimeError, ValueError) as exc:
            gr.Warning(str(exc))
            return reset_delete_confirmation()
        return delete_confirmation(request)

    def confirm_delete_handler(request, token, selected_source):
        # 点击携带确认令牌，防止队列中的旧操作使用新状态。
        if (request is None or token != request.get("token")
                or (selected_source != request["source"] and doc_manager.pending_document_delete() is None)):
            gr.Warning("删除确认已过期，请重新选择文档。")
            return refresh_library()
        if not chat_or_delete.acquire(blocking=False):
            gr.Warning("正在生成回答，请等本轮结束后再删除。")
            return tuple(gr.skip() for _ in library_outputs)
        try:
            deleted_chunks = doc_manager.delete_document(request)
            rag_system.reset_thread()
            gr.Info(f"已删除「{request['source']}」及其 {deleted_chunks} 个子块。下次提问请重新给出型号。")
        except Exception as exc:
            gr.Warning(f"删除未完成。{exc}")
        finally:
            chat_or_delete.release()
        return refresh_library()
    
    def upload_handler(files):
        if not files:
            yield uploaded_view(render_upload_status(
                "请先选择 PDF 或 Markdown 文件，再点击“添加到知识库”。", state="idle"
            ))
            return

        started = perf_counter()
        current_progress, current_stage = (0, None), "正在准备处理文档"
        yield uploading_view(render_upload_status(current_stage))
        events = Queue()
        try:
            # 显示耗时并等待写入线程结束。
            with ThreadPoolExecutor(max_workers=1) as executor:
                job = executor.submit(
                    doc_manager.add_documents, files,
                    progress_callback=lambda value, desc: events.put((value, desc)),
                )
                while not job.done() or not events.empty():
                    try:
                        current_progress, current_stage = events.get(timeout=0.5)
                        while not events.empty():
                            current_progress, current_stage = events.get_nowait()
                    except Empty:
                        pass
                    yield uploading_view(render_upload_status(
                        current_stage, perf_counter() - started, current_progress
                    ))
                added, skipped = job.result()
        except Exception as exc:
            summary = format_upload_result(doc_manager.last_results, perf_counter() - started, datetime.now())
            yield uploaded_view(render_upload_status(
                f"❌ 处理未完成：{exc}\n\n{summary}", state="failed"
            ))
            return
        
        errors = doc_manager.last_errors
        if errors:
            gr.Warning("\n".join(f"{item['source']}：{item['error']}" for item in errors))
            gr.Info(f"已添加: {added} | 已跳过: {skipped - len(errors)} | 失败: {len(errors)}")
        else:
            gr.Info(f"✅ 已添加: {added} | 已跳过: {skipped}")
        summary = format_upload_result(doc_manager.last_results, perf_counter() - started, datetime.now())
        yield uploaded_view(render_upload_status(summary, state="failed" if errors else "finished"))
    
    def clear_handler():
        try:
            doc_manager.clear_all()
            gr.Info("🗑️ 已移除所有文档")
        except Exception as exc:
            gr.Error(f"无法清除文档: {exc}")
        return refresh_library()
    
    def chat_handler(msg, hist):
        if not chat_or_delete.acquire(blocking=False):
            yield "知识库正在删除文档，请稍后重新提问。"
            return
        try:
            if doc_manager.pending_document_delete() is not None:
                yield "文档删除尚未完成，请在文档管理中重试，再重新提问。"
                return
            yield from chat_interface.chat(msg, hist)
        finally:
            chat_or_delete.release()
    
    def clear_chat_handler():
        chat_interface.clear_session()
    
    with gr.Blocks(title="产品手册知识助手") as demo:
        gr.HTML(
            '<header class="manual-header"><div class="brand-mark">' + BOOK_ICON + '</div>'
            '<div><h1>产品手册知识助手</h1><p>从产品资料出发，查找安装、配置与排障说明。</p></div>'
            '<span class="header-caption">安装 · 配置 · 排障</span></header>',
            elem_id="manual-header",
        )
        with gr.Tabs(elem_id="workspace-tabs"):
            with gr.Tab("文档管理", elem_id="doc-management-tab"):
                with gr.Row(elem_id="document-layout"):
                    with gr.Column(scale=3, min_width=440, elem_id="upload-panel", elem_classes="surface-card"):
                        gr.Markdown("### 添加文档\n上传产品手册，为后续问答准备资料。", elem_classes="panel-heading")
                        files_input = gr.File(
                            label="拖拽或选择 PDF / Markdown 文件", file_count="multiple", type="filepath",
                            file_types=[".pdf", ".md"], height=175, show_label=False, elem_id="manual-file-upload",
                        )
                        add_btn = gr.Button("添加到知识库", variant="primary", size="md", elem_id="add-documents-btn")
                        gr.Markdown("支持 PDF、Markdown。已有同名文档会被跳过。", elem_classes="minor-note")
                        upload_status = gr.HTML(
                            value=render_upload_status("选择文件后点击“添加到知识库”，这里会显示处理进度和结果。", state="idle"),
                            elem_id="upload-status",
                        )

                    with gr.Column(scale=2, min_width=310, elem_id="library-panel", elem_classes="surface-card"):
                        gr.Markdown("### 知识库文档\n回答将参考已成功入库的资料。", elem_classes="panel-heading")
                        file_list = gr.Textbox(
                            value=format_file_list(), interactive=False, lines=11, max_lines=14,
                            elem_id="file-list-box", show_label=False,
                        )
                        sources = doc_manager.list_document_sources()
                        delete_source = gr.Dropdown(choices=sources, value=None, interactive=bool(sources),
                            label="选择要删除的文档", elem_id="delete-document-source")
                        delete_state = gr.State(None)
                        delete_token = gr.Textbox(value="", visible=False)
                        with gr.Row(elem_id="library-actions"):
                            refresh_btn = gr.Button("刷新列表", size="sm", min_width=0, elem_id="refresh-library-btn")
                            delete_btn = gr.Button("删除选中文档", variant="stop", size="sm", min_width=0,
                                elem_id="delete-document-btn")
                            clear_btn = gr.Button("清空全部", variant="stop", size="sm", min_width=0, elem_id="clear-library-btn")
                        with gr.Group(visible=False, elem_id="delete-document-confirmation") as delete_panel:
                            delete_message = gr.HTML()
                            with gr.Row():
                                confirm_btn = gr.Button("确认删除", variant="stop", size="sm")
                                cancel_btn = gr.Button("取消", size="sm")
                        gr.Markdown("清空全部会移除所有已入库资料；清空聊天不会影响文档。", elem_classes="minor-note")

                confirmation_outputs = [delete_state, delete_token, delete_panel, delete_message, confirm_btn, cancel_btn]
                library_outputs = [file_list, delete_source, *confirmation_outputs]
                write_queue = dict(concurrency_id="knowledge_base_write", concurrency_limit=1)
                add_btn.click(
                    upload_handler, [files_input], [files_input, file_list, upload_status, delete_source,
                                                     *confirmation_outputs],
                    show_progress="hidden", **write_queue,
                )
                refresh_btn.click(refresh_library, None, library_outputs, **write_queue)
                clear_btn.click(clear_handler, None, library_outputs, **write_queue)
                delete_btn.click(prepare_delete_handler, delete_source, confirmation_outputs, **write_queue)
                confirm_btn.click(confirm_delete_handler, [delete_state, delete_token, delete_source],
                                  library_outputs, **write_queue)
                cancel_btn.click(reset_delete_confirmation, None, confirmation_outputs, **write_queue)
                delete_source.input(reset_delete_confirmation, None, confirmation_outputs, **write_queue)
                demo.load(refresh_library, None, library_outputs, **write_queue)

            with gr.Tab("智能问答", elem_id="chat-tab"):
                with gr.Column(elem_id="chat-panel", elem_classes="surface-card"):
                    gr.Markdown("### 与助手对话\n提问时补充型号、版本或故障现象，便于定位相关资料。", elem_classes="panel-heading")
                    chatbot = gr.Chatbot(
                        height=490, min_height=360, max_height="70vh", elem_id="manual-chatbot",
                        placeholder='<div class="chat-empty"><div class="chat-empty-icon">' + BOOK_ICON + '</div>'
                                    '<h3>从产品手册中寻找答案</h3><p>先上传资料，再询问安装、使用或排障问题。<br>也可以点击下方示例，补充具体型号后发送。</p></div>',
                        show_label=False, avatar_images=(os.path.join(ASSETS_DIR, "user_avatar.png"),
                                                       os.path.join(ASSETS_DIR, "chatbot_avatar.png")),
                        layout="bubble",
                    )
                    chatbot.clear(clear_chat_handler)
                    textbox = gr.Textbox(
                        placeholder="请输入问题，例如：这个型号首次登录需要哪些步骤？",
                        lines=2, max_lines=5, label="输入问题", show_label=False, elem_id="manual-chat-input",
                        submit_btn="发送", stop_btn="停止生成",
                    )
                    gr.ChatInterface(fn=chat_handler, chatbot=chatbot, textbox=textbox, autofocus=False)
                    gr.Markdown("试着这样提问 · 点击填入，补充具体型号后发送", elem_classes="minor-note")
                    with gr.Row(elem_id="question-examples"):
                        for label, question in (
                            ("首次登录", "根据已上传的手册，首次登录设备需要哪些步骤？"),
                            ("指示灯排障", "手册中如何说明电源指示灯不亮时的排查方法？"),
                            ("跨手册比较", "对比两份手册中恢复出厂设置的注意事项。"),
                        ):
                            example_btn = gr.Button(label, size="sm", elem_classes="example-question")
                            example_btn.click(lambda question=question: question, inputs=None, outputs=textbox)
        gr.Markdown("答案基于已入库资料，请结合产品型号与适用条件核对。", elem_id="manual-footer")
    
    return demo
