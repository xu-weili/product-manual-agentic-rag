import json
import re
from langchain_core.messages import HumanMessage, AIMessageChunk, ToolMessage
from core.execution_logger import log_chat_end, log_chat_start, log_error

SYSTEM_NODES = {"summarize_history", "rewrite_query"}
FINAL_RESPONSE_NODES = {"aggregate_answers"}

SYSTEM_NODE_CONFIG = {
    "rewrite_query":     {"title": "🔍 查询分析与重写"},
    "summarize_history": {"title": "📋 聊天历史摘要"},
}



def make_message(content, *, title=None, node=None):
    msg = {"role": "assistant", "content": content}
    if title or node:
        msg["metadata"] = {k: v for k, v in {"title": title, "node": node}.items() if v}
    return msg


def find_msg_idx(messages, node):
    return next(
        (i for i, m in enumerate(messages) if m.get("metadata", {}).get("node") == node),
        None,
    )


def parse_rewrite_json(buffer):
    match = re.search(r"\{.*\}", buffer, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except Exception:
        return None


def format_rewrite_content(buffer):
    data = parse_rewrite_json(buffer)
    if not data:
        return "⏳ 正在分析查询..."
    if data.get("is_clear"):
        lines = ["✅ **查询清晰**"]
        if data.get("questions"):
            lines += ["\n**改写后的查询:**"] + [f"- {q}" for q in data["questions"]]
    else:
        lines = ["❓ **查询不明确**"]
        clarification = data.get("clarification_needed", "")
        if clarification and clarification.strip().lower() != "no":
            lines.append(f"\n需要澄清: *{clarification}*")
    return "\n".join(lines)



class ChatInterface:

    def __init__(self, rag_system):
        self.rag_system = rag_system

    def _handle_system_node(self, chunk, node, response_messages, system_node_buffer):
        """更新节点消息并显示澄清请求。"""
        system_node_buffer[node] = system_node_buffer.get(node, "") + chunk.content
        buffer = system_node_buffer[node]
        title  = SYSTEM_NODE_CONFIG[node]["title"]
        content = format_rewrite_content(buffer) if node == "rewrite_query" else buffer

        idx = find_msg_idx(response_messages, node)
        if idx is None:
            response_messages.append(make_message(content, title=title, node=node))
        else:
            response_messages[idx]["content"] = content

        if node == "rewrite_query":
            self._surface_clarification(buffer, response_messages)

    def _surface_clarification(self, buffer, response_messages):
        """显示或更新澄清请求。"""
        data          = parse_rewrite_json(buffer) or {}
        clarification = data.get("clarification_needed", "")
        if not data.get("is_clear") and clarification.strip().lower() not in ("", "no"):
            cidx = find_msg_idx(response_messages, "clarification")
            if cidx is None:
                response_messages.append(make_message(clarification, node="clarification"))
            else:
                response_messages[cidx]["content"] = clarification

    def _handle_tool_call(self, chunk, response_messages, active_tool_calls):
        """为工具调用创建可折叠消息。"""
        for tc in chunk.tool_calls:
            if tc.get("id") and tc["id"] not in active_tool_calls:
                response_messages.append(
                    make_message(f"Running `{tc['name']}`...", title=f"🛠️ {tc['name']}")
                )
                active_tool_calls[tc["id"]] = len(response_messages) - 1

    def _handle_tool_result(self, chunk, response_messages, active_tool_calls):
        """更新对应的工具结果消息。"""
        idx = active_tool_calls.get(chunk.tool_call_id)
        if idx is not None:
            preview = str(chunk.content)[:300]
            suffix  = "\n..." if len(str(chunk.content)) > 300 else ""
            response_messages[idx]["content"] = f"```\n{preview}{suffix}\n```"

    def _handle_llm_token(self, chunk, node, response_messages):
        """追加流式回答。"""
        last = response_messages[-1] if response_messages else None
        if not (last and last.get("role") == "assistant" and "metadata" not in last):
            response_messages.append(make_message(""))
        response_messages[-1]["content"] += chunk.content

    def chat(self, message, history):
        """逐步返回 Gradio 聊天消息。"""
        if not self.rag_system.agent_graph:
            yield "⚠️ System not initialized! 系统未初始化！"
            return

        config        = self.rag_system.get_config()
        current_state = self.rag_system.agent_graph.get_state(config)
        log_chat_start(message.strip(), self.rag_system.thread_id, bool(current_state.next))

        try:
            if current_state.next:
                self.rag_system.agent_graph.update_state(config, {"messages": [HumanMessage(content=message.strip())]})
                stream_input = None
            else:
                stream_input = {"messages": [HumanMessage(content=message.strip())]}

            response_messages  = []
            active_tool_calls  = {}
            system_node_buffer = {}

            for chunk, metadata in self.rag_system.agent_graph.stream(stream_input, config=config, stream_mode="messages"):
                node = metadata.get("langgraph_node", "")

                if node in SYSTEM_NODES and isinstance(chunk, AIMessageChunk) and chunk.content:
                    self._handle_system_node(chunk, node, response_messages, system_node_buffer)

                elif hasattr(chunk, "tool_calls") and chunk.tool_calls:
                    self._handle_tool_call(chunk, response_messages, active_tool_calls)

                elif isinstance(chunk, ToolMessage):
                    self._handle_tool_result(chunk, response_messages, active_tool_calls)

                elif isinstance(chunk, AIMessageChunk) and chunk.content and node in FINAL_RESPONSE_NODES:
                    self._handle_llm_token(chunk, node, response_messages)

                else:
                    continue

                yield response_messages

            final_state = self.rag_system.agent_graph.get_state(config)
            # 从图状态补充本地产生的澄清消息。
            if final_state.next:
                values = final_state.values or {}
                clarification = next((m.content for m in reversed(values.get("messages", []))
                                      if getattr(m, "name", None) == "clarification" and m.content), "")
                if clarification:
                    index = find_msg_idx(response_messages, "clarification")
                    if index is None:
                        response_messages.append(make_message(clarification, node="clarification"))
                        yield response_messages
                    elif response_messages[index]["content"] != clarification:
                        response_messages[index]["content"] = clarification
                        yield response_messages
            else:
                values = final_state.values or {}
                final_answer = next((m.content for m in reversed(values.get("messages", []))
                                     if getattr(m, "type", "") == "ai" and m.content
                                     and not getattr(m, "tool_calls", None) and not getattr(m, "name", None)), "")
                changed = False
                if values.get("rewrittenQuestions"):
                    index = find_msg_idx(response_messages, "rewrite_query")
                    if index is not None:
                        actual = format_rewrite_content(json.dumps({"is_clear": True,
                            "questions": values["rewrittenQuestions"], "clarification_needed": ""}, ensure_ascii=False))
                        if response_messages[index]["content"] != actual:
                            response_messages[index]["content"] = actual
                            changed = True
                if isinstance(final_answer, str) and final_answer:
                    index = next((i for i in range(len(response_messages) - 1, -1, -1)
                                  if response_messages[i].get("role") == "assistant" and "metadata" not in response_messages[i]), None)
                    if index is None:
                        response_messages.append(make_message(final_answer))
                        changed = True
                    elif response_messages[index]["content"] != final_answer:
                        response_messages[index]["content"] = final_answer
                        changed = True
                if changed:
                    yield response_messages
            log_chat_end(getattr(final_state, "values", final_state))

        except Exception as e:
            log_error("chat", e)
            yield f"❌ Error: {str(e)}"

    def clear_session(self):
        self.rag_system.reset_thread()
        self.rag_system.observability.flush()
