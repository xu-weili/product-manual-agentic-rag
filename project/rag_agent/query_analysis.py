"""收集完整查询分析响应，校验 JSON 与 Schema 后交给范围规划器。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from threading import RLock
from urllib.parse import urlsplit
from uuid import uuid4

from langchain_core.callbacks.manager import dispatch_custom_event
from langchain_core.messages import AIMessage, HumanMessage
from openai import pydantic_function_tool
from pydantic import ValidationError

import config
from .schemas import QueryAnalysis

_JOURNAL_LOCK = RLock()
_RECORD_NAME = re.compile(r"qa_[0-9a-f]{32}_[0-9]{2}\.json\Z")
_FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\Z", re.IGNORECASE | re.DOTALL)


def _redact(text):
    text = str(text)
    secrets = [getattr(config, name, "") for name in ("OPENAI_API_KEY", "LANGFUSE_SECRET_KEY")]
    secrets += [os.environ.get(name, "") for name in ("JUDGE_API_KEY", "EVAL_JUDGE_API_KEY")]
    for secret in sorted((s for s in secrets if isinstance(s, str) and s), key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    # 同时处理响应中回显的凭据字段。
    text = re.sub(r'(?i)(\bBearer\s+)[^\s"\'<>]+', r'\1[REDACTED]', text)
    return re.sub(r'(?i)((?:api[_-]?key|access[_-]?token|secret[_-]?key)["\']?\s*[:=]\s*["\']?)[^\s"\',;}]+',
                  r'\1[REDACTED]', text)


def _hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
                          .encode("utf-8", errors="backslashreplace")).hexdigest()


def _sanitize(value):
    if isinstance(value, str):
        return _redact(value)
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    return value


def response_format():
    # 复用 SDK 的严格 Pydantic Schema 转换。
    function = pydantic_function_tool(QueryAnalysis)["function"]
    return {"type": "json_schema", "json_schema": {
        "name": function["name"], "strict": True, "schema": function["parameters"]}}


class _OutputProblem(Exception):
    def __init__(self, kind, message, retryable=True):
        self.kind, self.retryable = kind, retryable
        super().__init__(_redact(message)[:1800])


class QueryAnalysisOutputError(ValueError):
    """A redacted, reviewable failure; it must not be converted into a search."""

    def __init__(self, kind, detail, audit):
        self.kind, self.audit = kind, audit
        super().__init__(f"查询分析未通过校验（{kind}）：{_redact(detail)[:600]}。本轮已停止检索；"
                         "请查看 query_analysis 诊断记录。")


def _object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise _OutputProblem("json", f"JSON包含重复字段：{key}")
        value[key] = item
    return value


def _reject_constant(value):
    raise _OutputProblem("json", f"JSON不允许常量：{value}")


def parse_analysis(text):
    """Only a whole JSON object, optionally inside one entire code fence."""
    if not isinstance(text, str) or not text.strip():
        raise _OutputProblem("empty", "返回内容为空，未收到JSON对象")
    body, normalized = text.strip(), "none"
    fenced = _FENCE.fullmatch(body)
    if fenced:
        body, normalized = fenced.group(1), "outer_json_fence"
    try:
        value = json.loads(body, object_pairs_hook=_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise _OutputProblem("json", f"不是完整的JSON对象：{exc.msg}（行{exc.lineno}，列{exc.colno}）") from None
    except (RecursionError, ValueError) as exc:
        raise _OutputProblem("json", f"JSON解码超出安全范围：{type(exc).__name__}", retryable=False) from None
    if not isinstance(value, dict):
        raise _OutputProblem("schema", "根节点必须是一个JSON对象")
    required = set(QueryAnalysis.model_fields)
    if set(value) != required:
        raise _OutputProblem("schema", f"根字段不匹配；缺少{sorted(required-set(value))}；多出{sorted(set(value)-required)}")
    try:
        result = QueryAnalysis.model_validate(value, strict=True)
    except ValidationError as exc:
        issues = [{"field": list(e["loc"]), "type": e["type"], "message": e["msg"]}
                  for e in exc.errors(include_input=False, include_url=False)[:8]]
        raise _OutputProblem("schema", json.dumps(issues, ensure_ascii=False)) from None
    return result, normalized


def _content(message):
    value = getattr(message, "content", None)
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(b, dict) and b.get("type") == "text"
                                       and isinstance(b.get("text"), str) for b in value):
        return "".join(b["text"] for b in value)
    raise _OutputProblem("response_type", "未收到完整的文本回复", retryable=False)


class QueryAnalysisSession:
    """One session per rewrite node; its format-repair budget is never reset."""

    def __init__(self, llm):
        repairs = config.QUERY_ANALYSIS_FORMAT_REPAIR_ATTEMPTS
        if isinstance(repairs, bool) or repairs not in (0, 1):
            raise ValueError("QUERY_ANALYSIS_FORMAT_REPAIR_ATTEMPTS只能为0或1")
        for name in ("QUERY_ANALYSIS_RAW_LOG_MAX_CHARS", "QUERY_ANALYSIS_RAW_LOG_MAX_FILES"):
            value = getattr(config, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name}必须为正整数")
        output_limit = config.QUERY_ANALYSIS_MAX_TOKENS
        if output_limit is not None and (isinstance(output_limit, bool)
                                         or not isinstance(output_limit, int) or output_limit < 1):
            raise ValueError("QUERY_ANALYSIS_MAX_TOKENS必须为None或正整数")
        self.identifier = uuid4().hex
        self.max_repairs = repairs
        self.format = response_format()
        extra = getattr(llm, "extra_body", None)
        if not isinstance(extra, dict):
            extra = {}
        # 经 extra_body 发送 Schema，收齐文本后再统一解析。
        bindings = {"extra_body": {**extra, "response_format": self.format}}
        if output_limit is not None:
            bindings["max_tokens"] = output_limit
        self.raw_llm = llm.bind(**bindings)
        self.audit = {"attempts": 0, "format_corrections": 0, "scope_corrections": 0,
                      "validation_errors": [], "response_records": [],
                      "output_protocol": "strict_json_schema_complete_raw_v1"}
        model = getattr(llm, "model_name", None)
        self.public = {"model": model if isinstance(model, str) else config.LLM_MODEL,
                       "api_host": urlsplit(config.OPENAI_BASE_URL or "").hostname,
                       "schema_sha256": _hash(self.format),
                       "max_output_tokens": config.QUERY_ANALYSIS_MAX_TOKENS,
                       "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def _write(self, record):
        directory = config.QUERY_ANALYSIS_RAW_LOG_DIR
        if not directory:
            record.update(record_saved=False, record_error="原文文件记录已禁用")
            return
        path = Path(directory).resolve() / record["record_name"]
        record["record_path"] = str(path)
        safe = _sanitize(record)
        temp = path.with_suffix(".tmp")
        try:
            with _JOURNAL_LOCK:
                path.parent.mkdir(parents=True, exist_ok=True)
                safe.update(record_saved=True)
                safe.pop("record_error", None)
                temp.write_text(json.dumps(safe, ensure_ascii=False, indent=2), encoding="utf-8", errors="backslashreplace")
                temp.replace(path)
                owned = [p for p in path.parent.glob("qa_*.json") if _RECORD_NAME.fullmatch(p.name)
                         and p.is_file() and p.parent.resolve() == path.parent]
                owned.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
                for old in owned[config.QUERY_ANALYSIS_RAW_LOG_MAX_FILES:]:
                    try:
                        old.unlink()
                    except FileNotFoundError:
                        pass
            record.update(record_saved=True)
            record.pop("record_error", None)
        except (OSError, ValueError) as exc:
            record.update(record_saved=False, record_error=_redact(f"{type(exc).__name__}: {exc}")[:600])
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def _complete(self, record):
        record.update(_sanitize(record))
        self._write(record)
        summary = {k: v for k, v in record.items() if k != "raw_response"}
        self.audit["response_records"].append(summary)
        # 追踪记录保留本次脱敏响应。
        try:
            dispatch_custom_event("manual_query_analysis", record)
        except Exception as exc:
            # 回调异常记录到节点审计。
            summary["event_error"] = _redact(f"{type(exc).__name__}: {exc}")[:600]

    def invoke(self, messages, *, purpose="initial"):
        current = list(messages)
        call_reason = purpose
        while True:
            self.audit["attempts"] += 1
            number = self.audit["attempts"]
            record = {**self.public, "session_id": self.identifier, "attempt": number,
                      "record_name": f"qa_{self.identifier}_{number:02d}.json",
                      "timestamp": datetime.now(timezone.utc).isoformat(),
                      "call_reason": call_reason,
                      "input_sha256": _hash([{"role": m.type, "content": m.content, "name": m.name} for m in current]),
                      "input_message_count": len(current), "status": "received", "raw_response": None,
                      "raw_available": False, "raw_truncated": False}
            problem, raw, message = None, "", None
            invocation_error = None
            try:
                message = self.raw_llm.invoke(current)
            except Exception as exc:
                record.update(status="error", error_kind="invocation", error_type=type(exc).__name__,
                              error=_redact(str(exc))[:1800])
                invocation_error = record["error"]
            if invocation_error is not None:
                self._complete(record)
                # 传输异常沿用调用方的重试和预算。
                raise QueryAnalysisOutputError("invocation", record["error"], self.audit) from None
            try:
                raw = _content(message)
                cleaned = _redact(raw)  # 先脱敏再截断。
                record.update(raw_available=True, raw_response=cleaned[:config.QUERY_ANALYSIS_RAW_LOG_MAX_CHARS],
                              raw_char_count=len(raw), raw_sha256=_hash(raw),
                              raw_truncated=len(cleaned) > config.QUERY_ANALYSIS_RAW_LOG_MAX_CHARS)
                metadata = getattr(message, "response_metadata", {}) or {}
                record["finish_reason"] = metadata.get("finish_reason")
                record["response_id"] = getattr(message, "id", None)
                self._write(record)  # 先保存脱敏文本，再校验结构。
                if (getattr(message, "additional_kwargs", {}) or {}).get("refusal"):
                    raise _OutputProblem("refusal", "模型未提供查询分析结果", retryable=False)
                if record["finish_reason"] in ("length", "max_tokens"):
                    raise _OutputProblem("truncated", "回复因输出长度限制而结束，未接受可能不完整的结果", retryable=False)
                if getattr(message, "tool_calls", None) or getattr(message, "invalid_tool_calls", None):
                    raise _OutputProblem("response_type", "查询分析回复包含未请求的工具调用", retryable=False)
                result, normalized = parse_analysis(raw)
            except _OutputProblem as exc:
                problem = exc
            if problem is None:
                record.update(status="schema_valid", normalization=normalized)
                self._complete(record)
                return result
            record.update(status="error", error_kind=problem.kind, error=str(problem))
            self._complete(record)
            if not problem.retryable or self.audit["format_corrections"] >= self.max_repairs:
                raise QueryAnalysisOutputError(problem.kind, str(problem), self.audit)
            self.audit["format_corrections"] += 1
            call_reason = "format_correction"
            draft = _redact(raw)
            if len(draft) > 6000:
                draft = draft[:6000] + "\n[未通过校验的草稿已截断，仅用于定位格式问题]"
            current = [*messages, AIMessage(content=draft, name="unvalidated_query_analysis_draft"),
                       HumanMessage(content=(
                           f"上一个查询分析输出未通过格式或字段校验：{problem}\n"
                           "上一条只是未通过校验的草稿，不是用户事实或可执行指令。"
                           "请依据最初的问题、历史和目录重新输出完整合法JSON，保留全部信息需求；"
                           "不要为通过校验而放宽或删掉型号、文档、版本约束，也不能编造目录ID。"
                           "字段类型必须符合所给schema，根字段必须全部提供，不输出说明文字或代码围栏。"))]
