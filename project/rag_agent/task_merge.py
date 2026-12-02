"""合并可逐字验证的同范围子任务，保留各项原始需求。"""
from copy import deepcopy
import hashlib
import json
import re

from .retrieval_scope import extract_models, model_key


POLICY_VERSION = "source-verified-literal-v1"
_CHAPTER = re.compile(r"(?:第\s*)?(\d+\.\d+(?:\.\d+)+)\s*节")
_PAIR = re.compile(r"第\s*(\d+)\s*(?:项\s*)?(?:和|与|及|、)\s*(?:第\s*)?(\d+)\s*项")
_SINGLE_ITEM = re.compile(r"第\s*(\d+)\s*项")
_HEADING = re.compile(r"(?m)^[ \t]*(?:#{1,6}[ \t]+)?(\d+(?:\.\d+){1,4})(?:[ \t]+([^\n]+))?[ \t]*$")
_ITEM = re.compile(r"(?m)^[ \t]*(\d{1,2})[ \t]*(?:、|[.)）])[ \t]*(?:\n|(?=\S))")
_VERSION = re.compile(r"(?:REV\s*|V)(?:\d+\.)*\d+|(?<!\d)\d+\.\d+\.\d+(?!\d)", re.I)


def _literal_key(text):
    # 比较时保留大小写及内部空格。
    return text.strip()


def _versions(text):
    return {re.sub(r"\s+", "", m.group()).upper() for m in _VERSION.finditer(text)}


def _clauses(text):
    return [part.strip() for part in re.split(r"[？?。；;！!]", text) if part.strip()]


def _body_after_scope(text, reference, chapter, allowed_items):
    """Only strip a literal, leading document/chapter/item locator."""
    titles = [m.group(1) for m in re.finditer(r"《([^》]+)》", text)]
    if titles != [reference]:
        return None
    if _CHAPTER.findall(text) != [chapter]:
        return None
    prefix = re.match(
        rf"^\s*(?:(?:请)?(?:根据|按照|依据|参考))?\s*《{re.escape(reference)}》\s*"
        rf"(?:第\s*)?{re.escape(chapter)}\s*节\s*", text)
    if not prefix:
        return None
    rest = text[prefix.end():]
    pair = _PAIR.match(rest)
    single = _SINGLE_ITEM.match(rest)
    if pair:
        if [int(pair[1]), int(pair[2])] != allowed_items:
            return None
        rest = rest[pair.end():]
    elif single:
        # 子问题需保留原问题的完整证据范围。
        return None
    rest = re.sub(r"^(?:中|的)?\s*[，,:：]?\s*", "", rest, count=1)
    # 保留额外的定位与限定条件。
    if _PAIR.search(rest) or _SINGLE_ITEM.search(rest) or "《" in rest or "》" in rest:
        return None
    return rest


def _section_title(text, heading, end):
    if heading.group(2):
        return heading.group(2).strip()
    return next((line.strip() for line in text[heading.end():end].splitlines() if line.strip()), "")


def _verified_fault_section(text, chapter, requested_items):
    """核验正文中的唯一故障章节和连续条目编号。"""
    headings = list(_HEADING.finditer(text))
    candidates = []
    ancestor = chapter.rsplit(".", 1)[0]
    for i, heading in enumerate(headings):
        if heading[1] != chapter:
            continue
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        title = _section_title(text, heading, end)
        parents = [(j, h) for j, h in enumerate(headings[:i]) if h[1] == ancestor]
        if not parents or len(title) > 60 or not re.search(r"排查|排障|解决|处理", title):
            continue
        j, parent = parents[-1]
        if any(not h[1].startswith(ancestor + ".") for h in headings[j + 1:i]):
            continue
        fault = _section_title(text, parent, headings[j + 1].start())
        if len(fault) > 80 or not re.search(r"故障|失败|异常|无法|不亮|不通|掉线|不工作", fault):
            continue
        if re.search(r"常见|目录|概述|FAQ|\.\.{2}", title + fault, re.I):
            continue
        body = text[heading.end():end]
        items = list(_ITEM.finditer(body))
        numbers = [int(m[1]) for m in items]
        if not numbers or numbers != list(range(1, len(numbers) + 1)):
            continue
        if not set(requested_items).issubset(numbers) or len(body) > 8000:
            continue
        snippets = [body[m.end():items[k + 1].start() if k + 1 < len(items) else len(body)]
                    for k, m in enumerate(items) if int(m[1]) in requested_items]
        if any(len(re.sub(r"\s+", "", value)) < 8 for value in snippets):
            continue
        candidates.append({"fault_heading": fault, "chapter_title": title, "item_numbers": requested_items,
                           "section_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                           "section_models": extract_models(fault + "\n" + body)})
    return candidates[0] if len(candidates) == 1 else None


def plan_research_tasks(original, questions, scope, query_scopes, catalog=None, *,
                        enabled=True, max_tools=5, max_iterations=6):
    """Return an auditable plan, preserving every input question on abstention."""
    audit = {"policy_version": POLICY_VERSION, "enabled": bool(enabled), "accepted": False,
             "before_count": len(questions), "after_count": len(questions), "reason": "not_checked"}
    plan = {"rewrittenQuestions": list(questions), "unmergedQuestions": list(questions),
            "query_scopes": deepcopy(query_scopes), "task_components": [[q] for q in questions],
            "task_merge_audit": audit}

    def decline(reason):
        audit["reason"] = reason
        return plan

    if not enabled:
        return decline("disabled")
    if len(questions) != 2:
        return decline("requires_exactly_two_tasks")
    if not isinstance(original, str) or any(not isinstance(q, str) or not q.strip() for q in questions):
        return decline("invalid_question")
    if len(original) > 1200 or sum(map(len, questions)) > 2400:
        return decline("question_too_long")
    if max_tools < 5 or max_iterations < 6:
        return decline("insufficient_shared_research_budget")
    if (not catalog or scope.get("mode") != "document" or scope.get("origin") != "current"
            or scope.get("needs_clarification") or len(scope.get("allowed_sources", [])) != 1
            or len(scope.get("requested_documents", [])) != 1):
        return decline("requires_one_current_explicit_document")
    try:
        catalog.refresh()
    except (OSError, ValueError, TypeError, AttributeError):
        return decline("catalog_unavailable")
    if catalog.errors:
        return decline("catalog_read_errors")
    source = scope["allowed_sources"][0]
    reference = scope["requested_documents"][0]
    root_models = {model_key(m) for m in scope.get("models", [])}
    if len(root_models) > 1:
        return decline("multiple_models")
    if catalog.references(original) != [reference] or catalog.match_title(reference, scope.get("models", [])) != [source]:
        return decline("document_reference_not_unique")
    chapters = _CHAPTER.findall(original)
    if len(chapters) != 1 or _CHAPTER.findall(scope.get("chapter_hint", "")) != chapters:
        return decline("requires_one_precise_explicit_chapter")
    chapter = chapters[0]
    pairs = list(_PAIR.finditer(original))
    if len(pairs) != 1:
        return decline("requires_explicit_adjacent_item_pair")
    item_numbers = [int(pairs[0][1]), int(pairs[0][2])]
    if item_numbers[1] != item_numbers[0] + 1:
        return decline("items_not_adjacent")
    audit.update(source=source, chapter=chapter, requested_items=item_numbers)
    if len(query_scopes) != 2:
        return decline("missing_child_scopes")
    for query, child in zip(questions, query_scopes):
        if (child.get("mode") != "document" or child.get("origin") != "current"
                or child.get("needs_clarification") or child.get("allowed_sources") != [source]
                or child.get("requested_documents") != [reference]
                or child.get("chapter_hint") != scope.get("chapter_hint")
                or {model_key(m) for m in child.get("models", [])} != root_models):
            return decline("child_scope_differs")
        if catalog.references(query) != [reference]:
            return decline("child_document_differs")
        # 同时核对改写文本中的实际范围。
        if ({model_key(m) for m in extract_models(query)} != {model_key(m) for m in extract_models(original)}
                or not _versions(query).issubset(_versions(original))):
            return decline("raw_model_or_version_differs")
    try:
        section = _verified_fault_section(catalog.source_text(source), chapter, item_numbers)
    except (OSError, ValueError, TypeError, AttributeError):
        return decline("source_text_unavailable")
    if section is None:
        return decline("source_fault_section_not_unambiguous")
    if {model_key(m) for m in section.pop("section_models")} - root_models:
        return decline("source_section_has_other_models")
    audit["source_anchor"] = section
    original_body = _body_after_scope(original, reference, chapter, item_numbers)
    requirements = _clauses(original_body) if original_body is not None else []
    if len(requirements) != 2:
        return decline("requires_exactly_two_explicit_requirement_clauses")
    keys = [_literal_key(value) for value in requirements]
    if len(set(keys)) != 2:
        return decline("requirements_not_distinct")
    mapping = []
    for query in questions:
        body = _body_after_scope(query, reference, chapter, item_numbers)
        clauses = _clauses(body) if body is not None else []
        if len(clauses) != 1 or _literal_key(clauses[0]) not in keys:
            return decline("requirements_not_literal")
        mapping.append(keys.index(_literal_key(clauses[0])))
    if sorted(mapping) != [0, 1]:
        return decline("requirements_not_covered_once_each")
    # 使用原问题检索，分别保留两项改写需求。
    plan.update(rewrittenQuestions=[original], query_scopes=[deepcopy(scope)], task_components=[list(questions)])
    audit.update(accepted=True, reason="verified_adjacent_fault_items_and_literal_requirements",
                 after_count=1, requirement_mapping=mapping)
    return plan


def task_requirements_prompt(components):
    if len(components or []) <= 1:
        return ""
    return ("\n\n本分支合并了下列两个子问题，原文作为需求清单保留：\n"
            + json.dumps(components, ensure_ascii=False, indent=2)
            + "\n必须逐项覆盖两个子问题的条件、否定、型号和版本，只回答用户所问。"
              "不要把有新片段当成需求已覆盖；缺少某项依据时仍可定向补检，"
              "不能因合并省略要求或猜测答案。受工具预算限制无法补全时，明确指出缺少哪一项依据。")
