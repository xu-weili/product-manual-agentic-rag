"""根据用户表达和实时文档目录确定检索范围。"""
import json
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

_MODEL = re.compile(r"(?<![A-Z0-9])TL[\s-]*[A-Z]+[0-9][A-Z0-9]*(?:-(?!V\d)[A-Z][A-Z0-9]*)*\+?", re.I)
_VERSION = re.compile(r"(?:REV\s*|V)(?:\d+\.)*\d+|(?<!\d)\d+\.\d+\.\d+(?!\d)", re.I)
_KIND = re.compile(r"安装手册|排障手册|用户手册|使用手册|说明书")
_CHAPTER = re.compile(r"附录\s*[A-Za-z一二三四五六七八九十]+|第\s*\d+(?:\.\d+)*\s*[章节]|(?:第\s*)?\d+\.\d+(?:\.\d+)*\s*节", re.I)
_FOLLOWUP = re.compile(r"它|该型号|该设备|这个型号|这个设备|这份|该手册|这本|上述|刚才|前面|继续|同样|那.+呢|那么|换成|改为|支持.+吗|能否|是否支持")
_MODEL_REQUIRED = re.compile(r"恢复出厂|RESET|按.{0,6}(?:秒|多久)|电源规格|输入电压|供电电压", re.I)
_DOC_NOUN = r"(?:手册|说明书|文档|资料)"
_CONTEXT_DOCUMENT = re.compile(
    rf"(?:(?:刚才|前面|先前|上面)(?:的)?)?(?:这|那|该|本|上述|前述|同一)(?:一)?(?:份|本)?{_DOC_NOUN}"
)


def _generic_document_reference(value):
    """识别泛指文档的表达，保留待澄清的未知书名。"""
    value = re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).strip('《》“”"')
    if _CONTEXT_DOCUMENT.fullmatch(value):
        return True
    if re.fullmatch(rf"(?:这些|那些|所有|全部|现有)(?:的)?{_DOC_NOUN}", value):
        return True
    return bool(re.fullmatch(
        rf"(?:你(?:的)?)?(?:知识库|文档库)(?:里|中|内)(?:面)?(?:的)?"
        rf"(?:(?:这些|那些|所有|全部|现有)(?:的)?)?{_DOC_NOUN}", value))


def model_key(value):
    return re.sub(r"[^A-Z0-9+]", "", value.upper())


def identifier_key(value):
    """Normalize separators, while preserving meaningful dots, slashes and plus."""
    return re.sub(r"[\s_-]+", "", unicodedata.normalize("NFKC", value).casefold())


def identifier_in_text(value, text):
    value = identifier_key(value)
    if not value:
        return False
    pattern = r"[\s_-]*".join(re.escape(char) for char in value)
    return bool(re.search(r"(?<![A-Za-z0-9])" + pattern + r"(?![A-Za-z0-9+])", unicodedata.normalize("NFKC", text), re.I))


def identifier_hints(text):
    """Vendor-neutral mixed letter/digit hints, not authoritative model claims."""
    tokens = re.findall(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9]*(?:[._/-][A-Za-z0-9]+)*\+?(?![A-Za-z0-9+])", text)
    found = {}
    for token in tokens:
        if not re.search(r"\d", token) or len(token) > 80:
            continue
        if re.fullmatch(r"(?:REV|V)\d+(?:\.\d+)*(?:[_/-]V\d+(?:\.\d+)*)*", token, re.I):
            continue
        if re.fullmatch(r"(?:IPv?\d+|Wi-?Fi\d+|IEEE[\d.]+|USB[\d.]+)", token, re.I):
            continue
        token = re.sub(r"[-_]V\d+(?:\.\d+)*$", "", token, flags=re.I)
        found.setdefault(identifier_key(token), token)
    return sorted(found.values())


def extract_models(text):
    values = {}
    for match in _MODEL.finditer(_VERSION.sub("", unicodedata.normalize("NFKC", text))):
        name = re.sub(r"\s+", "", match.group()).upper()
        if name.startswith("TL") and not name.startswith("TL-"):
            name = "TL-" + name[2:]
        values.setdefault(model_key(name), name)
    return list(values.values())


def title_key(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"\.(?:pdf|md)$", "", value)
    value = _VERSION.sub("", value)
    value = re.sub(r"tp\s*-?\s*link", "", value)
    return re.sub(r"[^a-z0-9\u4e00-\u9fff+]", "", value)


def _without_models(value):
    return _MODEL.sub("", _VERSION.sub("", value))


def _versions(value):
    return {re.sub(r"^(?:rev\s*|v)", "", m.group(), flags=re.I).lower() for m in _VERSION.finditer(value)}


def _remove_reference(text, reference):
    if re.search(re.escape(reference), text, re.I):
        return re.sub(re.escape(reference), "", text, flags=re.I)
    separator = r"[^A-Za-z0-9\u4e00-\u9fff+]*"
    pattern = separator.join(re.escape(char) for char in title_key(reference))
    return re.sub(pattern, "", text, flags=re.I) if pattern else text


@dataclass(frozen=True)
class DocumentInfo:
    source: str
    aliases: tuple
    models: tuple
    mentioned_models: tuple
    kind: str
    versions: tuple = ()
    title: str = ""
    excerpt: str = ""
    revision: str = ""
    model_hints: tuple = ()

    @property
    def document_id(self):
        return "doc_" + hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:16]


class DocumentCatalog:
    """A refreshed, read-only view of existing parent records; uploads need no reindex."""

    def __init__(self, parent_store_path=None, documents=None):
        self.path = Path(parent_store_path) if parent_store_path is not None else None
        self.documents = list(documents or [])
        self.parents = {}
        self._signature = None
        self.errors = []
        self.refresh()

    @staticmethod
    def describe(source, opening="", full_text=""):
        cover = opening.split("--- end of page", 1)[0]
        cover = re.sub(r"(?m)^#+\s*PDF第\d+页.*$", "", cover)
        aliases = {title_key(source), title_key(_without_models(Path(source).stem))}
        cover_title = re.sub(r"[#*|]", "", _without_models(cover)).strip()
        if len(cover_title) < 240:
            aliases.add(title_key(cover_title))
        # 生成手册类型简称，冲突交由澄清处理。
        aliases.update(_KIND.sub("手册", alias) for alias in tuple(aliases))
        models = extract_models(source + "\n" + cover)
        mentioned = extract_models(full_text or opening)
        kind = _KIND.search(source + "\n" + cover)
        title = re.sub(r"\s+", " ", re.sub(r"[#*|]", "", cover)).strip()
        title = title[:160] if title else Path(source).stem
        excerpt = re.sub(r"\s+", " ", opening).strip()[:600]
        return DocumentInfo(source, tuple(sorted(a for a in aliases if a)), tuple(models),
                            tuple(mentioned), kind.group() if kind else "", tuple(sorted(_versions(source + "\n" + cover))),
                            title, excerpt, hashlib.sha256((full_text or opening).encode("utf-8")).hexdigest(),
                            tuple(identifier_hints(source + "\n" + cover)))

    def cards(self):
        """Metadata only, rebuilt from uploaded records; no per-document code or API."""
        self.refresh()
        return [{"id": d.document_id, "source": d.source, "title": d.title or Path(d.source).stem,
                 "models": list(d.models), "identifier_hints": list(d.model_hints), "kind": d.kind,
                 "versions": list(d.versions), "excerpt": d.excerpt[:320], "revision": d.revision}
                for d in self.documents]

    def model_mentions(self, text, extra=()):
        """Use known identifiers, including non-TL vendors, as verifiable hints."""
        self.refresh()
        values = {v for d in self.documents for v in (*d.models, *d.model_hints)} | set(extra)
        return sorted(v for v in values if identifier_in_text(v, text))

    def check_scope_revision(self, scope):
        self.refresh()
        expected = (scope or {}).get("document_revisions", {})
        current = {d.source: d.revision for d in self.documents}
        if any(current.get(source) != revision for source, revision in expected.items()):
            raise ValueError("SCOPE_STALE: 本轮选定文档已更新或删除，请重新发起查询。")

    def refresh(self):
        if self.path is None:
            return
        files, stats = [], []
        for file in sorted(self.path.glob("*.json")):
            try:
                stat = file.stat()
                files.append(file)
                stats.append((file.name, stat.st_size, stat.st_mtime_ns))
            except OSError:
                continue  # 目录可能在读取时更新。
        signature = tuple(stats)
        if signature == self._signature:
            return
        grouped, parents, errors = {}, {}, []
        for file in files:
            try:
                record = json.loads(file.read_text(encoding="utf-8"))
                source = record.get("metadata", {}).get("source")
                if source:
                    parents[file.stem] = record
                    grouped.setdefault(source, []).append((file.stem, record.get("page_content", "")))
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"{file.name}: {type(exc).__name__}")
        documents = []
        for source, parts in sorted(grouped.items()):
            parts.sort(key=lambda item: int(re.search(r"_p(\d+)$", item[0]).group(1)) if re.search(r"_p(\d+)$", item[0]) else 0)
            documents.append(self.describe(source, parts[0][1], "\n".join(text for _, text in parts)))
        self.documents, self.parents, self.errors = documents, parents, errors
        self._signature = signature

    def model_sources(self, models):
        keys = {model_key(m) for m in models}
        return [d.source for d in self.documents
                if keys.intersection(model_key(m) for m in (*d.models, *d.mentioned_models))]

    def source_text(self, source):
        """Read actual ordered parent text for conservative structural checks."""
        self.refresh()
        parts = [(key, value.get("page_content", "")) for key, value in self.parents.items()
                 if value.get("metadata", {}).get("source") == source]
        def order(part):
            match = re.search(r"_p(\d+)$", part[0])
            return (int(match[1]) if match else -1, part[0])
        return "\n\n".join(text for _, text in sorted(parts, key=order))

    def compatible_sources(self, models):
        keys = {model_key(m) for m in models}
        # 保留封面未列型号的通用手册。
        return [d.source for d in self.documents if not d.models
                or keys.intersection(model_key(m) for m in (*d.models, *d.mentioned_models))]

    def match_title(self, title, models=()):
        key = title_key(title)
        kind = _KIND.search(title)
        title_models = extract_models(title)
        requested = {model_key(m) for m in title_models or models}
        versions = _versions(title)
        matches, fallback = [], []
        for doc in self.documents:
            generic = key in {"安装手册", "用户手册", "排障手册", "使用手册", "说明书", "手册"}
            exact = (doc.kind == key or key == "手册") if generic else key in doc.aliases
            model_and_kind = bool(title_models and requested and kind and kind.group() == doc.kind
                                  and requested.issubset({model_key(m) for m in doc.models}))
            if not versions or versions.issubset(set(doc.versions)):
                if exact:
                    matches.append(doc.source)
                elif model_and_kind:
                    fallback.append(doc.source)
        matches = matches or fallback
        if len(matches) > 1 and requested:
            narrowed = [d.source for d in self.documents if d.source in matches
                        and requested.intersection(model_key(m) for m in (*d.models, *d.mentioned_models))]
            if narrowed:
                matches = narrowed
        return sorted(set(matches))

    def references(self, text):
        references = []
        for match in re.finditer(r"《([^》]+)》|[“\"]([^”\"]+)[”\"]", text):
            title = match.group(1) or match.group(2)
            if re.search(r"手册|说明书|指南|\.pdf", title, re.I) and not _generic_document_reference(title):
                references.append(title.strip())
        if not references:
            references.extend(doc.source for doc in self.documents if doc.source.casefold() in text.casefold())
        if not references:
            match = re.search(r"(?:根据|按照|依据|参考|查阅|按)\s*([^，。！？?；;]{2,90}?(?:手册|说明书))", text)
            if match and not _generic_document_reference(match.group(1)):
                references.append(match.group(1).strip())
        if not references:
            normalized = title_key(text)
            hits = {(normalized.find(alias), normalized.find(alias) + len(alias), alias)
                    for doc in self.documents for alias in doc.aliases if len(alias) >= 7 and alias in normalized}
            selected = []
            for start, end, alias in sorted(hits, key=lambda hit: (-(hit[1] - hit[0]), hit[0])):
                if not any(start < prior_end and end > prior_start for prior_start, prior_end, _ in selected):
                    selected.append((start, end, alias))
            references.extend(alias for _, _, alias in sorted(selected))
        if not references:
            references.extend(re.findall(r"([A-Za-z0-9_\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff.+()-]*\.pdf)", text, re.I))
        return list(dict.fromkeys(references))

    def chapter_match(self, document, hint):
        """Use body headings/positions, never merged H1 metadata, as a soft hint."""
        if not hint:
            return False
        content = document.page_content
        parent = self.parents.get(document.metadata.get("parent_id"), {})
        body = parent.get("page_content", "")
        offset = body.find(content.strip()) if body else -1
        prefix = body[:offset] if offset >= 0 else ""
        pattern = title_key(hint).removeprefix("第").removesuffix("节").removesuffix("章")
        headings = re.findall(r"(?m)^#{1,6}\s+([^\n]+)", prefix + "\n" + content)
        if hint.startswith("附录"):
            roots = re.findall(r"(?m)^#\s+([^\n]+)", prefix)
            if roots and title_key(roots[-1]).startswith(pattern):
                return True
            return any(title_key(h).startswith(pattern) for h in re.findall(r"(?m)^#{1,6}\s+([^\n]+)", content))
        normalized = re.sub(r"\s+", "", hint).removeprefix("第").removesuffix("节").removesuffix("章")
        return any(re.match(rf"(?:第)?{re.escape(normalized)}(?:[章节\s、.]|$)", h.strip()) for h in headings)


class ScopeResolver:
    def __init__(self, catalog):
        self.catalog = catalog

    def resolve(self, text, previous=None):
        self.catalog.refresh()
        previous = previous or {}
        refs = self.catalog.references(text)
        body = text
        for reference in refs:
            body = _remove_reference(body, reference)
        # 书名中的型号只用于定位文档。
        models = extract_models(body) or extract_models(text)
        chapter = _CHAPTER.search(text)
        dependent = bool(_FOLLOWUP.search(text) or _CONTEXT_DOCUMENT.search(text))
        topic = text
        for reference in refs:
            topic = _remove_reference(topic, reference)
        topic = _CHAPTER.sub("", _without_models(topic)).strip(" 《》“”\"，。")
        scope = {"mode": "all", "models": models, "allowed_sources": [], "preferred_sources": [],
                 "chapter_hint": chapter.group().strip() if chapter else "", "origin": "current" if models or refs else "all",
                 "requested_documents": refs, "topic": topic, "needs_clarification": False, "clarification": ""}
        for reference in refs:
            matches = self.catalog.match_title(reference, models)
            if len(matches) != 1:
                choices = "、".join(matches[:5])
                reason = f"有多份文档匹配“{reference}”：{choices}。请指定具体手册或型号。" if matches else f"知识库目录中没有找到“{reference}”。请确认手册名称，或上传对应手册。"
                return self._clarify(scope, reason)
            scope["allowed_sources"].extend(matches)
        scope["allowed_sources"] = sorted(set(scope["allowed_sources"]))
        document_reference = bool(re.search(r"这份|该手册|这本|本手册|上述手册|同一份", text)
                                  or _CONTEXT_DOCUMENT.search(text))
        if not refs and document_reference and len(previous.get("allowed_sources", [])) > 1:
            return self._clarify(scope, "前面涉及多份可能的手册，请明确这次指的是哪一份。")
        if models and not refs and document_reference and previous.get("mode") == "document":
            scope["allowed_sources"] = list(previous.get("allowed_sources", []))
            scope["requested_documents"] = list(previous.get("requested_documents", []))
            scope["origin"] = "context"
        if not models and re.search(r"另一个型号|其他型号|别的型号", text):
            return self._clarify(scope, "请明确要改问的设备型号。")
        if not models and not refs and dependent:
            if not previous.get("models") and not previous.get("allowed_sources"):
                return self._clarify(scope, "请说明你指的是哪个型号或哪份手册，以便查找对应资料。")
            if len(previous.get("models", [])) > 1:
                return self._clarify(scope, "前面涉及多个型号，请明确这次问的是哪一个型号。")
            for name in ("models", "allowed_sources", "preferred_sources", "requested_documents"):
                scope[name] = list(previous.get(name, []))
            scope.update(chapter_hint=scope["chapter_hint"] or previous.get("chapter_hint", ""), origin="context")
        # 用户切换型号时更新文档和章节范围。
        if models and not refs and not scope["allowed_sources"]:
            known = self.catalog.model_sources(models)
            if not known:
                return self._clarify(scope, f"现有文档目录和正文未找到型号 {'、'.join(models)}。请确认型号或提供对应手册。")
            scope["preferred_sources"] = known
            scope["allowed_sources"] = self.catalog.compatible_sources(models)
        if scope["models"] and scope["allowed_sources"]:
            requested = {model_key(m) for m in scope["models"]}
            selected = [d for d in self.catalog.documents if d.source in scope["allowed_sources"]]
            covered = {model_key(m) for d in selected for m in (*d.models, *d.mentioned_models)}
            if selected and all(d.models for d in selected) and not requested.issubset(covered):
                return self._clarify(scope, "指定手册与本轮型号不匹配，请确认是更换手册还是更换型号。")
        if not scope["models"] and not scope["allowed_sources"] and _MODEL_REQUIRED.search(text):
            return self._clarify(scope, "这项操作或参数可能因型号而不同，请提供设备型号或指定手册。")
        explicit_document = bool(refs) or (scope["origin"] == "context" and previous.get("mode") == "document")
        scope["mode"] = "document" if explicit_document else "model" if scope["models"] else "all"
        residual = re.sub(r"根据|按照|依据|参考|请问|请|那么|那|换成|改为|改成|换个|型号|设备|这份|这本|这个|同一份|手册|里面|中|里|在|的|呢|吗|它|该", "", topic)
        residual = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]", "", residual)
        if previous.get("topic") and (dependent or not residual.strip()):
            scope["topic"] = previous["topic"] if not residual else topic
        return scope

    @staticmethod
    def _clarify(scope, message):
        return {**scope, "needs_clarification": True, "clarification": message}

    def for_query(self, query, scope):
        result = {k: list(v) if isinstance(v, list) else v for k, v in scope.items()}
        models = extract_models(query)
        selected = [m for m in models if model_key(m) in {model_key(x) for x in scope.get("models", [])}]
        if selected and len(scope.get("models", [])) > 1:
            result["models"] = selected
            result["preferred_sources"] = self.catalog.model_sources(selected)
            if scope.get("mode") == "model":
                result["allowed_sources"] = sorted(set(scope["allowed_sources"]).intersection(self.catalog.compatible_sources(selected)))
        if len(scope.get("allowed_sources", [])) > 1:
            references = self.catalog.references(query)
            narrowed = {source for reference in references for source in self.catalog.match_title(reference, selected)
                        if source in scope["allowed_sources"]}
            if narrowed:
                result["allowed_sources"] = sorted(narrowed)
        return result


def scope_prompt(scope):
    return "本轮检索范围（由用户问题和实际文档目录解析，优先于历史范围）：\n" + json.dumps(scope or {}, ensure_ascii=False)
