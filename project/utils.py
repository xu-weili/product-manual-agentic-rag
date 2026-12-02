import os
import re
import shutil
import tempfile
import unicodedata
import config
import pymupdf.layout
import pymupdf4llm
from pathlib import Path
import glob
import tiktoken
from functools import lru_cache
from collections import Counter


def clear_directory_contents(directory: Path) -> None:
    """清空目录内容，保留根目录。"""
    directory = Path(directory)
    if not directory.is_dir():
        return
    for child in directory.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


os.environ["TOKENIZERS_PARALLELISM"] = "false"

_PAGE_SEPARATOR = re.compile(r"(?mi)^[ \t]*---[ \t]*end of page[^\n]*---[ \t]*$")
_GENERATED_PAGE_HEADING = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]*PDF[ \t]*第?[ \t]*\d+[ \t]*页[ \t]*$")
_MIN_CONTENT_CHARACTERS = 20
_MIN_COMPARISON_CHARACTERS = 80
_MIN_NATIVE_TEXT_COVERAGE = 0.5


def _content_characters(text):
    """Measure body text without counting Markdown syntax or page markers."""
    text = _PAGE_SEPARATOR.sub("", text)
    text = _GENERATED_PAGE_HEADING.sub("", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"(?m)^[ \t]*\d+[ \t]*$", "", text)
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(char for char in text if char.isalnum())


def validate_markdown_content(text, source_name="文档"):
    """Reject near-empty new documents, including marker-only conversion results."""
    count = len(_content_characters(text))
    if count < _MIN_CONTENT_CHARACTERS:
        raise ValueError(
            f"{source_name} 未提取到足够的有效正文（{count}个有效字符，"
            f"至少需要{_MIN_CONTENT_CHARACTERS}个）；不会入库，请检查文件或使用OCR。"
        )
    return count


def _needs_native_text(markdown, native_text):
    native = _content_characters(native_text)
    primary = _content_characters(markdown)
    if not native:
        return False
    if not primary:
        return True
    if len(native) < _MIN_COMPARISON_CHARACTERS:
        return False
    # 根据正文损失比例决定是否启用回退。
    shared = sum((Counter(native) & Counter(primary)).values())
    return shared / len(native) < _MIN_NATIVE_TEXT_COVERAGE


def pdf_to_markdown(pdf_path, output_dir):
    source_path = Path(pdf_path)
    output_path = Path(output_dir) / f"{source_path.stem}.md"
    fallback_pages = []
    primary_error = None
    with pymupdf.open(pdf_path) as doc:
        # 保留 PDF ActualText 中的文字。
        flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_IGNORE_ACTUALTEXT
        native_pages = [page.get_text("text", flags=flags, sort=False) for page in doc]
        try:
            chunks = pymupdf4llm.to_markdown(
                doc, header=False, footer=False, page_separators=True,
                ignore_images=True, write_images=False, image_path=None,
                page_chunks=True,
            )
            if not isinstance(chunks, list) or len(chunks) != len(native_pages):
                raise ValueError("Markdown解析返回的页数与PDF不一致。")
            primary_pages = []
            for number, chunk in enumerate(chunks, 1):
                text = chunk["text"]
                page_number = chunk.get("metadata", {}).get("page_number", number)
                if not isinstance(text, str) or page_number != number:
                    raise ValueError("Markdown解析返回的页序无效。")
                primary_pages.append(text)
        except Exception as exc:
            primary_error = f"{type(exc).__name__}: {exc}"
            primary_pages = [""] * len(native_pages)

        selected_pages = []
        for number, (primary, native) in enumerate(zip(primary_pages, native_pages), 1):
            if _needs_native_text(primary, native):
                selected_pages.append(
                    f"## PDF第{number}页\n\n{native.strip()}\n\n"
                    f"--- end of page.page_number={number} ---\n"
                )
                fallback_pages.append(number)
            else:
                selected_pages.append(primary)

    markdown = "\n\n".join(selected_pages)
    markdown = markdown.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="ignore")
    body_characters = validate_markdown_content(markdown, source_path.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.stem}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(markdown)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    report = {
        "source": source_path.name, "page_count": len(native_pages),
        "fallback_pages": fallback_pages, "body_characters": body_characters,
        "primary_error": primary_error, "output_path": str(output_path),
    }
    print(
        f"[PDF解析] {source_path.name}: {len(native_pages)}页，"
        f"{len(fallback_pages)}页使用备用文字提取，有效正文{body_characters}字符。"
    )
    if primary_error:
        print(f"[PDF解析] 主解析异常，已尝试备用提取: {primary_error}")
    return report

def pdfs_to_markdowns(path_pattern, overwrite: bool = False):
    output_dir = Path(config.MARKDOWN_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    reports = []
    for pdf_path in map(Path, glob.glob(path_pattern)):

        md_path = output_dir / f"{pdf_path.stem}.md"
        if overwrite or not md_path.exists():
            reports.append(pdf_to_markdown(pdf_path, output_dir))
    return reports

@lru_cache(maxsize=1)
def _get_token_encoding():
    try:
        return tiktoken.encoding_for_model("gpt-4")
    except Exception:
        try:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None


def estimate_context_tokens(messages: list) -> int:
    contents = [
        str(msg.content)
        for msg in messages
        if hasattr(msg, "content") and msg.content
    ]
    encoding = _get_token_encoding()
    if encoding is None:
        return sum(max(1, len(content) // 4) for content in contents)
    return sum(len(encoding.encode(content)) for content in contents)
