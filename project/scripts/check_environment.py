"""运行前检查：默认离线；可选只读取 Ollama 模型清单，不调用付费 API。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import runpy
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def dependency_issues():
    """只查项目列出的精确版本；不导入模型或代替 pip 的传递依赖检查。"""
    issues = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^;\s]+)", line)
        if not match:
            issues.append("无法检查的依赖声明，请检查 requirements.txt")
            continue
        name, expected = match.groups()
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            issues.append(f"缺少 {name}（要求 {expected}）")
        else:
            if actual != expected:
                issues.append(f"{name} 当前 {actual}，本项目记录版本 {expected}")
    return issues


def model_issues(cfg):
    if not cfg["RERANK_ENABLED"]:
        return []
    path = Path(cfg["RERANK_MODEL_PATH"])
    try:
        manifest = json.loads((path / "model_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["缺少或无法读取重排序模型清单，请运行 python project/scripts/prepare_reranker.py --download"]
    if not isinstance(manifest, dict):
        return ["重排序模型清单应为 JSON 对象"]
    if manifest.get("model_id") != cfg["RERANK_MODEL_ID"] or manifest.get("revision") != cfg["RERANK_MODEL_REVISION"]:
        return ["重排序清单与配置的模型/修订不一致"]
    hashes = manifest.get("files_sha256", {})
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", cfg["RERANK_MODEL_FILE"]}
    if not isinstance(hashes, dict) or not required <= hashes.keys():
        return ["重排序模型清单不完整"]
    if hashes[cfg["RERANK_MODEL_FILE"]] != cfg["RERANK_MODEL_SHA256"]:
        return ["重排序权重清单与固定 SHA256 不一致"]
    issues = []
    for name in sorted(required):
        file = path / name
        try:
            valid = file.is_file() and digest(file) == hashes[name]
        except OSError:
            valid = False
        if not valid:
            issues.append(f"重排序文件缺失或校验失败：{name}")
    return issues


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def check_ollama(model):
    """只请求配置的 Ollama /api/tags，无推理、下载或对话模型调用。"""
    address = os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
    if "://" not in address:
        address = "http://" + address
    try:
        url = urlsplit(address)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("invalid_address")
        opener = build_opener(ProxyHandler({}), NoRedirect())
        request = Request(address.rstrip("/") + "/api/tags", headers={"Accept": "application/json"})
        with opener.open(request, timeout=4) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("oversized_response")
        data = json.loads(raw)
        names = {str(m.get("name") or m.get("model") or "") for m in data["models"]}
    except Exception as exc:
        # 网络异常不打印原始 URL、请求头或服务回复，避免暴露凭据。
        return False, f"无法读取 Ollama 模型清单（{type(exc).__name__}）；检查 OLLAMA_HOST 与服务状态。"
    if model not in names and (model + ":latest") not in names:
        return False, f"Ollama 中未找到 {model}；先运行 ollama pull {model}。"
    return True, f"Ollama 已安装 {model}；本检查未执行真实向量化。"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-ollama", action="store_true", help="额外读取 Ollama 服务模型清单；仍不调用对话/裁判 API")
    args = parser.parse_args(argv)
    errors = []

    def show(ok, message):
        print(f"[{'通过' if ok else '未通过'}] {message}")
        if not ok:
            errors.append(message)

    show(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]}（当前配置建议使用 3.11）")
    issues = dependency_issues()
    show(not issues, "项目直接依赖版本检查" + ("：" + "；".join(issues) if issues else "通过"))
    try:
        from dotenv import load_dotenv
    except ImportError:
        show(False, "缺少 python-dotenv，请先安装项目依赖。")
        return 1
    env_path = ROOT / "project/.env"
    load_dotenv(env_path, override=False)
    cfg = runpy.run_path(str(ROOT / "project/config.py"))
    key = cfg["OPENAI_API_KEY"].strip()
    show(bool(key) and key not in ("在本地填写实际密钥", "your_api_key", "your_api_key_here"), "对话 API Key 已设置（不显示内容）")
    try:
        address = urlsplit(cfg["OPENAI_BASE_URL"])
        host = address.hostname or ""
        valid = address.scheme in ("http", "https") and bool(host) and not host.endswith(".example")
        valid = valid and not address.username and not address.password and not address.query and not address.fragment
        valid = valid and not address.path.rstrip("/").endswith("/chat/completions")
    except ValueError:
        valid = False
    show(valid, "对话 API 基址格式检查；未向该接口发送请求")
    show(bool(str(cfg["LLM_MODEL"]).strip()), "对话模型名称已配置；本检查不验证线路可用性")
    if not env_path.exists():
        print("[提示] project/.env 不存在；本次使用进程环境变量和代码默认值。")

    if cfg["RERANK_ENABLED"]:
        problems = model_issues(cfg)
        show(not problems, "重排序本地文件与 SHA256 检查" + ("：" + "；".join(problems) if problems else "通过"))
    else:
        print("[跳过] 重排序已关闭，未校验模型文件；当前配置与候选30评测配置不同。")
    pending = Path(cfg["SPARSE_STATS_PATH"] + ".pending.json")
    if pending.exists():
        print("[提示] 存在稀疏状态恢复意图，应用启动会核对恢复；本检查未修改文件。")
    if Path(cfg["QDRANT_DB_PATH"]).exists() and not Path(cfg["SPARSE_STATS_PATH"]).exists():
        print("[提示] 数据库目录存在但未见统计文件；若实际非空，启动将报恢复错误。")
    if cfg["LANGFUSE_ENABLED"]:
        print("[提示] Langfuse 已启用；真实应用初始化可能连接配置的观测服务。")
    if args.check_ollama:
        show(*check_ollama(cfg["DENSE_MODEL"]))
    else:
        print("[提示] 默认离线检查；未连接 Ollama。可加 --check-ollama 检查服务与模型清单。")

    print(f"\n检查结束：{len(errors)} 项未通过。未打开知识库，未调用对话/裁判 API。")
    print("此检查不代替 pip check、真实 Embedding、问答或容器端到端验证。")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
