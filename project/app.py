import sys
import os
import logging

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# 屏蔽生成器上下文退出时的 OTel 分离警告。
class _SuppressOtelDetachWarning(logging.Filter):
    def filter(self, record):
        return "Failed to detach context" not in record.getMessage()

logging.getLogger("opentelemetry.context").addFilter(_SuppressOtelDetachWarning())

from ui.css import custom_css, create_theme
from ui.gradio_app import create_gradio_ui

if __name__ == "__main__":
    print("\n🔨 正在创建 RAG 助手...")
    demo = create_gradio_ui()
    print("\n🚀 正在启动 RAG 助手...")
    demo.launch(css=custom_css, theme=create_theme())
