"""界面主题与局部样式；使用系统字体，不依赖外部字体服务。"""
import gradio as gr


def create_theme():
    return gr.themes.Soft(
        primary_hue="blue", secondary_hue="blue", neutral_hue="slate",
        font=[gr.themes.Font(name) for name in ("Microsoft YaHei", "PingFang SC", "system-ui", "sans-serif")],
        font_mono=[gr.themes.Font(name) for name in ("Consolas", "ui-monospace", "monospace")],
    ).set(
        body_background_fill="#f5f7fb", body_background_fill_dark="#f5f7fb",
        body_text_color="#1e293b", body_text_color_dark="#1e293b",
        body_text_color_subdued="#64748b", body_text_color_subdued_dark="#64748b",
        block_background_fill="#ffffff", block_background_fill_dark="#ffffff",
        block_border_color="#e2e8f0", block_border_color_dark="#e2e8f0",
        block_label_text_color="#475569", block_label_text_color_dark="#475569",
        input_background_fill="#ffffff", input_background_fill_dark="#ffffff",
        input_border_color="#dce3ee", input_border_color_dark="#dce3ee",
        input_placeholder_color="#94a3b8", input_placeholder_color_dark="#94a3b8",
        button_primary_background_fill="#2563eb", button_primary_background_fill_dark="#2563eb",
        button_primary_background_fill_hover="#1d4ed8", button_primary_background_fill_hover_dark="#1d4ed8",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill="#ffffff", button_secondary_background_fill_dark="#ffffff",
        button_secondary_text_color="#475569", button_secondary_text_color_dark="#475569",
        block_shadow="none", block_shadow_dark="none",
    )


custom_css = """
.gradio-container {
    width: 100% !important;
    max-width: 1160px !important;
    margin: 0 auto !important;
    padding: 28px 28px 20px !important;
    color: #1e293b;
}
.gradio-container .main { width: 100% !important; max-width: none !important; padding: 0 !important; }
.gradio-container button, .gradio-container textarea { font-family: inherit; }
.gradio-container button { transition: background-color .15s, border-color .15s; }
.gradio-container :focus-visible { outline: 2px solid #93b4fa; outline-offset: 3px; }
#manual-header { border: 0; padding: 0; background: transparent; }
.manual-header { display: flex; align-items: center; gap: 15px; padding: 6px 0 25px; }
.brand-mark {
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    width: 48px; height: 48px; border-radius: 14px; background: #e8efff; color: #2563eb;
}
.brand-mark svg { width: 27px; height: 27px; }
.manual-header h1 { margin: 0; font-size: 25px; line-height: 1.45; letter-spacing: -.5px; font-weight: 700; color: #17243a; }
.manual-header p { margin: 5px 0 0; color: #64748b; font-size: 13px; line-height: 1.65; }
.header-caption { margin-left: auto; font-size: 12px; color: #64748b; white-space: nowrap; }
#workspace-tabs { background: transparent; border: none; }
#workspace-tabs [role="tablist"] {
    border-bottom: 1px solid #e2e8f0; gap: 8px; padding-bottom: 12px; margin-bottom: 22px;
}
#workspace-tabs [role="tablist"] button { border: none; border-radius: 9px; padding: 10px 21px; font-size: 14px; color: #64748b; }
#workspace-tabs [role="tablist"] button[aria-selected="true"] { background: #e8efff; color: #2563eb; font-weight: 600; }
#workspace-tabs > .tabitem { padding: 0; border: 0; background: transparent; }
#document-layout { gap: 22px; align-items: stretch; }
.surface-card {
    background: #fff !important; border: 1px solid #e2e8f0 !important; border-radius: 16px !important;
    padding: 24px !important; box-shadow: 0 3px 15px rgba(23, 43, 77, .025);
    gap: 16px !important;
}
.panel-heading { border: 0 !important; background: transparent !important; padding: 0 !important; }
.panel-heading h2, .panel-heading h3 { margin: 0 0 7px !important; color: #1e293b; font-size: 17px !important; font-weight: 650; }
.panel-heading p { margin: 0 !important; color: #64748b; font-size: 13px; line-height: 1.7; }
#manual-file-upload { border: 1px dashed #c6d4ed; border-radius: 12px; background: #f8faff; }
#manual-file-upload:hover { border-color: #89aaf0; background: #f3f7ff; }
#add-documents-btn { border-radius: 10px; min-height: 42px; box-shadow: none; font-weight: 600; }
.minor-note { padding: 0 !important; background: transparent !important; border: 0 !important; }
.minor-note p { font-size: 12px !important; color: #7b8798 !important; line-height: 1.7; margin: 0; }
#file-list-box { border: 0; box-shadow: none; padding: 0; background: #fff; }
#file-list-box textarea {
    background: #f8fafc; border: 1px solid #edf0f5; border-radius: 10px;
    padding: 14px; font-size: 13px; line-height: 1.9; color: #475569;
}
#library-actions { gap: 10px; align-items: stretch; }
#library-actions button { min-height: 38px; padding: 8px 6px; border-radius: 9px; font-size: 13px; line-height: 20px; box-shadow: none; }
#refresh-library-btn { color: #475569; background: #fff; border: 1px solid #dce3ee; }
#delete-document-btn, #clear-library-btn { color: #b45353 !important; background: #fff !important; border: 1px solid #ead7d7 !important; }
#delete-document-btn:hover, #clear-library-btn:hover { background: #fff7f7 !important; border-color: #dbb5b5 !important; }
#upload-status { background: transparent; border: 0; padding: 0; }
.upload-status-card { border: 1px solid #e5eaf3; background: #f8faff; border-radius: 12px; padding: 17px; min-height: 135px; }
.upload-status-heading { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 12px; }
.upload-status-title { font-size: 13px; font-weight: 600; color: #475569; }
.status-tag { padding: 3px 8px; border-radius: 5px; color: #64748b; background: #edf1f7; font-size: 11px; }
.is-running .status-tag { background: #e8efff; color: #2563eb; }
.is-finished .status-tag { background: #e6f5ee; color: #18794e; }
.is-failed .status-tag { background: #fff1e6; color: #a35d20; }
.upload-status-description { font-size: 12px; line-height: 1.85; color: #64748b; white-space: pre-wrap; overflow-wrap: anywhere; }
.is-failed .upload-status-description { color: #9a6026; }
.upload-status-details { margin-top: 8px; font-size: 11px; line-height: 1.7; color: #7b8798; }
.upload-status-card progress { appearance: auto; width: 100%; height: 8px; margin-top: 12px; accent-color: #2563eb; border-radius: 6px; overflow: hidden; }
.upload-status-card.is-finished progress { accent-color: #26996a; }
.upload-status-card progress::-webkit-progress-bar { background: #e5ebf6; border-radius: 6px; }
.upload-status-card progress::-webkit-progress-value { background: #487cec; border-radius: 6px; }
.upload-status-card.is-finished progress::-webkit-progress-value { background: #26996a; }
#chat-panel { gap: 18px !important; }
#manual-chatbot { border: 1px solid #dce3ee; border-radius: 12px; background: #f8fafc; }
#manual-chatbot .prose { font-size: 14px; line-height: 1.85; }
#manual-chatbot .prose p { margin-bottom: .75em; }
#manual-chatbot .prose pre { border: 1px solid #e5eaf3; border-radius: 8px; }
#manual-chatbot .prose table { font-size: 13px; }
.chat-empty { max-width: 410px; margin: auto; padding: 24px 15px; text-align: center; }
.chat-empty-icon { width: 42px; height: 42px; margin: 0 auto 17px; color: #7295da; }
.chat-empty h3 { font-size: 18px; font-weight: 600; color: #334155; margin: 0 0 10px; }
.chat-empty p { font-size: 13px; line-height: 1.9; color: #8490a3; margin: 0; }
#manual-chat-input {
    border: 1px solid #b8c7dd !important; border-radius: 12px !important;
    background: #fff !important; padding: 10px 12px !important;
    box-shadow: 0 2px 8px rgba(30, 58, 95, .04) !important;
}
#manual-chat-input::before { content: "输入问题"; display: block; margin-bottom: 4px; font-size: 13px; line-height: 20px; font-weight: 600; color: #475569; }
#manual-chat-input:focus-within { border-color: #2563eb !important; box-shadow: 0 0 0 3px #dbeafe !important; }
#manual-chat-input textarea {
    min-height: 64px; font-size: 14px; line-height: 1.75; padding: 10px 4px;
    border: 0 !important; background: transparent !important;
}
#manual-chat-input textarea:focus-visible { outline: none; box-shadow: none; }
#manual-chat-input button {
    min-height: 34px; min-width: 64px; padding: 6px 14px; border: 1px solid #2563eb;
    border-radius: 8px; background: #2563eb; color: #fff; font-size: 13px; box-shadow: none;
}
#manual-chat-input button:hover { background: #1d4ed8; border-color: #1d4ed8; }
#manual-chat-input button:disabled { opacity: .55; }
#question-examples { border: 0; background: transparent; }
#question-examples .example-question { min-height: 35px; border: 1px solid #e2e8f0; border-radius: 8px; color: #64748b; background: #f8fafc; font-size: 12px; box-shadow: none; }
#question-examples .example-question:hover { color: #2563eb; border-color: #bacef6; background: #f3f7ff; }
#manual-footer { border: 0; padding: 6px 0 0; background: transparent; }
#manual-footer p { text-align: center; color: #94a3b8; font-size: 11px; line-height: 1.8; }
@media (max-width: 800px) {
    .gradio-container { padding: 20px 16px 16px !important; }
    .manual-header { padding-bottom: 19px; gap: 12px; }
    .manual-header h1 { font-size: 21px; }
    .header-caption { display: none; }
    .surface-card { padding: 20px !important; }
    #upload-panel, #library-panel { min-width: 0 !important; flex-basis: 100% !important; }
}
@media (max-width: 480px) {
    .gradio-container { padding: 14px 10px !important; }
    .manual-header h1 { font-size: 19px; }
    .manual-header p { font-size: 12px; }
    .brand-mark { width: 40px; height: 40px; border-radius: 11px; }
    .surface-card { padding: 16px !important; }
    #workspace-tabs [role="tablist"] button { padding: 9px 16px; }
}
"""
