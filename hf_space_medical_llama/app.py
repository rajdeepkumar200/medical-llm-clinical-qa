from __future__ import annotations

import html
import os
import threading
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import HfApi, login

try:
    from huggingface_hub.errors import HfHubHTTPError
except ImportError:  # older huggingface_hub versions
    try:
        from huggingface_hub.utils import HfHubHTTPError
    except ImportError:

        class HfHubHTTPError(Exception):
            pass

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

BASE_MODEL = os.getenv("BASE_MODEL", "meta-llama/Llama-3.2-1B-Instruct")
ADAPTER_REPO_ID = os.getenv("ADAPTER_REPO_ID", "RajdeepSingh-ai/medical-llama-medical-qa")
HF_TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGINGFACE_HUB_TOKEN")
    or os.getenv("HUGGINGFACE_TOKEN")
)
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "160"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.05"))
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a careful medical assistant. Give concise, evidence-aware answers and note when professional care is needed.",
)

MODEL = None
TOKENIZER = None
_PIPELINE_LOCK = threading.Lock()
AUTHENTICATED_USER = None
AUTH_ERROR = None

if HF_TOKEN:
    try:
        login(token=HF_TOKEN)
        AUTHENTICATED_USER = HfApi().whoami(token=HF_TOKEN)["name"]
    except HfHubHTTPError as exc:
        AUTH_ERROR = f"Invalid Hugging Face token in Space secret: {exc}"
    except Exception as exc:
        AUTH_ERROR = f"Unable to validate Hugging Face token: {exc}"


def build_prompt(question: str) -> str:
    return (
        "<s>[INST] <<SYS>>\n"
        f"{SYSTEM_PROMPT}\n"
        "<</SYS>>\n\n"
        f"{question.strip()} [/INST]"
    )


def load_tokenizer(model_name: str):
    if not HF_TOKEN:
        raise RuntimeError(
            "Missing Hugging Face token. Add a Space secret named HF_TOKEN or HUGGINGFACE_HUB_TOKEN."
        )
    if AUTH_ERROR:
        raise RuntimeError(AUTH_ERROR)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(base_model: str, adapter_repo_id: str):
    if not HF_TOKEN:
        raise RuntimeError(
            "Missing Hugging Face token. Add a Space secret named HF_TOKEN or HUGGINGFACE_HUB_TOKEN."
        )
    if AUTH_ERROR:
        raise RuntimeError(AUTH_ERROR)
    # bitsandbytes 4-bit is CUDA-only; on CPU Spaces it crashes inside
    # transformers (_validate_bnb_multi_backend_availability frozenset bug),
    # so quantize only when a GPU is present and load float32 on CPU.
    if torch.cuda.is_available():
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=quantization_config,
            device_map="auto",
            token=HF_TOKEN,
            torch_dtype=torch.bfloat16,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            token=HF_TOKEN,
            torch_dtype=torch.float32,
        )
    model.config.use_cache = False
    return PeftModel.from_pretrained(model, adapter_repo_id, token=HF_TOKEN)


def get_pipeline():
    global MODEL, TOKENIZER
    if MODEL is None or TOKENIZER is None:
        with _PIPELINE_LOCK:
            if MODEL is None or TOKENIZER is None:
                print("Loading tokenizer...", flush=True)
                TOKENIZER = load_tokenizer(BASE_MODEL)
                print("Loading base model + adapter...", flush=True)
                MODEL = load_model(BASE_MODEL, ADAPTER_REPO_ID)
                print("Model loaded.", flush=True)
    return MODEL, TOKENIZER


def respond_stream(message: str):
    """Yield the answer token by token so the UI never sits blank on CPU."""
    if MODEL is None:
        yield THINKING_HTML
    model, tokenizer = get_pipeline()
    prompt = build_prompt(message)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    errors = []

    def run_generation():
        try:
            print("Generating answer...", flush=True)
            model.generate(**generation_kwargs)
            print("Generation finished.", flush=True)
        except Exception as exc:  # surface thread errors instead of hanging
            errors.append(exc)
            print(f"Generation error: {exc!r}", flush=True)
            try:
                streamer.end()
            except Exception:
                pass

    thread = threading.Thread(target=run_generation, daemon=True)
    thread.start()
    answer = ""
    for chunk in streamer:
        if chunk:
            answer += chunk
            yield answer.strip()
    thread.join()
    if errors:
        raise RuntimeError(f"Generation failed: {errors[0]}")
    if not answer.strip():
        yield "The model returned an empty answer. Please try again." 


def preload_model():
    try:
        get_pipeline()
        print("Model preloaded and ready.")
    except Exception as exc:
        print(f"Model preload failed: {exc}")


def extract_report_text(file_path: str) -> str:
    """Extract text from an uploaded lab report (PDF or image)."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError:
            return ""
        text_parts = []
        with fitz.open(path) as doc:
            for page in doc:
                text_parts.append(page.get_text())
        return "\n".join(text_parts).strip()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}:
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            return ""
        try:
            return pytesseract.image_to_string(Image.open(path)).strip()
        except Exception:
            return ""
    return ""


STETHOSCOPE_SVG = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M4.5 2.8v5.2a4.5 4.5 0 0 0 9 0V2.8"/>
  <circle cx="4.5" cy="2.8" r="1.5" fill="currentColor" stroke="none"/>
  <circle cx="13.5" cy="2.8" r="1.5" fill="currentColor" stroke="none"/>
  <path d="M9 12.5v2.7a5.2 5.2 0 0 0 10.4 0v-1.6"/>
  <circle cx="19.4" cy="10.6" r="2.5"/>
  <circle cx="19.4" cy="10.6" r="0.7" fill="currentColor" stroke="none"/>
</svg>
"""

THINKING_HTML = f'<span class="thinking-steth">{STETHOSCOPE_SVG}</span>'

CUSTOM_CSS = """
:root { color-scheme: dark; }
body, .gradio-container { background: #212121 !important; }
.gradio-container {
    max-width: 100% !important; width: 100% !important;
    padding: 0 !important; margin: 0 !important;
    font-family: ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
    color: #ececec !important;
}
footer { display: none !important; }
[hidden] { display: none !important; }
.hidden { display: none !important; }
#home.hidden, #chatbot.hidden { display: none !important; }

#shell {
    display: flex !important; flex-wrap: nowrap !important;
    height: 100dvh; gap: 0 !important; align-items: stretch !important;
}

/* Sidebar */
#sidebar {
    flex: 0 0 260px !important; width: 260px !important; max-width: 260px !important;
    background: #171717; border-right: 1px solid #2f2f2f;
    padding: 14px 12px !important; gap: 4px !important;
    display: flex !important; flex-direction: column !important;
}
.brand {
    display: flex; align-items: center; gap: 10px;
    padding: 4px 8px 14px 8px; font-weight: 600; font-size: 0.98rem;
}
.brand .mark {
    width: 30px; height: 30px; border-radius: 999px;
    background: #ffffff; color: #0d0d0d;
    display: flex; align-items: center; justify-content: center;
}
.brand .mark svg { width: 18px; height: 18px; color: #0d0d0d; }
#new-chat button, button#new-chat {
    width: 100%; text-align: left !important; justify-content: flex-start !important;
    background: transparent !important; border: none !important;
    color: #ececec !important; font-size: 0.92rem !important;
    padding: 9px 10px !important; border-radius: 10px !important;
    box-shadow: none !important;
}
#new-chat button:hover, button#new-chat:hover { background: #2f2f2f !important; }
.brand, .brand span, #topbar, #topbar span { color: #ececec !important; }
#topbar .chev, #topbar .model-note { color: #b4b4b4 !important; }
.history-label {
    font-size: 0.78rem; font-weight: 600; color: #b4b4b4;
    padding: 18px 10px 6px 10px;
}
.history-item {
    font-size: 0.9rem; color: #ececec; padding: 8px 10px;
    border-radius: 10px; white-space: nowrap; overflow: hidden;
    text-overflow: ellipsis;
}
.history-item:hover { background: #2f2f2f; }
.history-empty { font-size: 0.88rem; color: #b4b4b4; padding: 8px 10px; }
.sidebar-spacer { flex: 1; }
#sidebar > .block:last-child { margin-top: auto; }
#bottom-spacer { flex: 1 1 auto !important; min-height: 0; }
#main > div:last-child { flex: 1 1 auto !important; min-height: 0; }
.sidebar-note {
    font-size: 0.78rem; color: #b4b4b4; line-height: 1.5; padding: 10px;
    border-top: 1px solid #2f2f2f;
}

/* Main */
#main {
    flex: 1 1 auto !important; min-width: 0 !important;
    display: flex !important; flex-direction: column !important;
    gap: 0 !important; padding: 0 !important;
}
#topbar {
    height: 52px; display: flex; align-items: center; gap: 8px;
    padding: 0 18px; font-weight: 600; font-size: 1rem; color: #ececec;
}
#topbar .chev { color: #b4b4b4; font-size: 0.8rem; }
#topbar .model-note { margin-left: auto; font-size: 0.8rem; font-weight: 400; color: #b4b4b4; }

#stage {
    flex: 1.15 1 auto !important; min-height: 0;
    display: flex !important; flex-direction: column !important;
    gap: 0 !important; padding: 0 !important;
}
#home {
    flex: 1; display: flex; flex-direction: column;
    align-items: center; justify-content: flex-end;
    padding: 0 20px 28px 20px; text-align: center;
    border: none !important; background: transparent !important;
    box-shadow: none !important;
}
#home .prose { display: flex; flex-direction: column; align-items: center; }
.home-mark {
    width: 52px; height: 52px; border-radius: 999px;
    background: #ffffff; color: #0d0d0d;
    display: flex; align-items: center; justify-content: center;
    margin: 0 auto 22px auto;
}
.home-mark svg { width: 30px; height: 30px; color: #0d0d0d; }
.home-mark svg *, .brand .mark svg * { stroke: #0d0d0d !important; }
.home-mark svg circle[fill="currentColor"], .brand .mark svg circle[fill="currentColor"] { fill: #0d0d0d !important; stroke: none !important; }
#home > div { display: flex; flex-direction: column; align-items: center; }
#home h1 {
    font-size: 1.9rem; font-weight: 600; letter-spacing: -0.01em;
    margin: 0; color: #ececec;
}

/* Chat */
#chatbot {
    flex: 1; min-height: 0;
    background: #212121 !important; border: none !important;
    border-radius: 0 !important; box-shadow: none !important;
}
#chatbot .wrap, #chatbot .bubble-wrap { background: #212121 !important; }
#chatbot .message-row {
    max-width: 768px; margin: 0 auto; width: 100%;
    padding: 10px 20px !important;
    background: transparent !important; border: none !important;
}
#chatbot .message-wrap, #chatbot .bubble-wrap > div, #chatbot .message-row > div {
    background: transparent !important; border: none !important;
}
#chatbot {
    --background-fill-primary: #212121;
    --background-fill-secondary: transparent;
    --border-color-primary: transparent;
    --block-background-fill: #212121;
    --block-border-width: 0px;
}
#chatbot .message {
    font-size: 1rem !important; line-height: 1.7 !important;
    box-shadow: none !important;
}
#chatbot .message.user {
    background: #2f2f2f !important; color: #ececec !important;
    border: none !important; border-radius: 24px !important;
    padding: 10px 18px !important; max-width: 70% !important;
}
#chatbot .message.bot {
    background: transparent !important; color: #ececec !important;
    border: none !important; border-radius: 0 !important;
    padding: 4px 0 !important; max-width: 100% !important;
}
#chatbot .message-row:has(.message.user) { justify-content: flex-end !important; }
#chatbot .message p { color: inherit !important; margin: 0 0 10px 0 !important; }
#chatbot .avatar-container { display: none !important; }
.thinking-steth {
    display: inline-flex; align-items: center; justify-content: center;
    width: 34px; height: 34px; border-radius: 999px;
    background: #ffffff; color: #0d0d0d;
    animation: steth-pulse 1.1s ease-in-out infinite;
}
.thinking-steth svg { width: 20px; height: 20px; color: #0d0d0d; }
.thinking-steth svg * { stroke: #0d0d0d !important; }
.thinking-steth svg circle[fill="currentColor"] { fill: #0d0d0d !important; stroke: none !important; }
@keyframes steth-pulse {
    0%, 100% { transform: scale(1); opacity: 0.65; }
    50% { transform: scale(1.14); opacity: 1; }
}
#chatbot .icon-button-wrapper { display: none !important; }

/* Composer */
#composer-wrap {
    flex: 0 0 auto !important;
    width: min(768px, calc(100% - 32px));
    margin: 0 auto; padding-bottom: 10px;
    display: flex !important; flex-direction: column !important; gap: 0 !important;
}
#composer {
    flex: 0 0 auto !important;
    background: #2f2f2f; border: 1px solid #424242; border-radius: 28px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.35);
    padding: 8px 8px 8px 10px;
    display: flex !important; flex-direction: column !important; gap: 4px !important;
}
#attachment-chip { padding: 2px 6px 0 6px; }
#attachment-chip.hidden { display: none !important; }
.chip {
    display: inline-flex; align-items: center; gap: 8px;
    background: #424242; border: 1px solid #555555; border-radius: 12px;
    padding: 7px 12px; font-size: 0.85rem; color: #ececec;
    max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
#composer-row {
    display: flex !important; align-items: center !important;
    gap: 6px !important; flex-wrap: nowrap !important;
}
#composer-row .form { flex: 1 1 auto !important; min-width: 0 !important; }
#message-box { border: none !important; background: transparent !important; box-shadow: none !important; }
#message-box textarea {
    border: none !important; background: transparent !important;
    box-shadow: none !important; font-size: 1rem !important;
    color: #ececec !important; padding: 10px 6px !important;
    max-height: 160px !important; resize: none !important;
}
#message-box textarea::placeholder { color: #b4b4b4 !important; }
#attach-btn { flex: 0 0 40px !important; width: 40px !important; min-width: 40px !important; }
#attach-btn button, button#attach-btn {
    width: 40px !important; height: 40px !important; min-width: 40px !important;
    border-radius: 999px !important; background: transparent !important;
    border: none !important; color: #ececec !important;
    font-size: 1.35rem !important; font-weight: 400 !important;
    box-shadow: none !important; padding: 0 !important;
}
#attach-btn button:hover, button#attach-btn:hover { background: #424242 !important; }
#send-btn { flex: 0 0 40px !important; width: 40px !important; min-width: 40px !important; }
#send-btn button, button#send-btn {
    width: 40px !important; height: 40px !important; min-width: 40px !important;
    border-radius: 999px !important; background: #ffffff !important;
    border: none !important; color: #0d0d0d !important;
    font-size: 1.05rem !important; box-shadow: none !important; padding: 0 !important;
}
#send-btn button:hover, button#send-btn:hover { background: #d9d9d9 !important; }
.disclaimer {
    text-align: center; font-size: 0.78rem; color: #b4b4b4;
    padding: 10px 16px 4px 16px; line-height: 1.5;
}
.auth-card {
    width: min(640px, calc(100% - 40px)); margin: 40px auto;
    padding: 22px 24px; border-radius: 16px;
    background: #fff7e8; border: 1px solid rgba(217,145,20,0.55);
    color: #5c430d; line-height: 1.65; font-size: 0.95rem;
}
.auth-card h3 { margin: 0 0 8px 0; color: #7a5608; }

@media (max-width: 768px) {
    #sidebar { display: none !important; }
    #home h1 { font-size: 1.55rem; }
    #chatbot .message.user { max-width: 88% !important; }
    #topbar .model-note { display: none; }
}
"""


def history_html(titles):
    if not titles:
        return '<div class="history-label">Today</div><div class="history-empty">No consultations yet</div>'
    items = "".join(
        f'<div class="history-item">{html.escape(t)}</div>' for t in titles
    )
    return f'<div class="history-label">Today</div>{items}'


def build_demo():
    with gr.Blocks(title="Clinical AI", css=CUSTOM_CSS, theme=gr.themes.Base()) as demo:
        titles_state = gr.State([])
        attachment_state = gr.State(None)

        with gr.Row(elem_id="shell"):
            with gr.Column(elem_id="sidebar"):
                gr.HTML(
                    f'<div class="brand"><span class="mark">{STETHOSCOPE_SVG}</span>'
                    "<span>Clinical AI</span></div>"
                )
                new_chat_btn = gr.Button("✎  New chat", elem_id="new-chat")
                history_box = gr.HTML(history_html([]))
                gr.HTML('<div class="sidebar-spacer"></div>')
                gr.HTML(
                    '<div class="sidebar-note">Educational support only. '
                    "Not a diagnosis or a substitute for a qualified clinician.</div>"
                )

            with gr.Column(elem_id="main"):
                gr.HTML(
                    '<div id="topbar"><span>Clinical AI</span>'
                    '<span class="chev">▾</span>'
                    '<span class="model-note">Llama-3.2-1B · QLoRA adapter</span></div>'
                )

                if AUTH_ERROR:
                    gr.HTML(
                        '<div class="auth-card">'
                        "<h3>Hugging Face authentication error</h3>"
                        f"<p>{html.escape(AUTH_ERROR)}</p>"
                        "<p>Update the Space secret <strong>HF_TOKEN</strong> with a valid "
                        "token for the account that has access to the gated model. "
                        "The chat is disabled until the token is fixed.</p>"
                        "</div>"
                    )
                else:
                    with gr.Column(elem_id="stage"):
                        home = gr.HTML(
                            f'<div class="home-mark">{STETHOSCOPE_SVG}</div>'
                            "<h1>How can I help with your health today?</h1>",
                            elem_id="home",
                            visible=True,
                        )
                        chatbot = gr.Chatbot(
                            show_label=False,
                            elem_id="chatbot",
                            visible=False,
                            height="100%",
                        )

                    with gr.Column(elem_id="composer-wrap"):
                        with gr.Column(elem_id="composer"):
                            attachment_chip = gr.HTML("", elem_id="attachment-chip", visible=False)
                            with gr.Row(elem_id="composer-row"):
                                attach_btn = gr.UploadButton(
                                    "+",
                                    file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp"],
                                    elem_id="attach-btn",
                                )
                                message = gr.Textbox(
                                    placeholder="Ask about symptoms, medicines, or add a lab report…",
                                    lines=1,
                                    max_lines=6,
                                    show_label=False,
                                    container=False,
                                    elem_id="message-box",
                                )
                                send = gr.Button("↑", elem_id="send-btn")
                        gr.HTML(
                            '<div class="disclaimer">Clinical AI can make mistakes. '
                            "Check important information with a qualified clinician. "
                            "In an emergency, contact local emergency services.</div>"
                        )
                    bottom_spacer = gr.HTML('<div id="bottom-spacer"></div>')

                    def on_upload(file_path):
                        if not file_path:
                            return None, gr.update(value="", visible=False)
                        name = html.escape(Path(file_path).name)
                        chip = f'<span class="chip">📄 {name}</span>'
                        return file_path, gr.update(value=chip, visible=True)

                    attach_btn.upload(
                        on_upload,
                        inputs=[attach_btn],
                        outputs=[attachment_state, attachment_chip],
                        api_name=False,
                        show_progress="hidden",
                    )

                    def submit(text, history, attachment, titles):
                        text = (text or "").strip()
                        history = list(history or [])
                        titles = list(titles or [])
                        if not text and not attachment:
                            yield (
                                "",
                                gr.update(value=history),
                                gr.update(),
                                attachment,
                                gr.update(),
                                titles,
                                history_html(titles),
                                gr.update(visible=False),
                            )
                            return

                        question = text or "Explain this lab report in simple words."
                        display = question
                        if attachment:
                            display = f"{question}\n\n📄 {Path(attachment).name}"

                        if not history:
                            titles.insert(0, question[:42])

                        history.append([display, THINKING_HTML])
                        yield (
                            "",
                            gr.update(value=history, visible=True),
                            gr.update(visible=False),
                            None,
                            gr.update(value="", visible=False),
                            titles,
                            history_html(titles),
                            gr.update(visible=False),
                        )

                        prompt = question
                        if attachment:
                            report_text = extract_report_text(attachment)
                            if report_text:
                                prompt = (
                                    "Here is the text extracted from my lab report:\n\n"
                                    f"{report_text[:6000]}\n\n"
                                    f"My question: {question}\n"
                                    "Explain the abnormal values in simple words and "
                                    "suggest what to discuss with my doctor."
                                )
                            else:
                                history[-1][1] = (
                                    "I could not read text from that file. Scanned PDFs "
                                    "and photos need OCR, which is not available in this "
                                    "Space. Please upload a text-based PDF, or type the "
                                    "lab values here and I will explain them."
                                )
                                yield (
                                    "",
                                    gr.update(value=history, visible=True),
                                    gr.update(visible=False),
                                    None,
                                    gr.update(value="", visible=False),
                                    titles,
                                    history_html(titles),
                                )
                                return

                        try:
                            for partial in respond_stream(prompt):
                                history[-1][1] = partial or THINKING_HTML
                                yield (
                                    "",
                                    gr.update(value=list(history), visible=True),
                                    gr.update(visible=False),
                                    None,
                                    gr.update(value="", visible=False),
                                    titles,
                                    history_html(titles),
                                    gr.update(visible=False),
                                )
                        except Exception as exc:
                            history[-1][1] = f"Error: {str(exc)[:300]}"
                            yield (
                                "",
                                gr.update(value=list(history), visible=True),
                                gr.update(visible=False),
                                None,
                                gr.update(value="", visible=False),
                                titles,
                                history_html(titles),
                                gr.update(visible=False),
                            )

                    def reset(titles):
                        return (
                            "",
                            gr.update(value=[], visible=False),
                            gr.update(visible=True),
                            None,
                            gr.update(value="", visible=False),
                            titles,
                            history_html(titles),
                            gr.update(visible=True),
                        )

                    outputs = [
                        message,
                        chatbot,
                        home,
                        attachment_state,
                        attachment_chip,
                        titles_state,
                        history_box,
                        bottom_spacer,
                    ]
                    message.submit(
                        submit,
                        inputs=[message, chatbot, attachment_state, titles_state],
                        outputs=outputs,
                        api_name=False,
                        show_progress="hidden",
                    )
                    send.click(
                        submit,
                        inputs=[message, chatbot, attachment_state, titles_state],
                        outputs=outputs,
                        api_name=False,
                        show_progress="hidden",
                    )
                    new_chat_btn.click(
                        reset,
                        inputs=[titles_state],
                        outputs=outputs,
                        api_name=False,
                        show_progress="hidden",
                    )
    return demo


demo = build_demo()

if HF_TOKEN and not AUTH_ERROR:
    threading.Thread(target=preload_model, daemon=True).start()

if __name__ == "__main__":
    try:
        print(f"SPACE_ID={os.getenv('SPACE_ID')}, SPACE_HOST={os.getenv('SPACE_HOST')}, SPACE_REPO_ID={os.getenv('SPACE_REPO_ID')}")
        print(f"gradio={gr.__version__}, torch={torch.__version__}")
    except Exception:
        pass

    if os.getenv("SPACE_ID") or os.getenv("SPACE_HOST") or os.getenv("SPACE_REPO_ID"):
        demo.launch()
    else:
        demo.launch(share=True, server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
