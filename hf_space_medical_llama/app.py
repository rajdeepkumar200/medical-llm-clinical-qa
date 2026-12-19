from __future__ import annotations

import os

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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = os.getenv("BASE_MODEL", "meta-llama/Llama-3.2-1B-Instruct")
ADAPTER_REPO_ID = os.getenv("ADAPTER_REPO_ID", "RajdeepSingh-ai/medical-llama-medical-qa")
HF_TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGINGFACE_HUB_TOKEN")
    or os.getenv("HUGGINGFACE_TOKEN")
)
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
TOP_P = float(os.getenv("TOP_P", "0.9"))
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.05"))
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a careful medical assistant. Give concise, evidence-aware answers and note when professional care is needed.",
)

MODEL = None
TOKENIZER = None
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
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=quantization_config,
        device_map="auto",
        token=HF_TOKEN,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False
    return PeftModel.from_pretrained(model, adapter_repo_id, token=HF_TOKEN)


def get_pipeline():
    global MODEL, TOKENIZER
    if MODEL is None or TOKENIZER is None:
        TOKENIZER = load_tokenizer(BASE_MODEL)
        MODEL = load_model(BASE_MODEL, ADAPTER_REPO_ID)
    return MODEL, TOKENIZER


@torch.inference_mode()
def respond(message: str, history):
    model, tokenizer = get_pipeline()
    prompt = build_prompt(message)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    answer = generated.split("[/INST]", 1)[-1].strip() if "[/INST]" in generated else generated.strip()
    return answer


EXAMPLE_PROMPTS = [
    "I have a sore throat and mild fever for 2 days. What should I do?",
    "Explain my lab report values: hemoglobin 10.2, ferritin 8, TSH 5.4.",
    "What does high LDL cholesterol mean and how can I lower it?",
    "Persistent headache for a week — what could it be?",
]

CUSTOM_CSS = """
:root {
    --bg: #edf4f6;
    --sidebar: #0a2e3d;
    --sidebar-2: #0d3a4c;
    --panel: #ffffff;
    --panel-2: #e9f3f5;
    --ink: #102a36;
    --ink-soft: #5d7482;
    --accent: #0e7c86;
    --accent-2: #14a085;
    --accent-soft: rgba(14, 124, 134, 0.10);
    --border: #d6e4e9;
    --user-bg: linear-gradient(135deg, #0e7c86, #0b5f73);
    --assistant-bg: #ffffff;
    --shadow: 0 18px 45px rgba(10, 46, 61, 0.10);
    --shadow-sm: 0 6px 22px rgba(10, 46, 61, 0.08);
}

html, body, .gradio-container {
    background:
        radial-gradient(900px 480px at 85% -10%, rgba(20, 160, 133, 0.16), transparent 60%),
        radial-gradient(760px 420px at 30% 110%, rgba(14, 124, 134, 0.12), transparent 60%),
        var(--bg) !important;
    color: var(--ink) !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    min-height: 100vh;
}
.gradio-container > .main, .gradio-container > div { padding: 0 !important; }
* { box-sizing: border-box; }
footer { display: none !important; }
button:focus-visible, textarea:focus-visible, input:focus-visible, select:focus-visible {
    outline: 3px solid rgba(14, 124, 134, 0.35) !important;
    outline-offset: 2px;
}

/* ----- App shell ----- */
#app-shell {
    display: flex;
    flex-direction: row;
    flex-wrap: nowrap !important;
    height: 100dvh;
    min-height: 100dvh;
    overflow: hidden;
    align-items: stretch;
    gap: 0 !important;
    width: 100%;
}
#sidebar {
    background:
        radial-gradient(420px 300px at 0% 0%, rgba(20, 160, 133, 0.28), transparent 65%),
        linear-gradient(180deg, var(--sidebar-2), var(--sidebar)) !important;
    color: #eaf6f7 !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
    min-width: 264px !important;
    max-width: 284px !important;
    flex: 0 0 272px !important;
    padding: 24px 18px !important;
    overflow-y: auto;
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
}
.brand {
    display: flex; align-items: center; gap: 12px;
    padding: 2px 4px 20px 4px;
    border-bottom: 1px solid rgba(255,255,255,0.12);
}
.brand-mark {
    width: 42px; height: 42px; flex: 0 0 42px;
    display: inline-flex; align-items: center; justify-content: center;
    border-radius: 13px;
    background: linear-gradient(135deg, #19b39b, #0e7c86);
    color: #fff; font-size: 1.45rem; font-weight: 700; line-height: 1;
    box-shadow: 0 10px 24px rgba(0,0,0,0.25);
}
.brand-copy { font-size: 1.08rem; font-weight: 700; color: #fff; line-height: 1.15; }
.brand-copy small {
    display: block; margin-top: 3px;
    font-size: 0.74rem; font-weight: 500; letter-spacing: 0.04em;
    color: #a9cbd2; text-transform: uppercase;
}
.new-chat-pill button, button.new-chat-pill {
    background: #ffffff !important;
    color: #0a2e3d !important;
    border: none !important;
    border-radius: 13px !important;
    padding: 12px 16px !important;
    width: 100% !important;
    text-align: left !important;
    font-size: 0.92rem !important;
    font-weight: 650 !important;
    margin-top: 18px !important;
    box-shadow: 0 10px 24px rgba(0,0,0,0.18);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.new-chat-pill button:hover {
    transform: translateY(-1px);
    box-shadow: 0 14px 28px rgba(0,0,0,0.22);
}
.history-label {
    color: #8fb6bf; font-size: 0.7rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.12em;
    margin: 22px 4px 8px 4px;
}
#sidebar-history {
    flex: 1 1 auto;
    overflow-y: auto;
    font-size: 0.86rem;
    color: #b9d4da;
    padding: 0 2px;
    min-height: 40px;
}
#sidebar-history p { margin: 6px 0 !important; line-height: 1.5; color: #b9d4da !important; }
.hist-item {
    display: block;
    padding: 9px 11px;
    border-radius: 10px;
    margin: 3px 0;
    background: rgba(255,255,255,0.04);
    color: #d7e9ed;
    font-size: 0.85rem;
    line-height: 1.4;
    border: 1px solid rgba(255,255,255,0.06);
}
.hist-item:hover { background: rgba(255,255,255,0.09); color: #fff; }
.side-card {
    margin-top: 16px;
    padding: 15px;
    border-radius: 16px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.11);
    color: #d7e9ed;
}
.side-card h4 {
    margin: 0 0 9px 0; color: #fff;
    font-size: 0.82rem; letter-spacing: 0.02em;
}
.side-card ul { margin: 0; padding-left: 17px; }
.side-card li { margin: 5px 0; font-size: 0.8rem; line-height: 1.45; }
.side-card .side-note {
    margin-top: 11px; padding-top: 10px;
    border-top: 1px solid rgba(255,255,255,0.11);
    font-size: 0.74rem; line-height: 1.5; color: #a9cbd2;
}

/* ----- Main pane ----- */
#main {
    flex: 1 1 auto !important;
    min-width: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    background: transparent;
    min-height: 100vh;
    padding: 0 !important;
    overflow: hidden;
    min-width: 0;
}
#topbar {
    flex: 0 0 auto;
    padding: 15px 28px !important;
    border-bottom: 1px solid rgba(214, 228, 233, 0.9);
    background: rgba(255,255,255,0.72);
    backdrop-filter: blur(14px);
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 16px;
    flex-wrap: wrap;
}
.topbar-title {
    font-size: 1rem; font-weight: 700; color: var(--ink);
    display: flex; align-items: center; gap: 10px; line-height: 1.2;
}
.topbar-title small {
    display: block; margin-top: 2px;
    font-size: 0.76rem; font-weight: 500; color: var(--ink-soft);
}
.status-dot {
    width: 10px; height: 10px; border-radius: 999px; flex: 0 0 10px;
    background: #18a67f;
    box-shadow: 0 0 0 5px rgba(24, 166, 127, 0.14);
}
#region-badge {
    margin: 0 0 0 auto !important;
    text-align: right;
    font-size: 0.8rem;
    color: var(--ink-soft);
    min-width: 170px;
}
#region-badge, #region-badge * { opacity: 1 !important; }
#region-badge p { margin: 0 !important; color: #476575 !important; font-weight: 600; opacity: 1 !important; }
#region-badge strong { color: var(--accent); }
#country-select {
    min-width: 176px !important;
    max-width: 206px !important;
}
#country-select label { display: none !important; }
#country-select .wrap,
#country-select input,
#country-select select {
    background: #ffffff !important;
    color: var(--ink) !important;
    border-color: var(--border) !important;
    border-radius: 999px !important;
    font-size: 0.83rem !important;
    box-shadow: var(--shadow-sm);
}

#content-area {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    overflow-y: auto;
    padding: 30px 28px 14px 28px;
    display: flex;
    flex-direction: column;
    scrollbar-color: #b9d0d8 transparent;
}

/* ----- Welcome ----- */
#welcome-block {
    flex: 1 1 auto;
    min-height: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    width: min(920px, 100%);
    margin: 0 auto;
}
.hero {
    position: relative;
    overflow: hidden;
    text-align: left;
    width: 100%;
    margin-bottom: 18px;
    padding: 36px 40px 30px 40px;
    border-radius: 28px;
    border: 1px solid rgba(214, 228, 233, 0.95);
    background:
        radial-gradient(520px 260px at 100% 0%, rgba(20, 160, 133, 0.20), transparent 62%),
        linear-gradient(135deg, #ffffff 0%, #f2faf9 58%, #e8f5f3 100%);
    box-shadow: var(--shadow);
}
.hero::after {
    content: "+";
    position: absolute;
    right: 34px; top: 50%;
    transform: translateY(-54%);
    width: 112px; height: 112px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 34px;
    background: linear-gradient(145deg, rgba(25,179,155,0.20), rgba(14,124,134,0.10));
    border: 1px solid rgba(14,124,134,0.16);
    color: rgba(14,124,134,0.55);
    font-size: 4.6rem; font-weight: 300; line-height: 1;
}
.hero-eyebrow {
    display: inline-flex;
    padding: 6px 11px;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-size: 0.72rem; font-weight: 750;
    letter-spacing: 0.1em; text-transform: uppercase;
}
.hero h1 {
    max-width: 620px;
    font-size: clamp(2rem, 4vw, 3.15rem);
    line-height: 1.05; letter-spacing: -0.035em;
    font-weight: 760; color: var(--ink);
    margin: 18px 0 13px 0;
}
.hero p {
    max-width: 600px;
    color: var(--ink-soft);
    font-size: 1rem; line-height: 1.65; margin: 0;
}
.capability-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    width: 100%;
    margin: 0 0 18px 0;
}
.capability {
    padding: 14px 15px;
    border-radius: 16px;
    background: rgba(255,255,255,0.82);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
}
.capability strong { display: block; color: var(--ink); font-size: 0.88rem; margin-bottom: 3px; }
.capability span { color: var(--ink-soft); font-size: 0.78rem; line-height: 1.45; }

#examples-row {
    width: 100%;
    display: grid !important;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
}
.example-card button, button.example-card {
    position: relative;
    background: #ffffff !important;
    color: var(--ink) !important;
    border: 1px solid var(--border) !important;
    border-radius: 18px !important;
    text-align: left !important;
    padding: 18px 20px 38px 20px !important;
    font-weight: 550 !important;
    font-size: 0.94rem !important;
    line-height: 1.5 !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 104px;
    box-shadow: var(--shadow-sm);
    transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
}
.example-card button::after, button.example-card::after {
    content: "Ask this  →";
    position: absolute; left: 20px; bottom: 14px;
    color: var(--accent);
    font-size: 0.78rem; font-weight: 700;
}
.example-card button:hover, button.example-card:hover {
    transform: translateY(-2px);
    border-color: rgba(14,124,134,0.55) !important;
    box-shadow: 0 14px 30px rgba(10,46,61,0.12);
}

/* ----- Chat messages ----- */
#chat-stream {
    width: min(920px, 100%);
    margin: 0 auto;
    padding-bottom: 14px;
}
.bubble {
    border-radius: 20px;
    padding: 17px 20px;
    margin: 14px 0;
    border: 1px solid var(--border);
    width: fit-content;
    max-width: 82%;
    box-shadow: var(--shadow-sm);
}
.bubble.msg-user {
    background: var(--user-bg);
    border-color: transparent;
    margin-left: auto; margin-right: 0;
    border-bottom-right-radius: 7px;
}
.bubble.msg-assistant {
    background: var(--assistant-bg);
    margin-right: auto; margin-left: 0;
    border-bottom-left-radius: 7px;
}
.bubble-head { display: flex; align-items: center; gap: 9px; margin-bottom: 8px; }
.bubble-head .avatar {
    min-width: 34px; height: 34px; padding: 0 9px;
    display: inline-flex; align-items: center; justify-content: center;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
    font-size: 0.72rem; font-weight: 800; letter-spacing: 0.04em;
}
.msg-user .bubble-head .avatar {
    background: rgba(255,255,255,0.18);
    color: #ffffff;
}
.bubble-head .who { font-weight: 700; color: var(--ink-soft); font-size: 0.8rem; }
.msg-user .bubble-head .who { color: rgba(255,255,255,0.82); }
.bubble-body { font-size: 0.96rem; line-height: 1.7; color: var(--ink); overflow-wrap: anywhere; }
.msg-user .bubble-body, .msg-user .bubble-body p, .msg-user .bubble-body li { color: #ffffff; }
.bubble-body p { color: var(--ink); margin: 6px 0; }
.bubble-body h3 { font-size: 1rem; margin: 15px 0 6px 0; color: var(--ink); }
.bubble-body ul, .bubble-body ol { padding-left: 22px; margin: 7px 0; }
.bubble-body li { margin: 4px 0; color: var(--ink); }
.bubble-body strong { color: inherit; font-weight: 700; }
.bubble-body em { color: var(--ink-soft); }
.msg-user .bubble-body em { color: rgba(255,255,255,0.85); }
.bubble-body code {
    background: var(--panel-2); color: #0b5f73;
    padding: 1px 6px; border-radius: 5px; font-size: 0.9em;
}
.response-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    border: 1px solid rgba(14,124,134,0.35);
    background: var(--accent-soft);
    color: var(--ink);
    border-radius: 999px;
    padding: 8px 14px;
    font-size: 0.87rem;
    font-weight: 600;
}
.response-pill::before {
    content: "";
    width: 8px; height: 8px; border-radius: 999px;
    background: var(--accent);
    animation: response-dot 1.1s ease-in-out infinite;
}
@keyframes response-dot {
    0%, 100% { opacity: 0.35; transform: scale(0.8); }
    50% { opacity: 1; transform: scale(1.15); }
}
.attach-chip {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    color: #ffffff;
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 999px; padding: 3px 11px;
    font-size: 0.78rem; margin: 4px 0 8px 0;
}

/* ----- Composer ----- */
#input-bar {
    flex: 0 0 auto !important;
    width: min(920px, calc(100% - 56px));
    align-self: center;
    background: #ffffff !important;
    border: 1px solid var(--border) !important;
    border-radius: 22px !important;
    padding: 10px 12px 8px 12px !important;
    margin: 4px auto 10px auto;
    box-shadow: 0 20px 45px rgba(10,46,61,0.13);
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
}
#input-bar:focus-within {
    border-color: rgba(14,124,134,0.65) !important;
    box-shadow: 0 20px 45px rgba(10,46,61,0.13), 0 0 0 4px rgba(14,124,134,0.12);
}
#input-bar textarea {
    background: transparent !important;
    color: var(--ink) !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 0.97rem !important;
    line-height: 1.55 !important;
    min-height: 52px !important;
    max-height: 150px !important;
    resize: none !important;
    padding: 9px 10px !important;
}
#input-bar textarea::placeholder { color: #8499a5 !important; }
#input-bar textarea:focus { outline: none !important; }

.actions-row {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    padding: 3px 3px 1px 3px !important;
    gap: 8px;
}
.icon-btn button, button.icon-btn {
    background: var(--panel-2) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border) !important;
    border-radius: 999px !important;
    width: 40px !important; height: 40px !important;
    min-width: 40px !important;
    padding: 0 !important;
    font-size: 1.25rem !important;
    font-weight: 650 !important;
}
.icon-btn button:hover {
    background: var(--accent-soft) !important;
    border-color: rgba(14,124,134,0.55) !important;
}
.send-btn button, button.send-btn {
    background: linear-gradient(135deg, #14a085, #0e7c86) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 999px !important;
    width: 44px !important; height: 44px !important;
    min-width: 44px !important;
    padding: 0 !important;
    font-size: 1.05rem !important;
    box-shadow: 0 10px 22px rgba(14,124,134,0.28);
}
.send-btn button:hover { filter: brightness(1.06); transform: translateY(-1px); }

/* ----- Attachment card ----- */
.attach-chip-row {
    padding: 3px 3px 9px 3px !important;
    background: transparent !important; border: none !important;
}
.attach-chip-row p { margin: 0 !important; width: 100%; }
.attach-card {
    display: flex;
    align-items: center;
    gap: 11px;
    width: 100%;
    background: #f4f9fa;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 11px 13px;
    color: var(--ink);
}
.attach-card strong {
    display: block;
    color: var(--ink);
    font-size: 0.88rem; font-weight: 700; line-height: 1.2;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.attach-card em {
    display: block;
    color: var(--ink-soft);
    font-size: 0.78rem; font-style: normal; margin-top: 3px;
}
.attach-card small {
    display: block;
    color: #7b929f;
    font-size: 0.73rem; margin-top: 4px;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.attach-icon {
    width: 34px; height: 34px; flex: 0 0 34px;
    display: inline-flex; align-items: center; justify-content: center;
    background: var(--accent-soft);
    color: var(--accent);
    border-radius: 10px;
    font-weight: 800;
}
.attach-main { min-width: 0; flex: 1 1 auto; }
.attach-ok { border-color: rgba(24,166,127,0.5); background: rgba(24,166,127,0.07); }
.attach-warn { border-color: rgba(217,145,20,0.55); background: rgba(217,145,20,0.07); }
.attach-processing { border-color: rgba(14,124,134,0.5); background: rgba(14,124,134,0.07); }
.attach-check {
    width: 25px; height: 25px; flex: 0 0 25px;
    border-radius: 999px;
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 800; color: #ffffff; background: #18a67f;
}
.attach-warn .attach-check { background: #d99114; }
.attach-spinner {
    color: var(--accent);
    animation: response-dot 1s ease-in-out infinite;
}

/* Hide Gradio progress overlay */
.gradio-container .progress-text,
.gradio-container .progress-bar,
.gradio-container .wrap.default,
.gradio-container div[class*="progress"],
.gradio-container .eta-bar { display: none !important; }

.disclaimer {
    width: min(920px, calc(100% - 56px));
    align-self: center;
    text-align: center;
    color: var(--ink-soft);
    font-size: 0.74rem;
    line-height: 1.55;
    padding: 0 12px 15px 12px;
}
.disclaimer strong { color: #8a5a12; }

@media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
}


/* Gradio prose/form overrides (verified in rendered screenshots) */
#sidebar .prose, #sidebar .prose p, #sidebar .prose li,
#sidebar-history .prose p { color: #c4dde3 !important; }
.side-card li { color: #d7e9ed !important; }
.side-card h4 { color: #ffffff !important; }
#topbar > .form {
    flex: 0 0 auto !important;
    min-width: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
#country-select {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#country-select .container {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}
#country-select [data-testid="block-info"] { display: none !important; }
#welcome-block > div { width: 100%; }
#sidebar .prose em, #sidebar-history em { color: #c4dde3 !important; }
#input-bar .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
button.icon-btn { flex: 0 0 40px !important; }
button.send-btn { flex: 0 0 44px !important; }
.example-card button, button.example-card {
    justify-content: flex-start !important;
    text-align: left !important;
}

/* ----- Tablet / mobile ----- */
@media (max-width: 900px) {
    .capability-strip { grid-template-columns: 1fr 1fr; }
    .hero::after { display: none; }
    .bubble { max-width: 92%; }
}
@media (max-width: 768px) {
    #app-shell { flex-direction: column; }
    #sidebar {
        flex: 0 0 auto !important;
        flex-direction: column !important;
        align-items: stretch !important;
        max-width: none !important;
        min-width: 0 !important;
        border-right: none !important;
        padding: 13px 16px !important;
        overflow: hidden;
    }
    .brand { padding-bottom: 11px; }
    .brand-mark { width: 38px; height: 38px; flex-basis: 38px; border-radius: 12px; }
    .new-chat-pill button, button.new-chat-pill {
        margin-top: 11px !important; padding: 10px 13px !important;
        width: 100% !important; white-space: nowrap;
    }
    .history-label, #sidebar-history, .side-card { display: none !important; }
    #main { flex: 1 1 0 !important; min-height: 0 !important; }
    #content-area { flex: 1 1 0 !important; min-height: 0 !important; }
    #topbar {
        padding: 11px 16px !important;
        flex-wrap: nowrap !important;
        gap: 10px;
    }
    .topbar-title small { display: none; }
    #region-badge { display: none !important; }
    #country-select { min-width: 132px !important; max-width: 150px !important; }
    #content-area { padding: 16px 14px 10px 14px; }
    #welcome-block { justify-content: flex-start; }
    .hero { padding: 27px 24px 24px 24px; border-radius: 23px; }
    .hero h1 { font-size: 2rem; }
    .hero p { font-size: 0.94rem; }
    #examples-row { grid-template-columns: 1fr; }
    .example-card button { min-height: 88px; }
    .bubble { max-width: 96%; padding: 15px 16px; }
    #input-bar, .disclaimer { width: calc(100% - 24px); }
    #input-bar { margin-bottom: 8px; }
}
@media (max-width: 460px) {
    .capability-strip { grid-template-columns: 1fr 1fr; gap: 8px; }
    .capability { padding: 11px 12px; }
    .capability span { font-size: 0.74rem; }
    .hero { padding: 24px 20px 21px 20px; }
}
/* Space-specific: Gradio Chatbot + composer layout */
#chatbot {
    width: min(920px, 100%);
    margin: 0 auto;
    background: #ffffff !important;
    border: 1px solid var(--border) !important;
    border-radius: 22px !important;
    box-shadow: var(--shadow-sm);
    overflow: hidden;
}
#chatbot .wrap, #chatbot .bubble-wrap { background: #ffffff !important; }
#chatbot .message {
    border-radius: 16px !important;
    font-size: 0.96rem !important;
    line-height: 1.65 !important;
    padding: 12px 16px !important;
    box-shadow: none !important;
}
#chatbot .message.user {
    background: linear-gradient(135deg, #0e7c86, #0b5f73) !important;
    color: #ffffff !important;
    border: none !important;
}
#chatbot .message.bot {
    background: #f2f8f9 !important;
    color: var(--ink) !important;
    border: 1px solid var(--border) !important;
}
#chatbot .message p { color: inherit !important; }
#composer-row {
    display: flex !important;
    align-items: flex-end !important;
    gap: 10px !important;
    flex-wrap: nowrap !important;
}
#composer-row > .form { flex: 1 1 auto !important; min-width: 0 !important; }
#send-btn { flex: 0 0 52px !important; }
#send-btn button, button#send-btn {
    width: 52px !important; height: 52px !important; min-width: 52px !important;
    border-radius: 999px !important;
    background: linear-gradient(135deg, #14a085, #0e7c86) !important;
    color: #ffffff !important; border: none !important;
    font-size: 1.1rem !important;
    box-shadow: 0 10px 22px rgba(14,124,134,0.28);
}
.auth-card {
    width: min(920px, 100%); margin: 0 auto;
    padding: 22px 24px; border-radius: 20px;
    background: #fff7e8; border: 1px solid rgba(217,145,20,0.55);
    color: #5c430d; line-height: 1.65;
}
.auth-card h3 { margin: 0 0 8px 0; color: #7a5608; }
.side-auth { font-size: 0.76rem; color: #a9cbd2; padding: 0 4px; line-height: 1.5; }
.side-auth strong { color: #ffffff; }
@media (max-width: 768px) {
    #chatbot { border-radius: 18px !important; }
    #send-btn { flex-basis: 48px !important; }
    #send-btn button, button#send-btn { width: 48px !important; height: 48px !important; min-width: 48px !important; }
}
"""


def build_demo():
    with gr.Blocks(
        title="Clinical AI Assistant",
        css=CUSTOM_CSS,
        theme=gr.themes.Base(),
    ) as demo:
        with gr.Row(elem_id="app-shell"):
            with gr.Column(elem_id="sidebar", scale=0):
                gr.HTML(
                    '<div class="brand"><span class="brand-mark">+</span>'
                    '<span class="brand-copy">Clinical AI'
                    '<small>Medical LLM assistant</small></span></div>'
                )
                new_chat_btn = gr.Button("+  New consultation", elem_classes=["new-chat-pill"])
                gr.HTML(
                    """
                    <div class="side-card">
                        <h4>Built for clear answers</h4>
                        <ul>
                            <li>Llama-3.2-1B with QLoRA adapter</li>
                            <li>Careful, concise medical answers</li>
                            <li>Plain-English lab value explanations</li>
                        </ul>
                        <div class="side-note">
                            Educational support only — not a diagnosis or a
                            substitute for a qualified clinician.
                        </div>
                    </div>
                    """
                )
                if AUTHENTICATED_USER:
                    gr.HTML(
                        f'<div class="side-auth">Signed in as '
                        f"<strong>{AUTHENTICATED_USER}</strong></div>"
                    )

            with gr.Column(elem_id="main", scale=1):
                with gr.Row(elem_id="topbar"):
                    gr.HTML(
                        '<div class="topbar-title"><span class="status-dot"></span>'
                        "<span>Clinical AI Assistant"
                        "<small>Symptoms · lab values · medicines</small></span></div>"
                    )

                with gr.Column(elem_id="content-area"):
                    if AUTH_ERROR:
                        gr.HTML(
                            '<div class="auth-card">'
                            "<h3>Hugging Face authentication error</h3>"
                            f"<p>{AUTH_ERROR}</p>"
                            "<p>Update the Space secret <strong>HF_TOKEN</strong> with the "
                            "approved token for the account that has access to the gated "
                            "model. The chat demo is disabled until the token is fixed.</p>"
                            "</div>"
                        )
                        welcome_block = None
                        chatbot = None
                        example_btns = []
                    else:
                        with gr.Column(visible=True, elem_id="welcome-block") as welcome_block:
                            gr.HTML(
                                """
                                <div class="hero">
                                    <span class="hero-eyebrow">Clinical AI Assistant</span>
                                    <h1>Understand your health, clearly.</h1>
                                    <p>Ask about symptoms, medicines, or lab values and get a
                                    careful, concise answer in plain English.</p>
                                </div>
                                <div class="capability-strip">
                                    <div class="capability"><strong>Symptoms</strong><span>Describe what you feel and for how long.</span></div>
                                    <div class="capability"><strong>Lab values</strong><span>Type your values and ask what they mean.</span></div>
                                    <div class="capability"><strong>Medicines</strong><span>Understand uses, timing, and precautions.</span></div>
                                    <div class="capability"><strong>QLoRA model</strong><span>Fine-tuned adapter on Llama-3.2-1B.</span></div>
                                </div>
                                """
                            )
                            with gr.Row(elem_id="examples-row"):
                                example_btns = [
                                    gr.Button(p, elem_classes=["example-card"])
                                    for p in EXAMPLE_PROMPTS
                                ]
                        chatbot = gr.Chatbot(
                            label="Clinical Q&A Assistant",
                            show_label=False,
                            height=520,
                            elem_id="chatbot",
                            visible=False,
                        )

                if not AUTH_ERROR:
                    with gr.Column(elem_id="input-bar"):
                        with gr.Row(elem_id="composer-row"):
                            message = gr.Textbox(
                                placeholder="Describe your symptoms, paste lab values, or ask about a medicine…",
                                lines=2,
                                max_lines=5,
                                show_label=False,
                                container=False,
                            )
                            send = gr.Button("➤", elem_id="send-btn")

                    def submit_message(text, history):
                        text = (text or "").strip()
                        history = list(history or [])
                        if not text:
                            yield "", gr.update(value=history), gr.update()
                            return
                        history.append([text, None])
                        yield (
                            "",
                            gr.update(value=history, visible=True),
                            gr.update(visible=False),
                        )
                        try:
                            answer = respond(text, history)
                        except Exception as exc:
                            answer = f"⚠️ **Error:** {str(exc)[:300]}"
                        history[-1][1] = answer
                        yield (
                            "",
                            gr.update(value=history, visible=True),
                            gr.update(visible=False),
                        )

                    def reset_chat():
                        return (
                            "",
                            gr.update(value=[], visible=False),
                            gr.update(visible=True),
                        )

                    submit_outputs = [message, chatbot, welcome_block]
                    submit_wrapped = submit_message
                    reset_wrapped = reset_chat

                    message.submit(
                        submit_wrapped,
                        inputs=[message, chatbot],
                        outputs=submit_outputs,
                        api_name=False,
                        show_progress="hidden",
                    )
                    send.click(
                        submit_wrapped,
                        inputs=[message, chatbot],
                        outputs=submit_outputs,
                        api_name=False,
                        show_progress="hidden",
                    )
                    new_chat_btn.click(
                        reset_wrapped,
                        outputs=submit_outputs,
                        api_name=False,
                        show_progress="hidden",
                    )
                    for btn in example_btns:
                        btn.click(
                            fn=lambda text: text,
                            inputs=[btn],
                            outputs=[message],
                            api_name=False,
                            show_progress="hidden",
                        )
                else:
                    new_chat_btn.click(
                        fn=lambda: None, api_name=False, show_progress="hidden"
                    )

                gr.HTML(
                    '<div class="disclaimer"><strong>Emergency?</strong> '
                    "Contact your local emergency services or go to the nearest hospital. "
                    "This assistant is for education and does not replace medical care.</div>"
                )
    return demo


demo = build_demo()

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
