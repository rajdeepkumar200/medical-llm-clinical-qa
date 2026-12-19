---
title: Medical Llama Clinical Q&A
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.44.1
python_version: 3.11
app_file: app.py
pinned: false
---

# Medical Llama Clinical Q&A

Live demo of a QLoRA fine-tuned medical question-answering model, served through a Gradio chat interface.

## Model

- Base model: `meta-llama/Llama-3.2-1B-Instruct`
- Adapter: [RajdeepSingh-ai/medical-llama-medical-qa](https://huggingface.co/RajdeepSingh-ai/medical-llama-medical-qa), fine-tuned with QLoRA (4-bit NF4 quantization, PEFT, TRL)
- Interface: Gradio 4.44.1 on Python 3.11

## What it does

Ask about symptoms, medicines, or lab values and receive a careful, concise answer in plain English. Example questions are provided on the home screen, and each consultation can be reset from the sidebar.

## Evaluation snapshot

The reference training run verifies the pipeline end to end. It is not a clinical benchmark.

| Metric | Value |
| --- | --- |
| Training examples | 6 fallback examples |
| Epochs | 1 |
| Final training loss | 3.417 |
| Mean token accuracy | 0.3951 |
| Runtime | 156.2 seconds |

## Configuration

The Space requires an `HF_TOKEN` secret with access to the gated Llama base model. `HUGGINGFACE_HUB_TOKEN` and `HUGGINGFACE_TOKEN` are also accepted. Optional environment variables: `BASE_MODEL`, `ADAPTER_REPO_ID`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_P`, `REPETITION_PENALTY`, `SYSTEM_PROMPT`.

## Source code

Full project, training scripts, and documentation: [rajdeepkumar200/medical-llm-clinical-qa](https://github.com/rajdeepkumar200/medical-llm-clinical-qa)

## Safety

This demo is for research and education. It does not provide medical advice, diagnosis, or treatment. In an emergency, contact local emergency services. Always confirm medical decisions with a qualified healthcare professional.
