# Clinical AI Assistant

A region-aware medical question-answering system built with a QLoRA fine-tuned language model, lab-report OCR, and a Gradio interface.

The project fine-tunes a small open model for clinical Q&A and wraps it in a chat application that can read uploaded lab reports, adapt medicine names and care context to the user's country, and ground short or ambiguous queries with reference text before answering.

Live demo: [Hugging Face Space](https://huggingface.co/spaces/RajdeepSingh-ai/medical-llama-clinical-qa-space)

## Features

- **QLoRA fine-tuning** — adapter training with 4-bit NF4 quantization through Hugging Face PEFT and TRL, so training fits on modest GPU hardware.
- **Region-aware responses** — the user's country is detected from the browser timezone (GPS is used only when permission was already granted) and can be changed manually. Responses use local medicine names and healthcare context for the selected region.
- **Lab-report OCR** — uploaded report images and PDFs are read with Tesseract OCR and PyMuPDF. Uploads are checked against medical terms and lab units before being treated as reports, so unrelated files are not summarised as lab results.
- **Reference grounding** — short or ambiguous queries are matched to a Wikipedia summary that is included in the prompt, and the answer ends with a clarifier naming the matched topic.
- **Streaming chat interface** — dark sidebar with conversation history, example questions, attachment status cards, and a multi-line composer. The layout is responsive down to mobile widths.

## Tech stack

| Area | Tools |
| --- | --- |
| Language | Python 3.10+ |
| Model and training | PyTorch, Hugging Face Transformers, PEFT (QLoRA), TRL, bitsandbytes, Datasets |
| Interface | Gradio 4.44.1 |
| OCR | Tesseract (`pytesseract`), PyMuPDF |
| Grounding | Wikipedia API |
| Deployment | Hugging Face Spaces |

## How it works

1. The user asks a question, optionally with a lab report attached.
2. If a file is attached, OCR extracts its text and a classifier checks whether it looks like a medical report. Non-medical uploads are rejected with an explanation instead of being summarised.
3. Symptom and medical-term extraction adds context to the prompt. For short queries, a Wikipedia summary is added as grounding reference.
4. The fine-tuned model generates the answer with region-specific prompting, streamed token by token to the interface.

## Project structure

```
medical-llm-clinical-qa/
├── app.py                          # Entry point
├── requirements.txt
├── pyproject.toml
├── hf_space_medical_llama/         # Hugging Face Space deployment
│   ├── app.py
│   ├── README.md
│   └── requirements.txt
└── src/medical_llm/
    ├── app.py                      # Gradio interface
    ├── train.py                    # QLoRA fine-tuning script
    ├── infer.py                    # Model loading and generation
    ├── config.py                   # Model and training configuration
    ├── prompts.py                  # Region-aware prompt builders
    ├── nlp_processor.py            # Symptom and medical-term extraction
    ├── ocr.py                      # Lab-report OCR
    └── web_context.py              # Wikipedia grounding
```

## Getting started

```bash
git clone https://github.com/rajdeepkumar200/medical-llm-clinical-qa.git
cd medical-llm-clinical-qa

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Lab-report OCR also requires Tesseract to be installed on the system.

Run the chat application:

```bash
python -m src.medical_llm.app
```

The interface opens at `http://localhost:7860`. A GPU is optional; when CUDA is available, the model loads with 4-bit quantization.

## Configuration

Settings live in `src/medical_llm/config.py` and can be overridden with environment variables.

| Setting | Default | Description |
| --- | --- | --- |
| `BASE_MODEL` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Base model to fine-tune and serve |
| `DATASET_NAME` | `medalpaca/medalpaca-40k` | Training dataset on the Hugging Face Hub |
| `MAX_NEW_TOKENS` | `220` | Maximum response length |
| `TEMPERATURE` | `0.35` | Lower values give more deterministic answers |
| `TOP_P` | `0.9` | Nucleus sampling threshold |
| `REPETITION_PENALTY` | `1.15` | Penalises repeated text |
| `REGION` | `General` | Default healthcare region |

LoRA hyperparameters are defined in the same file: rank 16, alpha 32, dropout 0.05.

## Training

Train a QLoRA adapter on the configured dataset:

```bash
python -m src.medical_llm.train --num-train-epochs 3 --learning-rate 2e-4
```

To train on custom data, prepare a CSV with `instruction`, `input`, and `output` columns, upload it to the Hugging Face Hub as a dataset, and point `DATASET_NAME` and `ADAPTER_REPO_ID` at your dataset and adapter repositories.

## Evaluation

Reference training run:

| Metric | Value |
| --- | --- |
| Dataset | 6 fallback medical examples (used when the Hub dataset is unavailable) |
| Epochs | 1 |
| Final training loss | 3.417 |
| Mean token accuracy | 0.3951 |
| Runtime | 156.2 seconds |

This run verifies the training pipeline end to end. It is not a clinical benchmark and should not be read as a measure of medical accuracy.

## Deployment

The `hf_space_medical_llama/` folder contains the Hugging Face Space deployment. It loads `meta-llama/Llama-3.2-1B-Instruct` with the published adapter from [RajdeepSingh-ai/medical-llama-medical-qa](https://huggingface.co/RajdeepSingh-ai/medical-llama-medical-qa) and requires an `HF_TOKEN` Space secret with access to the gated base model. The Space runs on Python 3.11 with Gradio 4.44.1.

## Limitations

- The base model is small (1.1B parameters). Answers can be incomplete or incorrect, particularly for uncommon conditions.
- Training and evaluation so far are pipeline-scale, not clinical-scale. The system has not been validated for diagnosis or treatment decisions.
- OCR quality depends on scan quality. Unreadable values should be typed manually.
- Region support covers a fixed set of countries; other regions fall back to general guidance.

## Safety

This project is for research and education. It does not provide medical advice, diagnosis, or treatment. In an emergency, contact local emergency services. Always confirm medical decisions with a qualified healthcare professional.

## Author

Rajdeep Kumar Singh

- GitHub: [rajdeepkumar200](https://github.com/rajdeepkumar200)
- LinkedIn: [rajdeep-kumar-singh-ai](https://www.linkedin.com/in/rajdeep-kumar-singh-ai/)
- Hugging Face: [RajdeepSingh-ai](https://huggingface.co/RajdeepSingh-ai)
