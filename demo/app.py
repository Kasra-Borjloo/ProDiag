import os
import time
import yaml
import torch
import numpy as np
import gradio as gr
import open_clip

MODEL_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DERM_CLASSES = ["MEL (Melanoma)", "NV (Nevus)", "BCC (Basal Cell Carcinoma)", "AK (Actinic Keratosis)", "BKL (Benign Keratosis)"]

# Fallback inline prompts so app.py works both in repo root and standalone on HF Spaces
TB_PROMPTS = [
    ("A normal chest X-ray", "A chest X-ray showing tuberculosis"),
    ("Normal chest radiograph", "Chest radiograph showing tuberculosis"),
    ("Chest X-ray of a healthy patient", "Chest X-ray of a patient with tuberculosis"),
    ("Frontal chest radiograph with normal findings", "Frontal chest radiograph with findings consistent with tuberculosis"),
    ("This chest X-ray appears normal", "This chest X-ray shows signs of tuberculosis"),
    ("Radiograph of normal lungs", "Radiograph with pulmonary tuberculosis"),
    ("Normal chest X-ray without infection", "Chest X-ray showing pulmonary tuberculosis"),
    ("Normal lungs on chest radiograph", "Chest radiograph indicating pulmonary TB"),
    ("Healthy chest X-ray", "Chest X-ray with active TB infection"),
    ("Normal thoracic radiograph", "Thoracic radiograph showing Mycobacterium tuberculosis infection"),
    ("Clear lungs on chest X-ray", "Tuberculous pulmonary infiltrate on chest X-ray"),
    ("Unremarkable chest radiograph", "Chest radiograph with tuberculous lesions"),
]

DERM_PROMPTS = [
    ["A skin lesion image of melanoma", "A skin lesion image of melanocytic nevus", "A skin lesion image of basal cell carcinoma", "A skin lesion image of actinic keratosis", "A skin lesion image of benign keratosis"],
    ["Clinical photograph showing melanoma", "Clinical photograph showing a benign nevus", "Clinical photograph showing basal cell carcinoma", "Clinical photograph showing actinic keratosis", "Clinical photograph showing seborrheic keratosis"],
    ["Dermatology photo of melanoma", "Dermatology photo of melanocytic nevus", "Dermatology photo of basal cell carcinoma", "Dermatology photo of actinic keratosis", "Dermatology photo of benign keratosis"],
    ["This skin lesion is melanoma", "This skin lesion is a melanocytic nevus", "This skin lesion is basal cell carcinoma", "This skin lesion is actinic keratosis", "This skin lesion is benign keratosis"],
    ["Skin lesion consistent with melanoma", "Skin lesion consistent with melanocytic nevus", "Skin lesion consistent with basal cell carcinoma", "Skin lesion consistent with actinic keratosis", "Skin lesion consistent with benign keratosis"],
    ["Image of a patient with melanoma", "Image of a patient with a benign mole", "Image of a patient with basal cell carcinoma", "Image of a patient with actinic keratosis", "Image of a patient with benign keratosis"],
    ["Malignant melanoma", "Melanocytic nevus", "Basal cell carcinoma", "Actinic keratosis", "Benign keratosis-like lesion"],
    ["Cutaneous melanoma", "Benign melanocytic mole", "Basal cell skin cancer", "Solar keratosis", "Seborrheic keratosis"],
    ["Melanocytic malignancy", "Common benign nevus", "Basal cell epithelioma", "Actinic precancerous keratosis", "Benign pigmented keratosis"],
    ["Skin cancer melanoma", "Harmless pigmented nevus", "Rodent ulcer basal cell carcinoma", "Sun-damaged actinic keratosis", "Non-cancerous seborrheic keratosis"],
    ["Invasive or in-situ melanoma", "Benign dermal nevus", "Cutaneous basal cell carcinoma", "Intraepithelial actinic keratosis", "Benign lichenoid or seborrheic keratosis"],
    ["Melanoma skin tumor", "Normal benign skin mole", "BCC skin carcinoma", "AK precancerous skin lesion", "BKL benign skin keratosis"],
]

model, preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
tokenizer = open_clip.get_tokenizer(MODEL_ID)
model = model.to(DEVICE).eval()
LOGIT_SCALE = model.logit_scale.exp().item()


@torch.no_grad()
def _cache_text_embeddings():
    def enc(texts):
        f = model.encode_text(tokenizer(texts).to(DEVICE))
        return f / f.norm(dim=-1, keepdim=True)

    tb_neg = enc([p[0] for p in TB_PROMPTS])
    tb_pos = enc([p[1] for p in TB_PROMPTS])
    tb_emb = torch.stack([tb_neg, tb_pos], dim=1)  # (12, 2, D)

    derm_flat = [t for row in DERM_PROMPTS for t in row]
    derm_emb = enc(derm_flat).view(len(DERM_PROMPTS), 5, -1)  # (12, 5, D)
    return tb_emb, derm_emb


TB_TEXT_EMB, DERM_TEXT_EMB = _cache_text_embeddings()


def entropy(p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


@torch.no_grad()
def analyze(image, task):
    if image is None:
        return {}, "Please upload or select an example image.", []

    img = image.convert("RGB")
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    x = preprocess(img).unsqueeze(0).to(DEVICE)
    v = model.encode_image(x)
    v = v / v.norm(dim=-1, keepdim=True)

    if task == "Chest X-Ray (TB Screening)":
        txt_emb = TB_TEXT_EMB
        labels = ["Normal", "Tuberculosis"]
        prompt_names = [p[1] for p in TB_PROMPTS]
        jsd_thresh = 0.08
    else:
        txt_emb = DERM_TEXT_EMB
        labels = DERM_CLASSES
        prompt_names = [row[0] for row in DERM_PROMPTS]
        jsd_thresh = 0.15

    logits = torch.einsum("d,mcd->mc", v[0], txt_emb) * LOGIT_SCALE
    probs = torch.softmax(logits, dim=-1).cpu().numpy()  # (M, C)

    if DEVICE == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    mean_p = probs.mean(axis=0)
    pred_idx = int(mean_p.argmax())
    msp = float(1.0 - mean_p.max())
    var = float(probs.var(axis=0).mean())
    jsd = float(entropy(mean_p) - entropy(probs).mean())
    flip = float((probs.argmax(axis=1) != pred_idx).mean())

    flag = "HIGH DISAGREEMENT — Refer to Clinician" if (jsd >= jsd_thresh or flip >= 0.25) else "LOW DISAGREEMENT — Prompts Consistent"
    summary = (
        f"### {flag}\n"
        f"- **Predicted Class:** {labels[pred_idx]} ({mean_p[pred_idx] * 100:.1f}%)\n"
        f"- **Prompt JSD:** `{jsd:.4f}` | **Prompt Var:** `{var:.4f}` | **Flip Rate:** `{flip * 100:.0f}%` | **MSP:** `{msp:.4f}`\n"
        f"- **Single-Pass Latency ({DEVICE.upper()}):** `{ms:.1f} ms` (12 cached prompts, 1 vision pass)"
    )

    prob_dict = {labels[i]: float(mean_p[i]) for i in range(len(labels))}
    rows = []
    for i in range(len(probs)):
        pi = int(probs[i].argmax())
        rows.append([i + 1, prompt_names[i], labels[pi], f"{probs[i, pi] * 100:.1f}%"])
    return prob_dict, summary, rows


base = os.path.dirname(os.path.abspath(__file__))
ex_dir = os.path.join(base, "examples")
examples = []
for fn, tsk in [
    ("cxr_tb_silent_failure.jpg", "Chest X-Ray (TB Screening)"),
    ("cxr_normal.jpg", "Chest X-Ray (TB Screening)"),
    ("derm_nevus_ambiguous.jpg", "Dermatology (5-Class Skin Lesion)"),
    ("derm_lesion_2.jpg", "Dermatology (5-Class Skin Lesion)"),
]:
    p = os.path.join(ex_dir, fn)
    if os.path.exists(p):
        examples.append([p, tsk])

with gr.Blocks(title="ProDiag — Single-Pass Prompt Disagreement") as demo:
    gr.Markdown(
        "# ProDiag: Single-Pass Prompt Disagreement Demo\n"
        "Upload a chest X-ray or skin lesion photo to inspect BiomedCLIP's zero-shot prediction and cross-prompt disagreement "
        "(12 cached affirmative clinical prompts, 1 vision-encoder pass, zero image perturbation). "
        "*Research prototype only — not for clinical diagnosis.*"
    )
    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(type="pil", label="Medical Image")
            task_in = gr.Radio(
                ["Chest X-Ray (TB Screening)", "Dermatology (5-Class Skin Lesion)"],
                value="Chest X-Ray (TB Screening)",
                label="Clinical Task",
            )
            run_btn = gr.Button("Analyze (Single-Pass)", variant="primary")
        with gr.Column(scale=1):
            summary_out = gr.Markdown(label="Disagreement Triage")
            prob_out = gr.Label(num_top_classes=5, label="Ensemble Mean Probabilities")

    table_out = gr.Dataframe(
        headers=["#", "Prompt Template", "Prompt Prediction", "Confidence"],
        label="Per-Prompt Breakdown (12 Cached Clinical Prompts)",
    )

    if examples:
        gr.Examples(examples=examples, inputs=[img_in, task_in], label="Real Benchmark Examples (Shenzhen CXR & PAD-UFES-20)")

    run_btn.click(analyze, inputs=[img_in, task_in], outputs=[prob_out, summary_out, table_out])

if __name__ == "__main__":
    demo.launch()
