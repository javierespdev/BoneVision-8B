#!/usr/bin/env python3
"""
evaluate.py — Evaluate the fine-tuned InternVL3.5 model on test_stratified.jsonl.

Outputs:
  • Per-sample prediction log (stdout)
  • Per-class precision / recall / F1 table (stdout)
  • Overall accuracy (stdout)
  • ROUGE-1 / ROUGE-2 / ROUGE-L scores (stdout)
  • results/confusion_matrix.png
  • results/rouge_scores.png
"""
import json
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# ── Patch torch.linspace before any model code runs (meta-tensor fix) ───────
_orig_linspace = torch.linspace

def _safe_linspace(*args, **kwargs):
    t = _orig_linspace(*args, **kwargs)
    if t.is_meta:
        kwargs.pop("device", None)
        return _orig_linspace(*args, device="cpu", **kwargs)
    return t

torch.linspace = _safe_linspace

import transformers.modeling_utils as _mu

_orig_mark_tied = _mu.PreTrainedModel.mark_tied_weights_as_initialized

def _safe_mark_tied(self):
    if not hasattr(self, "all_tied_weights_keys"):
        self.__class__.all_tied_weights_keys = property(lambda _: {})
    return _orig_mark_tied(self)

_mu.PreTrainedModel.mark_tied_weights_as_initialized = _safe_mark_tied

# transformers 5.0 added caching_allocator_warmup which calls model.all_tied_weights_keys
# before the InternVL model (saved with transformers 4.x code) has it set up.
# This function is a performance-only CUDA warm-up; skipping it is safe.
_orig_warmup = getattr(_mu, "caching_allocator_warmup", None)
if _orig_warmup is not None:
    def _safe_warmup(model, device_map, hf_quantizer):
        try:
            return _orig_warmup(model, device_map, hf_quantizer)
        except AttributeError:
            pass
    _mu.caching_allocator_warmup = _safe_warmup
# ────────────────────────────────────────────────────────────────────────────

from PIL import Image
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, AutoModel, AutoTokenizer
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

try:
    from rouge_score import rouge_scorer as _rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("[WARN] rouge_score not installed — skipping ROUGE metrics. "
          "Install with: pip install rouge-score")

warnings.filterwarnings("ignore", category=UserWarning)

# ─── CONFIG ─────────────────────────────────────────────────────────────────
MODEL_PATH = "/content/internvl3.5-btxrd-finetuning/models/internvl_finetune_v2"
TEST_DATA      = "./data/test_stratified_7cls.jsonl"
IMAGE_FOLDER   = "./data"
OUTPUT_DIR     = "./results"
MAX_NEW_TOKENS = 128

IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN   = "<img>"
IMG_END_TOKEN     = "</img>"
SYSTEM_PROMPT     = "You are an expert radiologist specialized in musculoskeletal imaging."
IMAGENET_MEAN     = (0.485, 0.456, 0.406)
IMAGENET_STD      = (0.229, 0.224, 0.225)
DTYPE             = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

CLASSES = [
    "giant cell tumor",
    "multiple osteochondromas",
    "osteochondroma",
    "synovial osteochondroma",
    "osteofibroma",
    "osteosarcoma",
    "simple bone cyst",
]

# Must match train.py exactly so the LoRA structure aligns with saved weights
LORA_R              = 32
LORA_ALPHA          = 64
LORA_DROPOUT        = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# ────────────────────────────────────────────────────────────────────────────


def build_transform(size: int) -> T.Compose:
    return T.Compose([
        T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def extract_diagnosis(text: str) -> str:
    """Extract and normalise the diagnosis label from a response string."""
    m = re.search(r"Diagnosis:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip()
    label = raw.lower()
    if label in CLASSES:
        return label
    for cls in CLASSES:
        if cls in label:
            return cls
    return label  # unknown — will show up as extra row/col in matrix


def run_inference(
    model, tokenizer, config, sample: dict, device: str
) -> str:
    """Build the prompt for one sample, run generation, return decoded text."""
    image_size  = config.force_image_size
    patch       = config.vision_config.patch_size
    dr          = config.downsample_ratio
    num_img_tok = int((image_size // patch) ** 2 * dr ** 2)

    # ── Image ────────────────────────────────────────────────────────────────
    pixel_values = torch.zeros(
        1, 3, image_size, image_size, dtype=DTYPE, device=device
    )
    if sample.get("image"):
        img_path = os.path.join(IMAGE_FOLDER, sample["image"])
        try:
            img = Image.open(img_path).convert("RGB")
            pixel_values = (
                build_transform(image_size)(img)
                .unsqueeze(0)
                .to(dtype=DTYPE, device=device)
            )
        except Exception as exc:
            print(f"  [WARN] Cannot load {img_path}: {exc}")

    # ── Prompt (same ChatML format used in training) ─────────────────────────
    img_str  = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_img_tok + IMG_END_TOKEN
    user_txt = sample["conversations"][0]["value"].replace("<image>", img_str)
    prompt   = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_txt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    input_ids   = tokenizer.encode(
        prompt, add_special_tokens=False, return_tensors="pt"
    ).to(device)
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    # InternVLChatModel.generate calls language_model.generate(inputs_embeds=...)
    # internally — the output contains ONLY the generated tokens, not the prompt.
    # Slicing by input_ids.shape[1] would skip past the output entirely.
    return tokenizer.decode(out[0], skip_special_tokens=True)


# ─── Metrics (pure numpy, no sklearn required) ──────────────────────────────

def build_confusion_matrix(
    y_true: list, y_pred: list, labels: list
) -> np.ndarray:
    idx = {l: i for i, l in enumerate(labels)}
    cm  = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm


def per_class_metrics(cm: np.ndarray, labels: list) -> list:
    rows = []
    for i, cls in enumerate(labels):
        tp      = int(cm[i, i])
        fp      = int(cm[:, i].sum()) - tp
        fn      = int(cm[i, :].sum()) - tp
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (
            2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        )
        rows.append((cls, prec, rec, f1, support))
    return rows


def plot_confusion_matrix(
    cm: np.ndarray, labels: list, accuracy: float, out_path: str
) -> None:
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted label", fontsize=12, labelpad=8)
    ax.set_ylabel("True label", fontsize=12, labelpad=8)
    ax.set_title(
        f"Confusion Matrix — InternVL3.5 Fine-tuned (BTXRD)\n"
        f"Overall accuracy: {accuracy:.2%}  |  test_stratified  (n={int(cm.sum())})",
        fontsize=13,
        pad=16,
    )

    thresh = cm.max() / 2.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center", fontsize=9,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nConfusion matrix saved -> {out_path}")
    plt.show()


# ─── ROUGE ───────────────────────────────────────────────────────────────────

def compute_rouge(
    references: list[str],
    hypotheses: list[str],
    labels: list[str],
) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L.
    Returns dict with aggregate scores and per-class ROUGE-L.
    """
    scorer = _rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)

    r1, r2, rl = [], [], []
    per_class: dict[str, list[float]] = {cls: [] for cls in set(labels)}

    for ref, hyp, cls in zip(references, hypotheses, labels):
        scores = scorer.score(ref, hyp)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rl_f = scores["rougeL"].fmeasure
        rl.append(rl_f)
        if cls in per_class:
            per_class[cls].append(rl_f)

    return {
        "rouge1": float(np.mean(r1)),
        "rouge2": float(np.mean(r2)),
        "rougeL": float(np.mean(rl)),
        "per_class_rougeL": {
            cls: float(np.mean(v)) for cls, v in per_class.items() if v
        },
    }


def print_rouge(results: dict) -> None:
    print(f"\n{'='*65}")
    print(f"  ROUGE scores (hypothesis vs. GPT-4o synthetic reference)")
    print(f"{'='*65}")
    print(f"  ROUGE-1 : {results['rouge1']:.4f}")
    print(f"  ROUGE-2 : {results['rouge2']:.4f}")
    print(f"  ROUGE-L : {results['rougeL']:.4f}")
    print(f"\n  ROUGE-L per class:")
    for cls, val in sorted(results["per_class_rougeL"].items(), key=lambda x: -x[1]):
        print(f"    {cls:<30s}  {val:.4f}")


def plot_rouge(results: dict, out_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: aggregate bar chart ────────────────────────────────────────────
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    values  = [results["rouge1"], results["rouge2"], results["rougeL"]]
    colors  = ["#2196F3", "#FF9800", "#4CAF50"]
    ax = axes[0]
    bars = ax.bar(metrics, values, color=colors, width=0.5,
                  edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11,
                fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F-measure", fontsize=11)
    ax.set_title("ROUGE global\n(InternVL3.5 v2 vs. referencia GPT-4o)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    # ── Right: per-class ROUGE-L horizontal bars ─────────────────────────────
    pc = results["per_class_rougeL"]
    cls_sorted = sorted(pc.items(), key=lambda x: x[1])
    cls_names  = [c for c, _ in cls_sorted]
    cls_vals   = [v for _, v in cls_sorted]
    bar_colors = ["#4CAF50" if v >= 0.5 else "#FF9800" if v >= 0.3 else "#F44336"
                  for v in cls_vals]

    ax2 = axes[1]
    h_bars = ax2.barh(cls_names, cls_vals, color=bar_colors,
                      edgecolor="white", linewidth=0.4)
    for bar, val in zip(h_bars, cls_vals):
        ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{val:.3f}", va="center", fontsize=9)
    ax2.set_xlim(0, 1.0)
    ax2.set_xlabel("ROUGE-L F-measure", fontsize=11)
    ax2.set_title("ROUGE-L por clase", fontsize=11)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    fig.suptitle("Calidad textual de los informes generados", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"ROUGE plot saved -> {out_path}")
    plt.close(fig)


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Load model ───────────────────────────────────────────────────────────
    print(f"Loading model from {MODEL_PATH} ...")
    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
        print("Flash Attention 2: ON")
    except ImportError:
        attn_impl = "eager"
        print("Flash Attention 2: OFF")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    config    = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tok_path  = MODEL_PATH if os.path.exists(os.path.join(MODEL_PATH, "tokenizer_config.json")) else "OpenGVLab/InternVL3_5-8B"
    tokenizer = AutoTokenizer.from_pretrained(
        tok_path, trust_remote_code=True, use_fast=False
    )
    # Load on CPU first — avoids accelerate hooks that conflict with PEFT.
    # torch_dtype=DTYPE ensures bfloat16 (16 GB), so the later .to(device) is fast.
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=DTYPE,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    torch.linspace = _orig_linspace  # restore after model init (same as train.py)

    # The checkpoint was saved with PEFT LoRA naming (base_model.model.model.*).
    # AutoModel loads plain architecture → LM weights MISSING.
    # Fix: apply same LoRA structure so key names match, then reload safetensors.
    model.language_model = get_peft_model(
        model.language_model,
        LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=LORA_DROPOUT, bias="none", task_type="CAUSAL_LM",
        ),
    )
    print("Reloading weights with LoRA structure in place ...")
    _sd = load_safetensors(os.path.join(MODEL_PATH, "model.safetensors"), device="cpu")
    model.load_state_dict(_sd, strict=False)
    del _sd

    print(f"Moving model to {device} ...")
    model = model.to(device)

    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model.eval()
    print(f"Model on {device}  |  dtype: {DTYPE}\n")

    # ── Load test data ───────────────────────────────────────────────────────
    with open(TEST_DATA) as f:
        samples = [json.loads(line) for line in f if line.strip()]
    print(f"Test samples: {len(samples)}\n")

    # ── Inference loop ───────────────────────────────────────────────────────
    y_true: list[str] = []
    y_pred: list[str] = []
    references: list[str] = []   # full GPT-4o reference text
    hypotheses: list[str] = []   # full model-generated text

    for i, sample in enumerate(samples):
        ref_text   = sample["conversations"][1]["value"]
        gt_label   = extract_diagnosis(ref_text)
        response   = run_inference(model, tokenizer, config, sample, device)
        pred_label = extract_diagnosis(response)

        y_true.append(gt_label)
        y_pred.append(pred_label)
        references.append(ref_text)
        hypotheses.append(response)

        mark = "+" if gt_label == pred_label else "-"
        print(
            f"[{i+1:3d}/{len(samples)}] [{mark}]  "
            f"gt={gt_label:<28s}  pred={pred_label}"
        )

    # ── Metrics ──────────────────────────────────────────────────────────────
    all_labels = sorted(set(y_true) | set(y_pred))
    n_correct  = sum(t == p for t, p in zip(y_true, y_pred))
    accuracy   = n_correct / len(y_true)

    print(f"\n{'='*65}")
    print(f"  Overall accuracy: {accuracy:.4f}  ({n_correct}/{len(y_true)})")
    print(f"{'='*65}")

    cm   = build_confusion_matrix(y_true, y_pred, all_labels)
    rows = per_class_metrics(cm, all_labels)

    col_w = max(len(cls) for cls, *_ in rows) + 2
    header = f"{'Class':<{col_w}}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  {'N':>5}"
    print(f"\n{header}")
    print("─" * len(header))
    for cls, prec, rec, f1, sup in rows:
        print(f"  {cls:<{col_w - 2}}  {prec:6.3f}  {rec:6.3f}  {f1:6.3f}  {sup:5d}")

    # ── Confusion matrix plot ────────────────────────────────────────────────
    out_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, all_labels, accuracy, out_path)

    # ── ROUGE scores ─────────────────────────────────────────────────────────
    if ROUGE_AVAILABLE:
        rouge_results = compute_rouge(references, hypotheses, y_true)
        print_rouge(rouge_results)
        rouge_path = os.path.join(OUTPUT_DIR, "rouge_scores.png")
        plot_rouge(rouge_results, rouge_path)
    else:
        print("\n[SKIP] ROUGE not computed — install rouge-score and rerun.")


if __name__ == "__main__":
    main()
