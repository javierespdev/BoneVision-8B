#!/usr/bin/env python3
import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# ── Meta-tensor / tied-weights patches (same as train.py / evaluate.py) ─────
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
# ─────────────────────────────────────────────────────────────────────────────

from PIL import Image
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, AutoModel, AutoTokenizer
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

warnings.filterwarnings("ignore", category=UserWarning)

# ─── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH    = "./models/internvl_finetune_v2"
TEST_DATA     = "./data/test_stratified_7cls.jsonl"
IMAGE_FOLDER  = "./data"
OUTPUT_DIR    = "./results/attention"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
DTYPE         = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

IMG_CONTEXT_TOKEN   = "<IMG_CONTEXT>"
LORA_R              = 32
LORA_ALPHA          = 64
LORA_DROPOUT        = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
# ─────────────────────────────────────────────────────────────────────────────


def build_transform(size: int) -> T.Compose:
    return T.Compose([
        T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ─── Attention rollout ────────────────────────────────────────────────────────

def capture_attention_maps(vision_model) -> tuple:
    """
    Register forward hooks on each InternAttention.attn_drop module.

    InternAttention._naive_attn computes:
        attn = (q @ k.T * scale).softmax(-1)
        attn = self.attn_drop(attn)   ← hook point: input[0] is [B, H, T, T]

    Returns (maps_list, hooks_list). Call hook.remove() on each hook when done.
    """
    maps: list[torch.Tensor] = []
    hooks = []
    for layer in vision_model.encoder.layers:
        def _hook(*args, _maps=maps):
            _maps.append(args[1][0].detach().float())   # args[1] = input tuple, [B, H, T, T]
        hooks.append(layer.attn.attn_drop.register_forward_hook(_hook))
    return maps, hooks


def attention_rollout(attentions: list) -> torch.Tensor:
    """
    Aggregate self-attention across all ViT layers.

    Samira Abnar & Willem Zuidema (2020): "Quantifying Attention Flow in
    Transformers". Each layer's attention matrix is averaged over heads,
    blended with the identity (to model residual connections), and
    multiplied through the layer stack.

    attentions : list of Tensors, each [1, num_heads, num_tokens, num_tokens]
    returns    : Tensor [num_tokens, num_tokens]
    """
    result = None
    for attn in attentions:
        a = attn.squeeze(0).mean(dim=0)                   # [T, T]
        a = 0.5 * a + 0.5 * torch.eye(a.shape[0], device=a.device)
        a = a / a.sum(dim=-1, keepdim=True)               # row-normalise
        result = a if result is None else a @ result
    return result                                          # [T, T]


def rollout_to_heatmap(rollout: torch.Tensor, patch_grid: int) -> np.ndarray:
    """
    Extract attention from the [CLS] token (index 0) to every spatial patch
    (indices 1:) and reshape to (patch_grid, patch_grid).
    Normalises to [0, 1].
    """
    patch_attn = rollout[0, 1:].cpu().numpy()             # [patch_grid^2]
    heatmap    = patch_attn.reshape(patch_grid, patch_grid)
    lo, hi     = heatmap.min(), heatmap.max()
    return (heatmap - lo) / (hi - lo + 1e-8)


def overlay_heatmap(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.55,
    cmap: str = "jet",
) -> np.ndarray:
    """Upsample heatmap to image size and alpha-blend with the original."""
    w, h = image.size
    hm_pil  = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        (w, h), resample=Image.BILINEAR
    )
    hm_np   = np.array(hm_pil, dtype=np.float32) / 255.0
    hm_rgb  = plt.get_cmap(cmap)(hm_np)[..., :3]          # drop alpha channel
    img_np  = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    return np.clip((1 - alpha) * img_np + alpha * hm_rgb, 0, 1)


# ─── Per-sample visualisation ────────────────────────────────────────────────

def visualize_sample(
    model,
    config,
    sample: dict,
    device: str,
    out_path: str,
    idx: int,
) -> None:
    image_size = config.force_image_size
    patch_size = config.vision_config.patch_size
    patch_grid = image_size // patch_size          # e.g. 448 // 14 = 32

    # Ground-truth label from the first line of the assistant turn
    gt_line = sample["conversations"][1]["value"].split("\n")[0]
    gt_label = gt_line.replace("Diagnosis:", "").strip()
    img_name = os.path.basename(sample.get("image", f"sample_{idx}"))

    # Load original image (keep for display) and preprocessed tensor
    img_path = os.path.join(IMAGE_FOLDER, sample.get("image", ""))
    original = Image.open(img_path).convert("RGB").resize(
        (image_size, image_size), Image.BICUBIC
    )
    pixel_values = (
        build_transform(image_size)(original)
        .unsqueeze(0)
        .to(dtype=DTYPE, device=device)
    )

    # Register hooks on attn_drop to capture attention weights per layer
    attn_maps, hooks = capture_attention_maps(model.vision_model)
    try:
        with torch.no_grad():
            model.vision_model(pixel_values)
    finally:
        for h in hooks:
            h.remove()

    rollout = attention_rollout(attn_maps)
    heatmap = rollout_to_heatmap(rollout, patch_grid)
    blended = overlay_heatmap(original, heatmap)

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(
        f"[{idx}]  {img_name}   |   GT: {gt_label}",
        fontsize=11, y=1.01,
    )

    axes[0].imshow(original)
    axes[0].set_title("Radiografía original", fontsize=10)
    axes[0].axis("off")

    im = axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title(f"Mapa de atención ViT\n({patch_grid}×{patch_grid} parches)", fontsize=10)
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(blended)
    axes[2].set_title("Superposición (α=0.55)", fontsize=10)
    axes[2].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{idx:3d}] {gt_label:<28s}  →  {out_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="ViT attention rollout visualiser")
    parser.add_argument(
        "--indices", type=int, nargs="+",
        help="Specific sample indices to visualise",
    )
    parser.add_argument(
        "--n", type=int, default=5,
        help="Number of samples to visualise from the start (default: 5)",
    )
    parser.add_argument(
        "--model", default=MODEL_PATH,
        help=f"Path to fine-tuned model (default: {MODEL_PATH})",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Flash Attention does not expose attention weights — force eager
    print("Loading model with attn_implementation='eager' ...")
    model_path = args.model
    config    = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    tok_path  = (
        model_path
        if os.path.exists(os.path.join(model_path, "tokenizer_config.json"))
        else "OpenGVLab/InternVL3_5-8B"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tok_path, trust_remote_code=True, use_fast=False
    )
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype=DTYPE,
        attn_implementation="eager",
        trust_remote_code=True,
    )
    torch.linspace = _orig_linspace

    model.language_model = get_peft_model(
        model.language_model,
        LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=LORA_DROPOUT, bias="none", task_type="CAUSAL_LM",
        ),
    )
    _sd = load_safetensors(
        os.path.join(model_path, "model.safetensors"), device="cpu"
    )
    model.load_state_dict(_sd, strict=False)
    del _sd

    model = model.to(device).eval()
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    print(f"Model ready on {device}  |  patch_grid = "
          f"{config.force_image_size // config.vision_config.patch_size}×"
          f"{config.force_image_size // config.vision_config.patch_size}\n")

    with open(TEST_DATA) as f:
        samples = [json.loads(l) for l in f if l.strip()]

    indices = args.indices if args.indices else list(range(args.n))
    print(f"Visualising {len(indices)} sample(s) → {OUTPUT_DIR}/\n")

    for idx in indices:
        if idx >= len(samples):
            print(f"  [WARN] Index {idx} out of range (total {len(samples)}), skipping.")
            continue
        img_key = samples[idx].get("image", "")
        if not img_key:
            print(f"  [WARN] Sample {idx} has no image, skipping.")
            continue
        img_name = os.path.splitext(os.path.basename(img_key))[0]
        out_path = os.path.join(OUTPUT_DIR, f"attn_{idx:03d}_{img_name}.png")
        try:
            visualize_sample(model, config, samples[idx], device, out_path, idx)
        except Exception as exc:
            print(f"  [WARN] Sample {idx} failed: {exc}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
