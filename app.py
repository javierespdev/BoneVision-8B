"""
app.py — Live Gradio demo loading BoneVision-8B from HuggingFace Hub.

Usage (Colab cell):
    !uv run app.py
"""
import re
import warnings
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoConfig, AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
import gradio as gr
import torch
import transformers.modeling_utils as _mu
warnings.filterwarnings("ignore")


_orig_linspace = torch.linspace
def _safe_linspace(*args, **kwargs):
    t = _orig_linspace(*args, **kwargs)
    if t.is_meta:
        kwargs.pop("device", None)
        return _orig_linspace(*args, device="cpu", **kwargs)
    return t
torch.linspace = _safe_linspace


_orig_mark_tied = _mu.PreTrainedModel.mark_tied_weights_as_initialized
def _safe_mark_tied(self):
    if not hasattr(self, "all_tied_weights_keys"):
        self.__class__.all_tied_weights_keys = property(lambda _: {})
    return _orig_mark_tied(self)
_mu.PreTrainedModel.mark_tied_weights_as_initialized = _safe_mark_tied

_orig_warmup = getattr(_mu, "caching_allocator_warmup", None)
if _orig_warmup is not None:
    def _safe_warmup(model, device_map, hf_quantizer):
        try:
            return _orig_warmup(model, device_map, hf_quantizer)
        except AttributeError:
            pass
    _mu.caching_allocator_warmup = _safe_warmup


# ── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_ID       = "javierespdev/BoneVision-8B"
MAX_NEW_TOKENS = 256

SYSTEM_PROMPT     = "You are an expert radiologist specialized in musculoskeletal imaging."
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN   = "<img>"
IMG_END_TOKEN     = "</img>"
IMAGENET_MEAN     = (0.485, 0.456, 0.406)
IMAGENET_STD      = (0.229, 0.224, 0.225)
DTYPE             = torch.bfloat16

CLASSES = [
    "giant cell tumor",
    "multiple osteochondromas",
    "osteochondroma",
    "synovial osteochondroma",
    "osteofibroma",
    "osteosarcoma",
    "simple bone cyst",
]
# ─────────────────────────────────────────────────────────────────────────────


def build_transform(size):
    return T.Compose([
        T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_model():
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, use_fast=False)
    config    = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    model     = AutoModel.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        device_map={"": device},
        trust_remote_code=True,
    )
    torch.linspace = _orig_linspace
    model.language_model = get_peft_model(
        model.language_model,
        LoraConfig(
            r=32, lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        ),
    )
    # Download safetensors from HF Hub to local cache, then load to GPU
    sd_path = hf_hub_download(MODEL_ID, "model.safetensors")
    sd = load_safetensors(sd_path, device=device)
    model.load_state_dict(sd, strict=False)
    del sd
    model.eval()
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    return model, tokenizer, config, device


def run_inference(pil_image, age, gender):
    if pil_image is None:
        return "Upload an X-ray image first.", ""

    image_size  = CONFIG.force_image_size
    patch       = CONFIG.vision_config.patch_size
    dr          = CONFIG.downsample_ratio
    num_img_tok = int((image_size // patch) ** 2 * dr ** 2)

    pixel_values = (
        build_transform(image_size)(pil_image.convert("RGB"))
        .unsqueeze(0)
        .to(dtype=DTYPE, device=DEVICE)
    )

    gender_code = "M" if str(gender).lower().startswith("m") else "F"
    age_val     = int(age) if age else 0

    user_txt = (
        IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_img_tok + IMG_END_TOKEN + "\n"
        "Provide a detailed radiological report and locate the lesion.\n"
        f"Context: Patient: {age_val}/{gender_code}.\n"
        "Your response must follow this exact format:\n"
        "    Diagnosis: <one of: giant cell tumor | multiple osteochondromas | "
        "osteochondroma | synovial osteochondroma | osteofibroma | osteosarcoma | simple bone cyst>\n"
        "    Findings: <detailed radiological description>"
    )
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_txt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

    input_ids = TOKENIZER.encode(prompt, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    eos_id    = TOKENIZER.convert_tokens_to_ids("<|im_end|>")

    with torch.no_grad():
        out = MODEL.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=TOKENIZER.pad_token_id or TOKENIZER.eos_token_id,
        )
    output = TOKENIZER.decode(out[0], skip_special_tokens=True).strip()

    diag_m = re.search(r"Diagnosis:\s*(.+?)(?:\n|Findings:|$)", output, re.IGNORECASE | re.DOTALL)
    find_m = re.search(r"Findings:\s*(.+)$", output, re.IGNORECASE | re.DOTALL)

    raw_diag  = diag_m.group(1).strip() if diag_m else output
    diagnosis = next((c for c in CLASSES if c in raw_diag.lower()), raw_diag)
    findings  = find_m.group(1).strip() if find_m else output

    return f"## {diagnosis.title()}", findings


# ── Load model at startup ─────────────────────────────────────────────────────
print(f"Downloading and loading {MODEL_ID}…")
MODEL, TOKENIZER, CONFIG, DEVICE = load_model()
print("Model ready.")

# ── UI ────────────────────────────────────────────────────────────────────────
DISCLAIMER = (
    "**Research prototype — NOT for clinical use.** "
    "Outputs were generated by a model trained on a limited dataset "
    "and have not been validated for clinical decision support."
)

INFO_MD = """
**BoneVision-8B** — InternVL3.5-8B fine-tuned with **LoRA** (r=32, α=64) on the
[BTXRD](https://www.nature.com/articles/s41597-024-04311-y) dataset (3,746 bone X-rays, 7 tumor classes).
Test accuracy: **74.86 %** · F1-macro: **0.720** · ROUGE-L: **0.705**

Upload a bone X-ray and provide patient age and sex. The model generates a structured radiological report.
"""

with gr.Blocks(title="BoneVision-8B — Bone Tumor Classifier") as demo:

    gr.Markdown("# BoneVision-8B — Bone Tumor X-ray Classifier")
    gr.Markdown(INFO_MD)
    gr.Markdown(DISCLAIMER)

    with gr.Row():
        with gr.Column(scale=2):
            img_in = gr.Image(label="X-ray", type="pil", height=420)

        with gr.Column(scale=3):
            with gr.Row():
                age_in    = gr.Number(label="Patient age (years)", precision=0, minimum=0, maximum=120)
                gender_in = gr.Dropdown(choices=["Male", "Female"], label="Sex")
            run_btn      = gr.Button("Run inference", variant="primary")
            diag_out     = gr.Markdown(label="Diagnosis")
            findings_out = gr.Textbox(
                label="Radiological findings",
                lines=10,
                interactive=False,
            )

    run_btn.click(
        fn=run_inference,
        inputs=[img_in, age_in, gender_in],
        outputs=[diag_out, findings_out],
    )

    gr.Markdown(
        "**Model**: [javierespdev/BoneVision-8B](https://huggingface.co/javierespdev/BoneVision-8B) · "
        "**Code**: [GitHub](https://github.com/javierespantaleon/BoneVision-8B) · "
        "MIT License"
    )

if __name__ == "__main__":
    demo.launch(share=True)
