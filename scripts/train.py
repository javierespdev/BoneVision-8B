#!/usr/bin/env python3
import json
import os
import types
import warnings

import torch

warnings.filterwarnings(
    "ignore",
    message="None of the inputs have requires_grad=True",
    category=UserWarning,
)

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
        self.__class__.all_tied_weights_keys = property(lambda s: {})
    return _orig_mark_tied(self)


_mu.PreTrainedModel.mark_tied_weights_as_initialized = _safe_mark_tied

from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from peft import LoraConfig, get_peft_model
from transformers import EarlyStoppingCallback

# CONFIG
MODEL_PATH = "OpenGVLab/InternVL3_5-8B"
TRAIN_DATA = "./data/train_stratified_7cls_bal.jsonl"
VALID_DATA = "./data/valid_stratified_7cls.jsonl"
IMAGE_FOLDER = "./data"
OUTPUT_DIR = "./work_dirs/internvl_finetune_v2"
MAX_LENGTH = 8192

BATCH_SIZE = 2
GRAD_ACCUM = 8
LR_LLM = 1e-5
LR_PROJ = 5e-5
MAX_EPOCHS = 30

LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05

DIAGNOSIS_WEIGHT = 5.0

IGNORE_INDEX = -100
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"

SYSTEM_PROMPT = "You are an expert radiologist specialized in musculoskeletal imaging."

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


# TRANSFORMS
def build_transform(size: int, augment: bool = False) -> T.Compose:
    ops = [T.Resize((size, size), interpolation=InterpolationMode.BICUBIC)]
    if augment:
        ops += [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=10),
        ]
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


# DATASET
class InternVLDataset(Dataset):
    def __init__(
        self, path: str, image_folder: str, tokenizer, config, max_length: int,
        augment: bool = False,
    ):
        with open(path) as f:
            self.samples = [json.loads(l) for l in f if l.strip()]

        self.tokenizer = tokenizer
        self.image_folder = image_folder
        self.max_length = max_length
        self.image_size = config.force_image_size
        self.transform = build_transform(self.image_size, augment=augment)

        patch = config.vision_config.patch_size
        dr = config.downsample_ratio
        self.num_img_tok = int((self.image_size // patch) ** 2 * dr**2)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        s = self.samples[i]
        conv = s["conversations"]

        pixel_values = torch.zeros(1, 3, self.image_size, self.image_size)
        if s.get("image"):
            img_path = os.path.join(self.image_folder, s["image"])
            try:
                img = Image.open(img_path).convert("RGB")
                pixel_values = self.transform(img).unsqueeze(0)
            except Exception as e:
                print(f"[WARN] Could not load {img_path}: {e}")

        img_str = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_img_tok + IMG_END_TOKEN
        ids, labels, weights = self._tokenize(conv, img_str)

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "token_weights": torch.tensor(weights, dtype=torch.float32),
            "pixel_values": pixel_values,
            "image_flags": torch.tensor([1], dtype=torch.long),
        }

    def _tokenize(self, conv: list, img_str: str):
        tok = self.tokenizer

        # System
        system_text = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        ids = tok.encode(system_text, add_special_tokens=False)
        labels = [IGNORE_INDEX] * len(ids)
        weights = [1.0] * len(ids)

        # User
        user_content = conv[0]["value"].replace("<image>", img_str)
        user_text = (
            f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"
        )
        user_ids = tok.encode(user_text, add_special_tokens=False)
        ids += user_ids
        labels += [IGNORE_INDEX] * len(user_ids)
        weights += [1.0] * len(user_ids)

        # Assistant
        gpt_text = conv[1]["value"]
        gpt_ids = tok.encode(gpt_text + "<|im_end|>\n", add_special_tokens=False)
        ids += gpt_ids
        labels += list(gpt_ids)

        if gpt_text.startswith("Diagnosis:"):
            first_line = gpt_text.split("\n")[0]
            n_diag = len(tok.encode(first_line, add_special_tokens=False))
            token_w = [DIAGNOSIS_WEIGHT] * n_diag + [1.0] * (len(gpt_ids) - n_diag)
        else:
            token_w = [1.0] * len(gpt_ids)

        weights += token_w

        return (
            ids[: self.max_length],
            labels[: self.max_length],
            weights[: self.max_length],
        )


def collate_fn(batch: list) -> dict:
    def pad(tensors, pad_val):
        return torch.nn.utils.rnn.pad_sequence(
            tensors, batch_first=True, padding_value=pad_val
        )

    return {
        "input_ids": pad([b["input_ids"] for b in batch], 0),
        "labels": pad([b["labels"] for b in batch], IGNORE_INDEX),
        "token_weights": pad([b["token_weights"] for b in batch], 1.0),
        "pixel_values": torch.cat([b["pixel_values"] for b in batch]).to(DTYPE),
        "image_flags": torch.cat([b["image_flags"] for b in batch]),
    }


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        weights = inputs.pop("token_weights")
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_w = weights[..., 1:].contiguous()

        loss_per_tok = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=IGNORE_INDEX,
        ).view(shift_labels.shape)

        mask = shift_labels != IGNORE_INDEX
        loss = (loss_per_tok * shift_w)[mask].mean()

        return (loss, outputs) if return_outputs else loss

    def create_optimizer(self):
        llm_params = []
        proj_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "mlp1" in name:
                proj_params.append(param)
            else:
                llm_params.append(param)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": llm_params, "lr": LR_LLM},
                {"params": proj_params, "lr": LR_PROJ},
            ],
            weight_decay=0.05,
        )
        return self.optimizer


def _patch_extract_feature(model):
    orig_extract = model.extract_feature

    def patched_extract_feature(self, pixel_values):
        with torch.no_grad():
            features = orig_extract(pixel_values)
        return features.detach().requires_grad_(True)

    model.extract_feature = types.MethodType(patched_extract_feature, model)
    return model


def setup_trainable_params(model):
    for param in model.parameters():
        param.requires_grad = False

    # LoRA
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.language_model = get_peft_model(model.language_model, lora_cfg)

    for param in model.mlp1.parameters():
        param.requires_grad = True

    model = _patch_extract_feature(model)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    def count(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    print(f"\n{'─'*55}")
    print(f"  Trainable parameters by component:")
    print(f"  language_model (LoRA r={LORA_R}): {count(model.language_model):>10,}")
    print(f"  mlp1 (projector):         {count(model.mlp1):>10,}")
    print(f"  vision encoder:           {'FROZEN':>10}")
    print(f"  {'─'*40}")
    print(f"  TOTAL trainable:          {trainable:>10,}")
    print(f"  TOTAL parameters:         {total:>10,}")
    print(f"  % trainable:              {100*trainable/total:>9.2f}%")
    print(f"{'─'*55}\n")

    return model


def main():
    print(f"dtype: {DTYPE}")

    try:
        import flash_attn

        attn_impl = "flash_attention_2"
        print("Flash Attention 2: ON")
    except ImportError:
        attn_impl = "eager"
        print("Flash Attention 2: OFF")

    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, use_fast=False
    )

    model = AutoModel.from_pretrained(
        MODEL_PATH,
        dtype=DTYPE,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )

    torch.linspace = _orig_linspace

    model.img_context_token_id = tok.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
    model = setup_trainable_params(model)

    train_ds = InternVLDataset(TRAIN_DATA, IMAGE_FOLDER, tok, config, MAX_LENGTH, augment=True)
    val_ds = InternVLDataset(VALID_DATA, IMAGE_FOLDER, tok, config, MAX_LENGTH, augment=False)
    print(f"Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")

    train_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=MAX_EPOCHS,
        learning_rate=LR_LLM,
        bf16=(DTYPE == torch.bfloat16),
        fp16=(DTYPE == torch.float16),
        dataloader_num_workers=0,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        weight_decay=0.05,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = WeightedTrainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    print(f"Model saved {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
