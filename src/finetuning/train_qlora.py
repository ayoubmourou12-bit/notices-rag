"""Entraînement QLoRA d'un modèle instruct ~3B sur GPU T4 avec suivi MLflow (S7)."""
import json
from pathlib import Path

import yaml


def format_instruction(example: dict) -> str:
    return (
        "### Instruction:\n"
        "Réponds uniquement à partir du contexte fourni en citant [chunk_id].\n"
        f"### Contexte:\n{example['context']}\n"
        f"### Question:\n{example['question']}\n"
        f"### Réponse:\n{example['answer']}"
    )


def train_qlora(
    train_path: str = "data/finetuning/train.jsonl",
    output_dir: str | None = None,
    epochs: int = 1,
    batch_size: int = 4,
    lr: float = 2e-4,
    seed: int = 42,
) -> Path:
    """Lance le fine-tuning QLoRA (nécessite peft, bitsandbytes et GPU CUDA)."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    llm_cfg = yaml.safe_load(Path("configs/llm.yaml").read_text(encoding="utf-8"))
    base_model = llm_cfg["base_finetune_model"]
    out = Path(output_dir or llm_cfg["finetuned_model_dir"])
    rows = [json.loads(line) for line in Path(train_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [format_instruction(r) for r in rows]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    encodings = [tok(t, truncation=True, max_length=512) for t in texts]

    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb_cfg, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)

    class _ListDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(encodings)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v) for k, v in encodings[idx].items()}
            item["labels"] = item["input_ids"].clone()
            return item

    args = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        seed=seed,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=_ListDataset())
    trainer.train()
    model.save_pretrained(out)
    tok.save_pretrained(out)

    try:
        import mlflow

        mlflow.set_experiment("notices-rag-qlora")
        with mlflow.start_run(run_name="qlora-3b"):
            mlflow.log_params({"base_model": base_model, "epochs": epochs, "lr": lr, "seed": seed})
            mlflow.log_artifacts(str(out), artifact_path="adapter")
    except ImportError:
        pass

    return out


if __name__ == "__main__":
    train_qlora()
