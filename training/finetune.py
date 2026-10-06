"""Fine-tune the bge-m3 embedder on the course's question and passage pairs, with LoRA.

    python training/finetune.py

LoRA trains small low-rank matrices beside the frozen attention weights (about 1% of the
parameters), so a 568M-parameter model trains on an 8 GB laptop gpu. The cached loss splits each
batch of 64 pairs into small pieces, so every question still sees 63 other passages as negatives.
The adapter is merged into the model and saved to models/, which eval/run.py can then use.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "eval" / "data" / "training_pairs.jsonl"
OUTPUT = ROOT / "models" / "bge-m3-courses"


def retrieval_evaluator(pairs: list[dict]) -> InformationRetrievalEvaluator:
    """Each validation question must find its own passage among all validation passages."""
    queries = {str(i): pair["question"] for i, pair in enumerate(pairs)}
    passages = {str(i): pair["passage"] for i, pair in enumerate(pairs)}
    relevant = {str(i): {str(i)} for i in range(len(pairs))}
    return InformationRetrievalEvaluator(
        queries,
        passages,
        relevant,
        name="validation",
        accuracy_at_k=[1, 5],
        show_progress_bar=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="BAAI/bge-m3")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()

    pairs = [json.loads(line) for line in PAIRS.open(encoding="utf-8")]
    random.Random(0).shuffle(pairs)
    validation, train = pairs[:300], pairs[300:]

    model = SentenceTransformer(args.base, model_kwargs={"torch_dtype": "bfloat16"})
    model.max_seq_length = 384
    transformer = model[0]
    lora = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.1,
        target_modules=["query", "key", "value", "dense"],
    )
    transformer.model = get_peft_model(transformer.model, lora)
    transformer.model.print_trainable_parameters()
    evaluator = retrieval_evaluator(validation)
    print("before:", {k: round(v, 4) for k, v in evaluator(model).items() if "accuracy" in k})

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(ROOT / "models" / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=2e-4,
        warmup_steps=0.1,
        bf16=True,
        # two questions about the same chunk in a batch would count each other's passage as wrong
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        report_to="none",
    )
    dataset = Dataset.from_list(
        [{"anchor": p["question"], "positive": p["passage"]} for p in train]
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=8),
        evaluator=evaluator,
    )
    trainer.train()
    print("after:", {k: round(v, 4) for k, v in evaluator(model).items() if "accuracy" in k})

    # folding the adapter into the weights gives a plain model, as fast as the original
    peft_model: PeftModel = transformer.model
    transformer.model = peft_model.merge_and_unload()
    model.save(str(OUTPUT))
    print("saved to", OUTPUT)


if __name__ == "__main__":
    main()
