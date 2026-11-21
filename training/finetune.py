"""Fine-tune the bge-m3 embedder on the course's question and passage pairs, with LoRA.

    python training/finetune.py
    python training/finetune.py --leave-out AO --output models/bge-m3-no-ao
    python training/finetune.py --hard-negatives --epochs 1 --learning-rate 1e-4

LoRA trains small low-rank matrices beside the frozen attention weights (about 1% of the
parameters), so a 568M-parameter model trains on an 8 GB laptop gpu. The cached loss splits each
batch of 64 pairs into small pieces, so every question still sees 63 other passages as negatives.
With --hard-negatives, each question also sees the wrong passage the base model ranks highest.
With --leave-out, the left-out courses are kept out of training, and a second evaluation scores
questions about them, to tell whether the gain carries to a course the model never saw.
The adapter is merged into the model and saved to models/, which eval/run.py can then use.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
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
PAIRS = ROOT / "eval" / "data" / "pairs.jsonl"
OUTPUT = ROOT / "models" / "bge-m3-courses"


def retrieval_evaluator(pairs: list[dict], name: str) -> InformationRetrievalEvaluator:
    """Each question must find its own page among the pages of all the questions given."""
    queries = {str(i): pair["question"] for i, pair in enumerate(pairs)}
    # several questions can come from one page, which must then count once among the passages
    passages = {pair["chunk_id"]: pair["passage"] for pair in pairs}
    relevant = {str(i): {pair["chunk_id"]} for i, pair in enumerate(pairs)}
    return InformationRetrievalEvaluator(
        queries,
        passages,
        relevant,
        name=name,
        accuracy_at_k=[1, 5],
        show_progress_bar=False,
    )


def hard_negatives(
    model: SentenceTransformer, pairs: list[dict], too_close: float = 0.9
) -> list[str]:
    """For each question, the passage the base model ranks highest after its own, skipping
    passages nearly identical to it (the same slide in another pdf is not a wrong answer)."""
    passages = [pair["passage"] for pair in pairs]
    options = {"batch_size": 32, "normalize_embeddings": True, "show_progress_bar": False}
    passage_vectors = model.encode(passages, **options)
    question_vectors = model.encode([pair["question"] for pair in pairs], **options)
    negatives = []
    for own, scores in enumerate(question_vectors @ passage_vectors.T):
        for other in np.argsort(-scores):
            if other != own and passage_vectors[own] @ passage_vectors[other] < too_close:
                negatives.append(passages[other])
                break
    return negatives


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="BAAI/bge-m3")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--hard-negatives", action="store_true")
    parser.add_argument("--leave-out", nargs="*", default=[], help="Courses to train without.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    leave_out = set(args.leave_out)
    pairs = [json.loads(line) for line in PAIRS.open(encoding="utf-8")]
    kept = [pair for pair in pairs if pair["course"] not in leave_out]
    train = [pair for pair in kept if pair["split"] == "train"]
    validation = [pair for pair in kept if pair["split"] == "validation"]
    left_out = [pair for pair in pairs if pair["course"] in leave_out]
    left_out = random.Random(0).sample(left_out, min(400, len(left_out)))

    model = SentenceTransformer(args.base, model_kwargs={"torch_dtype": "bfloat16"})
    model.max_seq_length = 384
    rows = [{"anchor": p["question"], "positive": p["passage"]} for p in train]
    if args.hard_negatives:
        for row, negative in zip(rows, hard_negatives(model, train), strict=True):
            row["negative"] = negative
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
    evaluators = [retrieval_evaluator(validation, "validation")]
    if left_out:
        evaluators.append(retrieval_evaluator(left_out, "left-out"))

    def scores() -> dict[str, float]:
        return {
            key: round(value, 4)
            for evaluator in evaluators
            for key, value in evaluator(model).items()
            if "accuracy" in key
        }

    print("before:", scores())

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(ROOT / "models" / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=0.1,
        bf16=True,
        # two questions about the same chunk in a batch would count each other's passage as wrong
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="no",
        logging_steps=20,
        report_to="none",
    )
    dataset = Dataset.from_list(rows)
    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=8),
    )
    trainer.train()
    print("after:", scores())

    # folding the adapter into the weights gives a plain model, as fast as the original
    peft_model: PeftModel = transformer.model
    transformer.model = peft_model.merge_and_unload()
    model.save(str(args.output))
    print("saved to", args.output)


if __name__ == "__main__":
    main()
