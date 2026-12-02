"""Fine-tune the bge-reranker-v2-m3 cross-encoder on the course's question and passage pairs,
with LoRA.

    python training/finetune_reranker.py
    python training/finetune_reranker.py --leave-out AO --output models/reranker-no-ao

The reranker makes the final call on which pages the answer sees, so it learns from the pages it
could mistake for the right one: for each question, the course pages bge-m3 ranks highest that
aren't the page the question was written from. Pages nearly identical to it (the same slide in
another pdf), or that bge-m3 finds closer to the question than its own page, are skipped: they
probably answer the question too, and would teach it the wrong lesson.

With --leave-out, the left-out courses' pages are used neither as answers nor as wrong answers,
and a second evaluation scores the left-out course, searched among every page.

Pairs go through 4 at a time, with gradients summed over 4 batches: 16 pairs of 512 tokens at
once overflow an 8 GB gpu, which windows then spills into system memory, 4 times slower.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sentence_transformers.cross_encoder import (
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from schoolwork_rag.retrieval.embeddings import Embedder  # noqa: E402
from schoolwork_rag.retrieval.hybrid import HybridIndex  # noqa: E402

INDEX = ROOT / "eval" / "data" / "indexes" / "v2"
PAIRS = ROOT / "eval" / "data" / "pairs.jsonl"
OUTPUT = ROOT / "models" / "reranker-courses"


class NegativeMiner:
    """Wrong pages for a question, hardest first, from the base embedder's ranking."""

    def __init__(self, embedder_name: str, near_duplicate: float = 0.9) -> None:
        self.index = HybridIndex.load(INDEX, embed_query=lambda _: [])
        vectors = self.index.vectors()
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        self.position = {chunk.id: i for i, chunk in enumerate(self.index.chunks)}
        self.embedder = Embedder(embedder_name)
        self.near_duplicate = near_duplicate

    def mine(self, pairs: list[dict], count: int, skip_courses: set[str]) -> list[list[str]]:
        chunks = self.index.chunks
        allowed = np.array([chunk.metadata["course"] not in skip_courses for chunk in chunks])
        questions = np.asarray(self.embedder.embed_texts([pair["question"] for pair in pairs]))
        negatives = []
        for pair, question in zip(pairs, questions, strict=True):
            own = self.position[pair["chunk_id"]]
            scores = self.vectors @ question
            found: list[str] = []
            for other in np.argsort(-scores)[:100]:
                if (
                    other == own
                    or not allowed[other]
                    or scores[other] >= scores[own]
                    or self.vectors[other] @ self.vectors[own] >= self.near_duplicate
                ):
                    continue
                found.append(chunks[other].searchable())
                if len(found) == count:
                    break
            negatives.append(found)
        return negatives


def reranking_evaluator(
    pairs: list[dict], negatives: list[list[str]], name: str
) -> CrossEncoderRerankingEvaluator:
    """Each question's own page must come first among it and its hardest wrong pages."""
    samples = [
        {"query": pair["question"], "positive": [pair["passage"]], "negative": wrong}
        for pair, wrong in zip(pairs, negatives, strict=True)
    ]
    return CrossEncoderRerankingEvaluator(samples, at_k=10, name=name, write_csv=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--embedder", default="BAAI/bge-m3", help="Ranks the wrong pages.")
    parser.add_argument("--leave-out", nargs="*", default=[], help="Courses to train without.")
    parser.add_argument("--negatives", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4, help="Batches per update.")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    leave_out = set(args.leave_out)
    pairs = [json.loads(line) for line in PAIRS.open(encoding="utf-8")]
    kept = [pair for pair in pairs if pair["course"] not in leave_out]
    train = [pair for pair in kept if pair["split"] == "train"]
    validation = [pair for pair in kept if pair["split"] == "validation"]
    left_out = [pair for pair in pairs if pair["course"] in leave_out]
    left_out = random.Random(0).sample(left_out, min(400, len(left_out)))

    miner = NegativeMiner(args.embedder)
    train_negatives = miner.mine(train, args.negatives, skip_courses=leave_out)
    evaluators = [
        reranking_evaluator(validation, miner.mine(validation, 10, leave_out), "validation")
    ]
    if left_out:
        # the left-out course is searched like a new course would be: among every page
        evaluators.append(
            reranking_evaluator(left_out, miner.mine(left_out, 10, set()), "left-out")
        )
    # the embedder was only needed to rank wrong pages; its gpu memory goes to training
    del miner
    torch.cuda.empty_cache()

    rows = []
    for pair, wrong in zip(train, train_negatives, strict=True):
        rows.append({"query": pair["question"], "passage": pair["passage"], "label": 1.0})
        rows += [{"query": pair["question"], "passage": text, "label": 0.0} for text in wrong]
    print(f"{len(train)} questions, {len(rows)} training rows")

    model = CrossEncoder(args.base, max_length=512, model_kwargs={"torch_dtype": torch.bfloat16})

    def scores() -> dict[str, float]:
        return {
            key: round(value, 4)
            for evaluator in evaluators
            for key, value in evaluator(model).items()
            if key.endswith("mrr@10")
        }

    print("before:", scores())
    transformer = model[0]
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.1,
        # the encoder's layers only: the classification head on top is trained in full
        target_modules=r".*encoder\.layer\.\d+\..*(query|key|value|dense)",
    )
    transformer.model = get_peft_model(transformer.model, lora)
    transformer.model.print_trainable_parameters()

    training_args = CrossEncoderTrainingArguments(
        output_dir=str(ROOT / "models" / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=0.1,
        bf16=True,
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(rows),
        # one right page for every args.negatives wrong ones, so right pages weigh as much
        loss=BinaryCrossEntropyLoss(
            model, pos_weight=torch.tensor(float(args.negatives), device=model.device)
        ),
    )
    trainer.train()
    print("after:", scores())

    peft_model: PeftModel = transformer.model
    transformer.model = peft_model.merge_and_unload()
    model.save_pretrained(str(args.output))
    print("saved to", args.output)


if __name__ == "__main__":
    main()
