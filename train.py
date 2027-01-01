import argparse
import json

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/squad_format_dataset.json")
parser.add_argument("--model", default="google/flan-t5-base")
parser.add_argument("--output", default="model")
parser.add_argument("--epochs", type=float, default=3)
args = parser.parse_args()

model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
tokenizer = AutoTokenizer.from_pretrained(args.model)
rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

with open(args.data) as f:
    records = json.load(f)["data"]
print("Number of note files:", len(records))

# 70/15/15, split by note file so sentences from one note stay together
dataset = Dataset.from_dict({"data": records})
train_test = dataset.train_test_split(test_size=0.3, shuffle=True, seed=42)
test_valid = train_test["test"].train_test_split(test_size=0.5, shuffle=True, seed=42)
split_dataset = DatasetDict({
    "train": train_test["train"],
    "validation": test_valid["train"],
    "test": test_valid["test"],
})


def preprocess_function(examples):
    inputs, answers = [], []
    for article in examples["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                inputs.append(f"question: {qa['question']} context: {paragraph['context']}")
                answers.append(qa["answers"][0]["text"] if qa["answers"] else "")

    model_inputs = tokenizer(inputs, max_length=512, truncation=True)
    model_inputs["labels"] = tokenizer(answers, max_length=512, truncation=True)["input_ids"]
    return model_inputs


tokenized = split_dataset.map(preprocess_function, batched=True, remove_columns=["data"])
print({name: len(split) for name, split in tokenized.items()})


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    # padding is -100, which the tokenizer can't decode
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)

    preds = [p.strip() for p in tokenizer.batch_decode(predictions, skip_special_tokens=True)]
    refs = [r.strip() for r in tokenizer.batch_decode(labels, skip_special_tokens=True)]

    scores = {"exact_match": 0, "f1": 0, "rouge1": 0, "rouge2": 0, "rougeL": 0, "bleu": 0}
    for pred, ref in zip(preds, refs):
        pred_tokens, ref_tokens = set(pred.split()), set(ref.split())
        scores["exact_match"] += pred_tokens == ref_tokens

        common = pred_tokens & ref_tokens
        if common:
            precision = len(common) / len(pred_tokens)
            recall = len(common) / len(ref_tokens)
            scores["f1"] += 2 * precision * recall / (precision + recall)

        for name, score in rouge.score(ref, pred).items():
            scores[name] += score.fmeasure
        scores["bleu"] += sentence_bleu([ref.split()], pred.split())

    return {name: total / len(refs) * 100 for name, total in scores.items()}


training_args = Seq2SeqTrainingArguments(
    output_dir="results",
    eval_strategy="epoch",
    logging_steps=2,
    learning_rate=1e-5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=args.epochs,
    predict_with_generate=True,
    generation_max_length=1024,
    fp16=torch.cuda.is_available(),
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()

print("Test set:")
for name, value in trainer.evaluate(eval_dataset=tokenized["test"]).items():
    print(f"  {name}: {value:.4f}")

model.save_pretrained(args.output)
tokenizer.save_pretrained(args.output)
