import pandas as pd
import numpy as np
import torch
import random
import joblib

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# SEED
# =====================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

print("=" * 60)
print("TRAIN SHAPE:", train_df.shape)
print("TEST SHAPE :", test_df.shape)

# =====================================================
# LABELS
# =====================================================

num_labels = len(train_df['label'].unique())
print("\nNUM LABELS:", num_labels)

# rename for HF compatibility
train_df = train_df.rename(columns={"label": "labels"})
test_df = test_df.rename(columns={"label": "labels"})

# =====================================================
# TOKENIZER
# =====================================================

MODEL_NAME = "microsoft/deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

MAX_LEN = 128

def tokenize(batch):
    return tokenizer(
        batch["content"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN
    )

train_dataset = Dataset.from_pandas(train_df[['content', 'labels']])
test_dataset = Dataset.from_pandas(test_df[['content', 'labels']])

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
test_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# =====================================================
# CLASS WEIGHTS (IMPORTANT FIX)
# =====================================================

class_weights = torch.load("models/class_weights.pt").to(device)

print("\nCLASS WEIGHTS:")
print(class_weights)

# =====================================================
# MODEL
# =====================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels
).to(device)

# =====================================================
# FIXED TRAINER
# =====================================================

class WeightedTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):

        labels = inputs["labels"].to(device)

        outputs = model(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device)
        )

        logits = outputs.logits

        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss

# =====================================================
# METRICS
# =====================================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )

    acc = accuracy_score(labels, preds)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# =====================================================
# TRAINING ARGS
# =====================================================

training_args = TrainingArguments(
    output_dir="models/deberta_results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=100,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=SEED
)

# =====================================================
# TRAINER
# =====================================================

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# =====================================================
# TRAIN
# =====================================================

print("\nSTARTING TRAINING")
trainer.train()

# =====================================================
# EVAL
# =====================================================

results = trainer.evaluate()
print(results)

# =====================================================
# REPORT
# =====================================================

preds = trainer.predict(test_dataset)
y_pred = np.argmax(preds.predictions, axis=1)
y_true = preds.label_ids

print(classification_report(y_true, y_pred))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.savefig("results/cm.png")

# =====================================================
# SAVE MODEL
# =====================================================

trainer.save_model("models/final_deberta_model")
tokenizer.save_pretrained("models/final_deberta_model")

print("MODEL SAVED")
