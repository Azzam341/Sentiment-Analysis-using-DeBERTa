import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =========================
# LOAD MODEL
# =========================

MODEL_PATH = "models/final_deberta_model"

device = torch.device("cpu")   # use GPU if available, but CPU is fine for viva

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.to(device)
model.eval()

# =========================
# LABELS (MUST MATCH TRAINING ORDER)
# =========================

labels = ["negative", "neutral", "positive", "surprise"]  # adjust if needed

# =========================
# PREDICT FUNCTION
# =========================

def predict(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    pred_id = torch.argmax(logits, dim=1).item()

    return labels[pred_id]

# =========================
# TEST LOOP
# =========================

while True:
    text = input("\nEnter text (or type exit): ")

    if text.lower() == "exit":
        break

    print("Prediction:", predict(text))