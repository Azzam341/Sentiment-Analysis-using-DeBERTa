import pandas as pd
import re
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("data/tweet_emotions.csv")

print("=" * 60)
print("ORIGINAL DATASET SHAPE")
print("=" * 60)
print(df.shape)

# =========================
# REMOVE EMPTY CLASS
# =========================

df = df[df['sentiment'] != 'empty']

# =========================
# 4-CLASS MAPPING
# =========================

def map_sentiment(label):

    positive = ['fun', 'happiness', 'love', 'relief', 'enthusiasm']
    negative = ['sadness', 'worry', 'hate', 'anger']
    neutral = ['neutral', 'boredom']
    surprise = ['surprise']

    if label in positive:
        return 'positive'
    elif label in negative:
        return 'negative'
    elif label in neutral:
        return 'neutral'
    elif label in surprise:
        return 'surprise'
    else:
        return None

df['sentiment'] = df['sentiment'].apply(map_sentiment)

# remove invalid mappings
df = df.dropna(subset=['sentiment'])

# =========================
# CLEAN TEXT
# =========================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text

df['content'] = df['content'].apply(clean_text)

# remove short + duplicates
df = df[df['content'].str.len() > 3]
df = df.drop_duplicates(subset=['content'])

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# =========================
# LABEL ENCODING
# =========================

label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['sentiment'])

print("\n" + "=" * 60)
print("LABEL MAPPING")
print("=" * 60)

for i, label in enumerate(label_encoder.classes_):
    print(f"{label} --> {i}")

# =========================
# CLASS DISTRIBUTION
# =========================

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

print(df['sentiment'].value_counts())

# =========================
# CLASS WEIGHTS (FIXED FOR 4 CLASSES)
# =========================

class_counts = df['sentiment'].value_counts()

weights = 1.0 / class_counts
weights = weights / weights.sum() * len(class_counts)

class_weights = torch.tensor(weights.values, dtype=torch.float)

print("\nCLASS WEIGHTS")
print("=" * 60)
print(class_weights)

torch.save(class_weights, "models/class_weights.pt")

# =========================
# TEXT STATS
# =========================

df['text_length'] = df['content'].apply(len)

print(df['text_length'].describe())

# =========================
# TRAIN TEST SPLIT
# =========================

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

train_df.to_csv("data/train.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

print("\nFINAL SHAPES")
print("TRAIN:", train_df.shape)
print("TEST :", test_df.shape)