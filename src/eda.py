import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("data/tweet_emotions.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

# =========================
# BASIC INFO
# =========================

print("\n" + "=" * 60)
print("DATASET INFO")
print("=" * 60)
print(df.info())

# =========================
# MISSING VALUES
# =========================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

# =========================
# DUPLICATES
# =========================

print("\n" + "=" * 60)
print("DUPLICATE ROWS")
print("=" * 60)
print(df.duplicated().sum())

# =========================
# CLASS DISTRIBUTION
# =========================

print("\n" + "=" * 60)
print("EMOTION DISTRIBUTION")
print("=" * 60)
print(df['sentiment'].value_counts())

# =========================
# TEXT LENGTH ANALYSIS
# =========================

df['text_length'] = df['content'].apply(len)

print("\n" + "=" * 60)
print("TEXT LENGTH STATISTICS")
print("=" * 60)
print(df['text_length'].describe())

# =========================
# PLOT: CLASS DISTRIBUTION
# =========================

plt.figure(figsize=(12,6))

sns.countplot(
    data=df,
    x='sentiment',
    order=df['sentiment'].value_counts().index
)

plt.title("Emotion Distribution")
plt.xlabel("Emotion")
plt.ylabel("Count")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("results/emotion_distribution.png")

# =========================
# PLOT: TEXT LENGTH
# =========================

plt.figure(figsize=(10,6))

sns.histplot(df['text_length'], bins=50)

plt.title("Tweet Length Distribution")
plt.xlabel("Tweet Length")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig("results/text_length_distribution.png")

print("\nEDA COMPLETED")