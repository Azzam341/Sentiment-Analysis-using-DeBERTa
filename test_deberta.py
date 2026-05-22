from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="microsoft/deberta-v3-base"
)

result = classifier("I am very excited about this project!")

print(result)