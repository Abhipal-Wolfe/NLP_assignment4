# Ground truth
from datasets import load_dataset
import os

dataset = load_dataset("imdb")
true_labels = dataset["test"]["label"]

base_dir = "/scratch/as20410/NLP_4/hw4/hw4-code/part-1-code"
# Read model predictions
for file in ['out_original.txt','out_transformed.txt','out_augmented_original.txt','out_augmented_transformed.txt']:
    # Load predictions from file (every other line is a prediction)
    print(file)
    file_path = os.path.join(base_dir,file)
    with open(file_path, "r") as f:
        lines = [line.strip() for line in f]
        preds = [int(lines[i]) for i in range(0, len(lines), 2)]  # every even line

    assert len(preds) == len(true_labels), "Predictions and true labels must have same length"

    print(len(preds), len(true_labels))
    # Compute accuracy
    correct = sum(p == t for p, t in zip(preds, true_labels))
    accuracy = correct / len(true_labels)

    print("Accuracy:", accuracy)
    print("=========================")