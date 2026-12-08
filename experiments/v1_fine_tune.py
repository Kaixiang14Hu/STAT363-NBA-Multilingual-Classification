import pandas as pd
import torch
import numpy as np
from pathlib import Path

# 1. Configuration
SEED = 363

torch.manual_seed(SEED)
np.random.seed(SEED)

MODEL_NAME = "FacebookAI/xlm-roberta-base"

LABELS = [
    "Player",
    "Coaching",
    "Roster",
    "Game",
    "Fan_Experience",
    "Other"
]

DATA_DIR = Path(__file__).resolve().parent / "data" / "splits"

# 2. Load datasets
train_df = pd.read_csv(DATA_DIR / "en_train_iteration2.csv")
val_df = pd.read_csv(DATA_DIR / "en_val.csv")

# 3. Extract text
train_texts = train_df["Text"].tolist()
val_texts = val_df["Text"].tolist()

# 4. Convert labels to tensors
train_labels = torch.tensor(
    train_df[LABELS].to_numpy(),
    dtype=torch.float32
)

val_labels = torch.tensor(
    val_df[LABELS].to_numpy(),
    dtype=torch.float32
)

# 5. Inspect datasets
print("\n=== Dataset Information ===")
print("Training samples:", len(train_texts))
print("Validation samples:", len(val_texts))

print("\n=== Label Dimensions ===")
print("Training labels:", train_labels.shape)
print("Validation labels:", val_labels.shape)

print("\n=== Training Label Distribution ===")

for label, count in zip(LABELS, train_labels.sum(dim=0)):
    print(f"{label}: {int(count.item())}")

print("\n=== Sample Observation ===")
print("Text:", train_texts[0])
print("Labels:", train_labels[0])

# 6. Validate datasets
for texts, labels in [
    (train_texts, train_labels),
    (val_texts, val_labels)
]:
    assert len(texts) == len(labels)
    assert labels.shape[1] == 6
    assert ((labels == 0) | (labels == 1)).all()
    assert (labels.sum(dim=1) >= 1).all()

print("\nDataset validation passed.")


# 7. Tokenizer and Dataset
from transformers import AutoTokenizer
from torch.utils.data import Dataset, DataLoader

BATCH_SIZE = 4
MAX_LENGTH = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


class TweetDataset(Dataset):

    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        encoding = tokenizer(
            self.texts[idx],
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": self.labels[idx]
        }


# 8. Construct datasets
train_dataset = TweetDataset(
    train_texts, train_labels
)

val_dataset = TweetDataset(
    val_texts, val_labels
)

# 9. Construct DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# 10. Inspect first batch
batch = next(iter(train_loader))

print("\n=== DataLoader Information ===")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

print("\n=== Batch Dimensions ===")

for key, value in batch.items():
    print(key, value.shape)

assert batch["input_ids"].shape == (4, 128)
assert batch["attention_mask"].shape == (4, 128)
assert batch["labels"].shape == (4, 6)

print("\nDataLoader validation passed.")

# 11. Construct trainable model
import torch.nn as nn
from transformers import AutoModel


class MultiLabelClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            MODEL_NAME
        )

        self.classifier = nn.Linear(
            self.encoder.config.hidden_size,
            len(LABELS)
        )

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        text_features = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(text_features)

        return logits


# 12. Initialize model
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

model = MultiLabelClassifier().to(DEVICE)

# 13. Inspect model parameters
total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\n=== Trainable Model ===")
print("Device:", DEVICE)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# 14. Test batch forward pass
model.eval()

with torch.no_grad():

    logits = model(
        input_ids=batch["input_ids"].to(DEVICE),
        attention_mask=batch["attention_mask"].to(DEVICE)
    )

print("\n=== Batch Forward Pass ===")
print("Logits shape:", logits.shape)

assert logits.shape == (4, 6)
assert torch.isfinite(logits).all()

print("\nModel validation passed.")


# 15. Training hyperparameters
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 3

# 16. Define loss function
criterion = nn.BCEWithLogitsLoss()

# 17. Define optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# 18. Test initial loss
batch_labels = batch["labels"].to(DEVICE)

initial_loss = criterion(logits, batch_labels)

print("\n=== Training Configuration ===")
print("Loss function:", criterion)
print("Optimizer:", type(optimizer).__name__)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)

print("\n=== Initial Loss ===")
print(f"Loss: {initial_loss.item():.6f}")

assert torch.isfinite(initial_loss)
assert initial_loss.item() >= 0

print("\nLoss function validation passed.")


# 19. Single-batch training test
# 19. Reset model and optimizer
import time
import gc

del optimizer
del model
gc.collect()

torch.manual_seed(SEED)
np.random.seed(SEED)

model = MultiLabelClassifier().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# 20. Prepare checkpoint directory
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

best_val_loss = float("inf")
best_epoch = 0
history = []

training_start = time.perf_counter()

print("\n=== Initial Training Started ===", flush=True)

# 21. Training loop
for epoch in range(EPOCHS):

    epoch_start = time.perf_counter()

    model.train()
    total_train_loss = 0.0

    print(f"\n=== Epoch {epoch + 1}/{EPOCHS} ===", flush=True)

    for step, batch in enumerate(train_loader):

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(input_ids, attention_mask)

        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * labels.size(0)

        if (step + 1) % 5 == 0 or step + 1 == len(train_loader):

            print(
                f"Batch {step + 1}/{len(train_loader)} "
                f"| Loss: {loss.item():.6f}",
                flush=True
            )

    train_loss = total_train_loss / len(train_dataset)

    # 22. Validation
    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            logits = model(input_ids, attention_mask)

            loss = criterion(logits, labels)

            total_val_loss += loss.item() * labels.size(0)

    val_loss = total_val_loss / len(val_dataset)

    epoch_time = time.perf_counter() - epoch_start

    history.append({
        "Epoch": epoch + 1,
        "Train_Loss": train_loss,
        "Val_Loss": val_loss,
        "Time_Seconds": epoch_time
    })

    print(f"\nTraining Loss: {train_loss:.6f}")
    print(f"Validation Loss: {val_loss:.6f}")
    print(f"Epoch Time: {epoch_time / 60:.2f} minutes")

    # 23. Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            CHECKPOINT_DIR / "iteration2_best_model.pt"
        )

        print("Best model saved.", flush=True)

    # Save training history
    pd.DataFrame(history).to_csv(
        CHECKPOINT_DIR / "iteration2_training_history.csv",
        index=False
    )

# 24. Training summary
total_time = time.perf_counter() - training_start

print("\n=== Training Completed ===")
print(pd.DataFrame(history).to_string(index=False))
print(f"Best Epoch: {best_epoch}")
print(f"Best Validation Loss: {best_val_loss:.6f}")
print(f"Total Training Time: {total_time / 60:.2f} minutes")
print("Model and training history saved.")