"""Training and validation loops"""

import torch
from sklearn.metrics import f1_score



def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """Model training for one pass over the training data.
    Returns the average training loss and accuracy for this epoch."""

    model.train()
    total_loss = 0.0
    correct = 0
    count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()               # clear gradients of previous batch
        outputs = model(images)             # y_hat: (B, 6) one score per class
        loss = loss_fn(outputs, labels)     # L (cross-entropy loss)
        loss.backward()                     # compute the gradients
        optimizer.step()                    # update weights

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        count += labels.size(0)

    return total_loss / count, correct / count

def evaluate(model, loader, loss_fn, device):
    """Evaluate the model on a loader; returns loss, accuracy and macro-F1."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            total_loss += loss_fn(outputs, labels).item() * labels.size(0)
            all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    correct = sum(1 for p, 1 in zip(all_preds, all_labels) if p == 1)
    accuracy = correct / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / len(all_labels), accuracy, macro_f1