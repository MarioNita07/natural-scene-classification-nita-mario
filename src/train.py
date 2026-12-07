"""Training and validation loops"""

import torch
import os
import time
import pandas as pd
import torch.nn as nn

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

    correct = sum(1 for p, l in zip(all_preds, all_labels) if p == l)
    accuracy = correct / len(all_labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / len(all_labels), accuracy, macro_f1

def fit(model, train_loader, val_loader, config, device, run_dir):
    """Train for several epochs with early stopping on validation macro-F1
    Files written in run_dir (a GDrive folder, so they survive a disconnect): last.pt, best.pt, history.csv"""
    os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best.pt")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],                      # eta (learning rate)
        weight_decay=config["weight_decay"], # lambda (regularization strength)
    )
    # Cosine schedule: the learning rate decreases smoothly towards 0 over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    start_epoch = 1
    best_f1 = 0.0
    epochs_without_improvement = 0
    history = []

    if os.path.exists(last_path):
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint["best_f1"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        history = checkpoint["history"]
        print(f"Resuming from epoch {start_epoch}")

    # A finished run (early-stopped earlier) must not train one more epoch when re-run
    if epochs_without_improvement >= config["patience"]:
        print("Run already finished (early stopping), nothing to train")
        return history

    for epoch in range(start_epoch, config["epochs"] + 1):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, loss_fn, device)
        scheduler.step()
        epoch_time = time.time() - start_time

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "time_s": epoch_time,
        })
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)

        # Keep weights of best epoch
        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_without_improvement += 1

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_f1": best_f1,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
        }
        torch.save(checkpoint, last_path)

        print(f"epoch {epoch:3d} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.3f} F1 {val_f1:.3f} | {epoch_time:.0f}s")

        #  Early stopping
        if epochs_without_improvement >= config["patience"]:
            print(f"Early stopping: no improvement for {config['patience']} epochs")
            break
    return history