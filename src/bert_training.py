import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
import torch.nn as nn
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

def train_model(model, dataloader, device, lr, epochs, labels=None, use_class_weights=False):
    optimizer = AdamW(model.parameters(), lr=lr, eps=1e-8)
    total_steps = len(dataloader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

    if use_class_weights and labels is not None:
        labels_np = labels.cpu().numpy()

        unique_labels = np.unique(labels_np)
        print("Unique labels:", unique_labels)

        if len(unique_labels) < 2:
            print("WARNING: hanya 1 class di training → class weight dimatikan")
            loss_fn = nn.CrossEntropyLoss()
        else:
            weights = compute_class_weight(
                class_weight='balanced',
                # classes=np.array([0, 1])
                classes=np.unique(labels_np), 
                y=labels_np
            )

            weights = torch.tensor(weights, dtype=torch.float).to(device)
            print("Class weights:", weights)

            loss_fn = nn.CrossEntropyLoss(weight=weights)
    else:
        loss_fn = nn.CrossEntropyLoss()

    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in dataloader:
            b_input_ids, b_attn_mask, b_labels = [t.to(device) for t in batch]

            model.zero_grad()
            logits = model(b_input_ids, b_attn_mask)
            loss = loss_fn(logits, b_labels)

            total_loss += loss.item()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    return model