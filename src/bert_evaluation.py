import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

def evaluate(model, dataloader, device, title="IndoBERT"):
    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for batch in dataloader:
            b_input_ids, b_attn_mask, b_labels = [t.to(device) for t in batch]
            logits = model(b_input_ids, b_attn_mask)

            batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
            batch_labels = b_labels.cpu().numpy()

            preds.extend(batch_preds)
            labels.extend(batch_labels)

    acc = accuracy_score(labels, preds)
    print(f"Akurasi {title}: {acc}")

    print(f"\nClassification Report ({title}):")
    print(classification_report(labels, preds, target_names=['Negative', 'Positive']))

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative','Positive'],
                yticklabels=['Negative','Positive'])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {title}")

    os.makedirs("outputs", exist_ok=True)
    save_path = os.path.join("outputs", f"confusion_matrix_{title}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return preds, labels

def predict_all(model, texts, tokenizer, max_len, device, batch_size):
    model.eval()

    from src.bert_preprocessing import encode_texts
    input_ids, attention_masks = encode_texts(texts, tokenizer, max_len)

    dataset = torch.utils.data.TensorDataset(input_ids, attention_masks)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)

    preds = []

    with torch.no_grad():
        for batch in loader:
            b_input_ids, b_attn_mask = [t.to(device) for t in batch]
            logits = model(b_input_ids, b_attn_mask)
            batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
            preds.extend(batch_preds)

    return preds