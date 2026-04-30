from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import os

def evaluate_model(model, X_test, y_test, title="Model"):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Akurasi {title}: {acc}")

    print(f"\nClassification Report ({title}):")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title(f'Confusion Matrix - {title}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    os.makedirs("outputs", exist_ok=True)
    save_path = os.path.join("outputs", f"confusion_matrix_{title}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return y_pred