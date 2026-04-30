import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path):
    data = pd.read_excel(path)
    return data

def prepare_labels(data):
    label_mapping = {'Negative': 0, 'Positive': 1}
    data['label'] = data['sentimen'].map(label_mapping)
    return data

def split_data(data, test_size=0.1, random_state=32):
    texts = data['clean_text']
    labels = data['label']

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test