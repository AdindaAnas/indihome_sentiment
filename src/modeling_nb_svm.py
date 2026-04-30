from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

def train_naive_bayes(X_train, y_train):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model

def train_svm(X_train, y_train, class_weight=None):
    model = SVC(class_weight=class_weight)
    model.fit(X_train, y_train)
    return model