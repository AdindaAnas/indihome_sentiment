from sklearn.feature_extraction.text import TfidfVectorizer

def tfidf_vectorize(X_train, X_test):
    tfidf = TfidfVectorizer()

    X_train_tfidf = tfidf.fit_transform(X_train).toarray()
    X_test_tfidf = tfidf.transform(X_test).toarray()

    return tfidf, X_train_tfidf, X_test_tfidf