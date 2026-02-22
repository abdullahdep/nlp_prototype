from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def train_logistic(text, labels):
    """Train Logistic Regression model"""
    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    return model, X_test, y_test, vectorizer


def train_naive_bayes(text, labels):
    """Train Naive Bayes model"""
    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train, y_train)

    return model, X_test, y_test, vectorizer


def train_svm(text, labels):
    """Train Support Vector Machine model"""
    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    model = SVC(kernel='rbf', probability=True)
    model.fit(X_train, y_train)

    return model, X_test, y_test, vectorizer


def train_random_forest(text, labels):
    """Train Random Forest model"""
    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    return model, X_test, y_test, vectorizer


def train_knn(text, labels):
    """Train K-Nearest Neighbors model"""
    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)

    return model, X_test, y_test, vectorizer


def train_xgboost(text, labels):
    """Train XGBoost model"""
    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    # Convert to dense array for XGBoost
    X_train_dense = X_train.toarray()
    X_test_dense = X_test.toarray()

    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train_dense, y_train)

    return model, X_test_dense, y_test, vectorizer


def train_lightgbm(text, labels):
    """Train LightGBM model"""
    X_train, X_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    # Convert to dense array for LightGBM
    X_train_dense = X_train.toarray()
    X_test_dense = X_test.toarray()

    model = LGBMClassifier(random_state=42, verbose=-1)
    model.fit(X_train_dense, y_train)

    return model, X_test_dense, y_test, vectorizer


TRADITIONAL_MODELS = {
    'Logistic Regression': train_logistic,
    'Naive Bayes': train_naive_bayes,
    'Support Vector Machine': train_svm,
    'Random Forest': train_random_forest,
    'K-Nearest Neighbors': train_knn,
    'XGBoost': train_xgboost,
    'LightGBM': train_lightgbm
}