import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def train_and_save_model():
    df = pd.read_csv("products.csv")
    df = df[["Product Title", " Category Label"]].dropna()
    
    X_train, X_test, y_train, y_test = train_test_split(
        df["Product Title"], df[" Category Label"], test_size=0.2, random_state=42
    )
    
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    
    model = LogisticRegression(max_iter=300)
    model.fit(X_train_vec, y_train)
    
    with open("final_model.pkl", "wb") as f:
        pickle.dump((vectorizer, model), f)
        
    print("Model je istreniran i sačuvan u final_model.pkl")
    
if __name__ == "__main__":
    train_and_save_model()