import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib.pyplot as plt
#import seaborn as sns
import os

# Configuration
DATA_PATH = r"E:\kaggle\quora_question_pairs\quora-question-pairs\train.csv\train.csv"
MAX_FEATURES = 3000
BATCH_SIZE = 256
EPOCHS = 15
LEARNING_RATE = 0.0005
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_and_preprocess():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    
    # Handle missing values
    df['question1'] = df['question1'].fillna("")
    df['question2'] = df['question2'].fillna("")
    
    # TF-IDF Vectorization
    print(f"Fitting TF-IDF with {MAX_FEATURES} features...")
    tfidf = TfidfVectorizer(max_features=MAX_FEATURES, stop_words='english')
    
    # Combine all questions to build vocabulary
    all_questions = pd.concat([df['question1'], df['question2']])
    tfidf.fit(all_questions)
    
    # Transform both question columns
    q1_tfidf = tfidf.transform(df['question1']).toarray()
    q2_tfidf = tfidf.transform(df['question2']).toarray()
    labels = df['is_duplicate'].values
    
    return train_test_split(q1_tfidf, q2_tfidf, labels, test_size=0.2, random_state=42)

class SiameseNetwork(nn.Module):
    def __init__(self, input_dim):
        super(SiameseNetwork, self).__init__()
        # Shared branch for both inputs
        self.branch = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        # Final classification layers
        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, q1, q2):
        out1 = self.branch(q1)
        out2 = self.branch(q2)
        
        # Capture both distance and similarity
        diff = torch.abs(out1 - out2)
        prod = out1 * out2
        
        # Combine them (note: this would require updating self.classifier input_dim to 256 * 2)
        combined = torch.cat((diff, prod), dim=1)
        return self.classifier(combined)


def evaluate(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for q1, q2, labels in loader:
            q1, q2 = q1.to(DEVICE), q2.to(DEVICE)
            outputs = model(q1, q2).squeeze()
            preds = (outputs > 0.5).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, cm

def plot_history(train_losses, val_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    # Prepare Data
    q1_train, q1_test, q2_train, q2_test, y_train, y_test = load_and_preprocess()
    
    train_ds = TensorDataset(torch.FloatTensor(q1_train), torch.FloatTensor(q2_train), torch.FloatTensor(y_train))
    test_ds = TensorDataset(torch.FloatTensor(q1_test), torch.FloatTensor(q2_test), torch.FloatTensor(y_test))
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # Initialize Model
    model = SiameseNetwork(MAX_FEATURES).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Initial metrics (Before training)
    print("\n--- Evaluating Randomly Initialized Model ---")
    pre_acc, pre_cm = evaluate(model, test_loader)
    print(f"Initial Accuracy: {pre_acc:.4f}")
    print("Initial Confusion Matrix:")
    print(pre_cm)

    # Training Loop
    train_losses = []
    val_losses = []

    print("\nStarting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        for q1, q2, labels in train_loader:
            q1, q2, labels = q1.to(DEVICE), q2.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(q1, q2).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Simple validation loss check
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for q1, q2, labels in test_loader:
                q1, q2, labels = q1.to(DEVICE), q2.to(DEVICE), labels.to(DEVICE)
                outputs = model(q1, q2).squeeze()
                val_loss = criterion(outputs, labels)
                total_val_loss += val_loss.item()
        
        avg_val_loss = total_val_loss / len(test_loader)
        val_losses.append(avg_val_loss)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # Final metrics (After training)
    print("\n--- Evaluating Trained Model ---")
    post_acc, post_cm = evaluate(model, test_loader)
    print(f"Final Accuracy: {post_acc:.4f}")
    print("Final Confusion Matrix:")
    print(post_cm)

    # Plot results
    plot_history(train_losses, val_losses)
