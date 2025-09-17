from utils.read_data import read_data
from utils.datasets import SentimentDataset
from utils.vocab import build_vocab
from torch.utils.data import DataLoader
import yaml
import os
from models.SentimentModel import SentimentModel
import torch.nn as nn
import torch

def train():
    config = yaml.safe_load(open("./configs/config.yaml"))
    train_path = config["load_data"]["train_path"]
    test_path = config["load_data"]["test_path"]

    train_sents, train_labels = read_data(os.path.join(train_path, "sents.txt"), os.path.join(train_path, "sentiments.txt"))
    test_sents, test_labels = read_data(os.path.join(test_path, "sents.txt"), os.path.join(test_path, "sentiments.txt"))

    vocab = build_vocab(train_sents)

    train_dataset = SentimentDataset(train_sents, train_labels, vocab)
    test_dataset = SentimentDataset(test_sents, test_labels, vocab)

    train_loader = DataLoader(train_dataset, batch_size= config["training"]["batch_size"], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config["training"]["batch_size"])
    
    model = SentimentModel(len(vocab), config["model"]["embedding_dim"], config["model"]["hidden_dim"], config["model"]["output_dim"])

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    # ==== Training loop ====
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    for epoch in range(config["training"]["epochs"]):
        model.train()
        total_loss, total_correct = 0, 0
    
        for sents, labels in train_loader:
            sents, labels = sents.to(device), labels.to(device)
        
            optimizer.zero_grad()
            outputs = model(sents)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()

        acc = total_correct / len(train_dataset)
        print(f"Epoch {epoch+1}/{config['training']['epochs']}, Loss: {total_loss:.4f}, Train Acc: {acc:.4f}")

    # ==== Evaluation ====
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for sents, labels in test_loader:
            sents, labels = sents.to(device), labels.to(device)
            outputs = model(sents)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print(f"Test Accuracy: {correct/total:.4f}")
    
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/sentiment_model.pt")
    torch.save(vocab, "checkpoints/vocab.pt")
