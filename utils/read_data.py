import re

def read_data(sents_path, label_path):
    with open(sents_path, "r", encoding="utf-8") as f:
        sentences = [line.strip() for line in f]
    
    with open(label_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f]
        
    return sentences, labels

