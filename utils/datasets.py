import torch
from torch.utils.data import Dataset, DataLoader
from utils.vocab import encode_sentence

class SentimentDataset(Dataset):
    def __init__(self, sentences, labels, vocab, max_len = 60):
        self.sentences = sentences
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.sentences)
    
    def __getitem__(self, idx):
        sent = self.sentences[idx]
        label = self.labels[idx]
        ids = encode_sentence(sent, self.vocab, self.max_len)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(int(label), dtype=torch.long)