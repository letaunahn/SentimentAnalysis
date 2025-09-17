from collections import Counter
from utils.clean_text import clean_text

def build_vocab(sentences, min_freq = 2):
    counter = Counter()
    for s in sentences:
        counter.update(clean_text(s))
    
    vocab = {"<PAD>": 0, "<UNK>": 1}
    
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    
    return vocab

def encode_sentence(sentence, vocab, max_len = 60):
    tokens = clean_text(sentence)
    ids = [vocab.get(token, vocab["<UNK>"]) for token in tokens]
    
    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    
    return ids