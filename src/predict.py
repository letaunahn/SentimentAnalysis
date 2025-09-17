import torch
from models.SentimentModel import SentimentModel
from utils.clean_text import clean_text
from utils.vocab import encode_sentence
import yaml

def load_model_and_vocab(config):
    # Load vocab
    vocab = torch.load(config["inference"]["vocab_path"])
    
    # Load model
    model = SentimentModel(
        vocab_size=len(vocab),
        embedding_dim=config["model"]["embedding_dim"],
        hidden_dim=config["model"]["hidden_dim"],
        output_dim=config["model"]["output_dim"]
    )
    model.load_state_dict(torch.load(config["inference"]["model_path"], map_location=torch.device("cpu")))
    model.eval()
    return model, vocab

def predict(sentence, model, vocab, config):
    ids = encode_sentence(sentence, vocab, 60)
    inputs = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        pred = torch.argmax(probs, dim=1).item()
    return pred, probs[0].tolist()

if __name__ == "__main__":
    # Load config
    config = yaml.safe_load(open("configs/config.yaml"))

    # Load model + vocab
    model, vocab = load_model_and_vocab(config)

    # Test câu mới
    test_sentence = input("Nhập đánh giá của sinh viên: ")
    label, probs = predict(test_sentence, model, vocab, config)
    if label == 0:
        sentiment = "Tiêu cực"
    elif label == 1:
        sentiment = "Trung lập"
    else:
        sentiment = "Tích cực"
    print(f"Đánh giá của sinh viên: {test_sentence}")
    print(f"Nhãn được dự đoán: {sentiment}, Xác suất: {probs[label]}")