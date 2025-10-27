import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from .train import GPTA, D_MODEL, N_HEADS, N_LAYERS, SEQ_LEN, DROPOUT, SAVE_DIR 

# ----------------------------
# Device
# ----------------------------
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
print(f"[BOT] Using device: {device}")

# ----------------------------
# Load tokenizer
# ----------------------------
tokenizer_path = os.path.join(SAVE_DIR, "tokenizer")
tokenizer = ByteLevelBPETokenizer(
    os.path.join(tokenizer_path, "vocab.json"),
    os.path.join(tokenizer_path, "merges.txt")
)
vocab_size = tokenizer.get_vocab_size()
EOS_ID = tokenizer.token_to_id("<eos>")

def encode_text(text):
    return tokenizer.encode(text).ids + [EOS_ID]

def decode_tokens(tokens):
    return tokenizer.decode(tokens)

# ----------------------------
# Load latest model checkpoint
# ----------------------------
ckpts = [f for f in os.listdir(SAVE_DIR) if f.endswith(".pt")]
if ckpts:
    ckpts.sort(key=lambda f: os.path.getmtime(os.path.join(SAVE_DIR, f)), reverse=True)
    ckpt_path = os.path.join(SAVE_DIR, ckpts[0])
else:
    ckpt_path = os.path.join(SAVE_DIR, "gpt-a-final.pt")

model = GPTA(vocab_size, D_MODEL, N_HEADS, N_LAYERS, SEQ_LEN, DROPOUT).to(device)
model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
model.eval()
print(f"[BOT] Loaded model from {ckpt_path}")

# ----------------------------
# Generation function
# ----------------------------
def generate_reply(history_tokens, max_new_tokens=100, temperature=0.8, top_k=50):
    """
    Generates a reply continuation from the model.
    Uses top-k sampling for diversity and stops at <eos>.
    """
    x = torch.tensor([history_tokens[-SEQ_LEN:]], device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(x)
            logits = logits[0, -1, :] / temperature

            # top-k filtering
            if top_k is not None:
                topk = torch.topk(logits, k=top_k)
                mask = torch.full_like(logits, float('-inf'))
                mask[topk.indices] = topk.values
                logits = mask

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()

            # append new token
            x = torch.cat([x, torch.tensor([[next_token]], device=device)], dim=1)

            if next_token == EOS_ID:
                break

    return x[0].tolist()[len(history_tokens):]

# ----------------------------
# Chat loop
# ----------------------------
print("[BOT] Hello! Type 'quit' to exit.")

history_tokens = []

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ["quit", "exit"]:
        print("[BOT] Goodbye!")
        break

    # Structure the conversation with clear roles
    history_tokens += encode_text(f"User: {user_input}\nAI:")

    # Generate response
    reply_tokens = generate_reply(history_tokens)
    reply_text = decode_tokens(reply_tokens).strip()

    print(f"AI: {reply_text}")

    # Update history with the model’s response
    history_tokens += reply_tokens + [EOS_ID]

    # Truncate history if too long
    if len(history_tokens) > SEQ_LEN:
        history_tokens = history_tokens[-SEQ_LEN:]
