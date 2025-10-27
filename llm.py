import os, sys, math, random
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer

from data import bookcorpus

# 30M params
SAVE_DIR = "./model"
SEQ_LEN = 512
BATCH_SIZE = 6
D_MODEL = 512
N_HEADS = 16
N_LAYERS = 8
EPOCHS = 3
LR = 2e-4
DROPOUT = 0.1

# CHAT STUFF
MODEL_FILENAME = "finetuned_dailydialog.pt"
TOP_K = 20
TEMP = 0.8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(SAVE_DIR, exist_ok=True)

pretrain = len(sys.argv) > 1 and sys.argv[1] == "-t1"
finetune = len(sys.argv) > 1 and sys.argv[1] == "-t2"

# LOAD FOR TRAINING
if pretrain or finetune:
    tokenizer_path = os.path.join(SAVE_DIR, "tokenizer")
    os.makedirs(tokenizer_path, exist_ok=True)

    if pretrain:
        bookcorpus_data = bookcorpus.read_bookcorpus_processed('./data/bookcorpus/bookcorpus.csv')
        conversations = bookcorpus_data
        print("pretraining on books")
    elif finetune:
        dailydialog_data = dailydialog.load_dailydialog_data()
        conversations = dailydialog_data
        print("fine-tuning on dialogs")
    else:
        dailydialog_data = dailydialog.load_dailydialog_data()
        bookcorpus_data = bookcorpus.read_bookcorpus_processed('./data/bookcorpus/bookcorpus.csv')
        conversations = bookcorpus_data + dailydialog_data

    if not conversations:
        print("no conversations found.")

    text = "".join(conversations)
    print(f"Total training data: {len(conversations)} conversations")

    # TOKENIZER
    if not os.path.exists(os.path.join(tokenizer_path, "vocab.json")):
        temp_file = os.path.join(SAVE_DIR, "temp.txt")
        with open(temp_file, "w") as f:
            f.write(text)

        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train(
            files=[temp_file],
            vocab_size=32000,
            special_tokens=["<pad>", "<eos>", "<unk>"]
        )
        tokenizer.save_model(tokenizer_path)
        os.remove(temp_file)
    else:
        tokenizer = ByteLevelBPETokenizer(
            os.path.join(tokenizer_path, "vocab.json"),
            os.path.join(tokenizer_path, "merges.txt")
        )

    vocab_size = tokenizer.get_vocab_size()
    tokens = []
    for line in conversations:
        tokens.extend(tokenizer.encode(line).ids + [tokenizer.token_to_id("<eos>")])
    print(f"Total tokens: {len(tokens):,}")
    dataset = [tokens[i:i+SEQ_LEN] for i in range(0, len(tokens)-SEQ_LEN, SEQ_LEN//2)]

# MODEL ARCHITECTURE
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        att = att.masked_fill(mask == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.out(out)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.mlp(self.ln2(x)))
        return x

class ChatBot(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, seq_len, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.dropout(self.tok_emb(x) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

def create_batches(data, batch_size):
    batches = []
    for i in range(0, len(data), batch_size):
        batch_data = data[i:i + batch_size]
        if len(batch_data) < batch_size and i + batch_size < len(data):
            continue
        max_len = max(len(seq) for seq in batch_data)
        padded_batch = []
        for seq in batch_data:
            if len(seq) < max_len:
                seq = seq + [0] * (max_len - len(seq))
            padded_batch.append(seq[:SEQ_LEN])
        batches.append(torch.tensor(padded_batch, device=device))
    return batches

# TRAINING
if pretrain or finetune:
    model = ChatBot(vocab_size, D_MODEL, N_HEADS, N_LAYERS, SEQ_LEN, DROPOUT).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Split dataset
    random.shuffle(dataset)
    train_size = int(0.85 * len(dataset))
    train_data = dataset[:train_size]
    val_data = dataset[train_size:]
    print(f"Training: {len(train_data)} samples, Validation: {len(val_data)} samples")

    # --------- LOAD PRETRAINED WEIGHTS FOR FINETUNE ---------
    if finetune:
        pretrained_path = os.path.join(SAVE_DIR, "pretrained_bookcorpus.pt")
        if os.path.exists(pretrained_path):
            model.load_state_dict(torch.load(pretrained_path, map_location=device))
            print("Loaded pretrained weights from BookCorpus.")
        else:
            print("Pretrained checkpoint not found! Run pretraining first.")
            sys.exit(1)

    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_batches = create_batches(train_data, BATCH_SIZE)
        total_loss = 0
        for batch in tqdm(train_batches, desc=f"Epoch {epoch+1} Training"):
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                y.reshape(-1),
                ignore_index=0,
                label_smoothing=0.1
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        val_batches = create_batches(val_data, BATCH_SIZE)
        val_loss = 0
        with torch.no_grad():
            for batch in val_batches:
                x, y = batch[:, :-1], batch[:, 1:]
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, vocab_size),
                    y.reshape(-1),
                    ignore_index=0
                )
                val_loss += loss.item()

        avg_train_loss = total_loss / len(train_batches)
        avg_val_loss = val_loss / len(val_batches) if val_batches else 0
        print(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            if pretrain:
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, "pretrained_bookcorpus.pt"))
            elif finetune:
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, "finetuned_dailydialog.pt"))
            else:
                torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pt"))

        scheduler.step()
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"model_{epoch+1}.pt"))

# LOAD MODEL
else:
    tokenizer_path = os.path.join(SAVE_DIR, "tokenizer")
    tokenizer = ByteLevelBPETokenizer(
        os.path.join(tokenizer_path, "vocab.json"),
        os.path.join(tokenizer_path, "merges.txt")
    )
    vocab_size = tokenizer.get_vocab_size()

    model = ChatBot(vocab_size, D_MODEL, N_HEADS, N_LAYERS, SEQ_LEN, DROPOUT).to(device)

    # Load best model
    best_model_path = os.path.join(SAVE_DIR, MODEL_FILENAME)
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        print(f"Loaded {MODEL_FILENAME}")
    else:
        checkpoints = [f for f in os.listdir(SAVE_DIR) if f.startswith("model_") and f.endswith(".pt")]
        if not checkpoints:
            print("No model checkpoints found! Train the model first with -t flag.")
            sys.exit(1)
        latest = max(checkpoints, key=lambda x: int(x.replace("model_", "").replace(".pt", "")))
        model.load_state_dict(torch.load(os.path.join(SAVE_DIR, latest), map_location=device))
        print(f"Loaded {latest}")

# chat history
# not browsing history lol
conversation_history = []

@torch.no_grad()
def chat_response(user_input, max_tokens=80):
    model.eval()
    global conversation_history
    conversation_history.append(f"User: {user_input}")

    if len(conversation_history) > 6:
        conversation_history = conversation_history[-6:]

    context = (
        "Conversation between a helpful robot and a human.\n"
        + "\n".join(conversation_history)
        + "\nBot:"
    )

    tokens = tokenizer.encode(context).ids
    if len(tokens) > SEQ_LEN - max_tokens:
        tokens = tokens[-(SEQ_LEN - max_tokens):]

    input_ids = torch.tensor([tokens], device=device)

    for _ in range(max_tokens):
        if input_ids.shape[1] >= SEQ_LEN:
            break
        logits = model(input_ids)[0, -1, :]
        probs, indices = torch.topk(F.softmax(logits / TEMP, dim=-1), TOP_K)
        next_token = indices[torch.multinomial(probs, 1)]
        input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
        decoded = tokenizer.decode(input_ids[0].tolist())
        if "\nUser:" in decoded[len(context):] or "\nBot:" in decoded[len(context):]:
            break

    full_text = tokenizer.decode(input_ids[0].tolist())
    response = full_text.split("Bot:")[-1].strip().split("\n")[0]
    conversation_history.append(f"Bot: {response}")
    return response

# CHAT
if not pretrain and not finetune:
    print("tGPT loaded")
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ['quit', 'exit']:
                break
            response = chat_response(user_input)
            print(f"Bot: {response}")
        except KeyboardInterrupt:
            break
