import os
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from tqdm import tqdm
from data import BookCorpusSession, WikipediaSession

# ----------------------------
# Config
# ----------------------------
SAVE_DIR = "./model"

SEQ_LEN = 512
BATCH_SIZE = 4
ACCUM_STEPS = 8
D_MODEL = 768
N_HEADS = 12
N_LAYERS = 12
DROPOUT = 0.1
LR = 2e-4
EPOCHS = 1
CLIP_GRAD = 1.0
WARMUP_STEPS = 1000
TOTAL_STEPS = 10000

def tokenize_article(article):
    return tokenizer.encode(article).ids + [tokenizer.token_to_id("<eos>")]

# ----------------------------
# Model
# ----------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3*d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        B,T,D = x.shape
        q,k,v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B,T,self.n_heads,self.d_head).transpose(1,2)
        k = k.view(B,T,self.n_heads,self.d_head).transpose(1,2)
        v = v.view(B,T,self.n_heads,self.d_head).transpose(1,2)
        att = (q @ k.transpose(-2,-1)) / math.sqrt(self.d_head)
        mask = torch.tril(torch.ones(T,T,device=x.device))
        att = att.masked_fill(mask==0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        out = (att @ v).transpose(1,2).contiguous().view(B,T,D)
        return self.out(out)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4*d_model, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class GPTA(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, seq_len, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
    
    def forward(self, x):
        B,T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.tok_emb(x) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

def lr_lambda(step):
    if step < WARMUP_STEPS:
        return step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
    return 0.5 * (1.0 + math.cos(math.pi * progress))

# ----------------------------
# Resume from last checkpoint
# ----------------------------
def find_latest_checkpoint():
    ckpts = [f for f in os.listdir(SAVE_DIR) if f.endswith(".pt")]
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: os.path.getmtime(os.path.join(SAVE_DIR, x)), reverse=True)
    return os.path.join(SAVE_DIR, ckpts[0])

# ----------------------------
# Stream batches
# ----------------------------
def stream_batches(session, batch_size=BATCH_SIZE):
    buffer = []
    while True:
        try:
            article = session.next()
        except StopIteration:
            break
        tokens = tokenize_article(article)
        buffer.extend(tokens)
        while len(buffer) >= batch_size * SEQ_LEN:
            batch_tokens = [buffer[i*SEQ_LEN:(i+1)*SEQ_LEN] for i in range(batch_size)]
            buffer = buffer[(SEQ_LEN*batch_size)//2:]
            yield torch.tensor(batch_tokens, device=device)

# ----------------------------
# Training loop
# ----------------------------
def train_stream(session, desc):
    gen = stream_batches(session)
    bar = tqdm(unit="seq", desc=desc)
    optimizer.zero_grad()

    for step, batch in enumerate(gen, 1):
        try:
            x, y = batch[:, :-1], batch[:, 1:]
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=0)
            loss = loss / ACCUM_STEPS

            loss.backward()

            if step % ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

            if device.type == "mps":
                torch.mps.synchronize()

            bar.set_postfix(loss=f"{(loss.item()*ACCUM_STEPS):.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
            bar.update(1)

        except KeyboardInterrupt:
            raise  # bubble up to main handler


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    os.makedirs(SAVE_DIR, exist_ok=True)
    # ----------------------------
    # Device
    # ----------------------------
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"[TRAIN] Using device: {device}")

    # ----------------------------
    # Data sessions
    # ----------------------------
    session = BookCorpusSession()
    wiki_session = WikipediaSession()

    # ----------------------------
    # Tokenizer
    # ----------------------------
    tokenizer_path = os.path.join(SAVE_DIR, "tokenizer")
    os.makedirs(tokenizer_path, exist_ok=True)

    if not os.path.exists(os.path.join(tokenizer_path, "vocab.json")):
        tokenizer = ByteLevelBPETokenizer()
        temp_texts = [session.next(), session.next(), wiki_session.next(), wiki_session.next()]
        temp_file = os.path.join(SAVE_DIR, "temp.txt")
        with open(temp_file, "w") as f:
            f.write("\n".join(temp_texts))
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
    model = GPTA(vocab_size, D_MODEL, N_HEADS, N_LAYERS, SEQ_LEN, DROPOUT).to(device)
    

    # ----------------------------
    # Optimizer + Scheduler
    # ----------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        betas=(0.9, 0.95),
        weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    latest_ckpt = find_latest_checkpoint()
    if latest_ckpt:
        print(f"[RESUME] Loading checkpoint: {latest_ckpt}")
        checkpoint = torch.load(latest_ckpt, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    else:
        print("[INIT] No checkpoint found, starting from scratch.")
    interrupted = False
    try:
        train_stream(session, desc="BookCorpus")
        train_stream(wiki_session, desc="Wikipedia")

    except KeyboardInterrupt:
        print("\n[INTERRUPT] Training stopped. Saving checkpoint...")
        interrupted = True
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        ckpt_path = os.path.join(SAVE_DIR, f"gpt-a-interrupt-{timestamp}.pt")
        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        }, ckpt_path)
        print(f"[CHECKPOINT] Saved interrupt checkpoint: {ckpt_path}")

    finally:
        if not interrupted:
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
            }, os.path.join(SAVE_DIR, "gpt-a-final.pt"))
            print("[TRAIN] Final model saved.")
            try:
                session.close()
                wiki_session.close()
            except Exception as e:
                print(f"[WARN] Error closing sessions: {e}")
