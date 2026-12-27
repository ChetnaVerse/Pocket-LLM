"""Train a ~1M parameter storyteller in llama2.c format, on a laptop CPU.

python train.py data.txt   ->  out/tok512.bin, out/model.bin (int8), out/ckpt.pt
model.py and export.py are copied unchanged from karpathy/llama2.c (MIT, see LICENSE-llama2.c).
"""
import math, os, struct, sys, time
import numpy as np, sentencepiece as spm, torch
from model import ModelArgs, Transformer
from export import version2_export

TEXT = sys.argv[1]
OUT = os.environ.get('OUT') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
MINUTES = float(os.environ.get('MINUTES', 40))     # training time budget
THREADS = int(os.environ.get('THREADS', 4))        # leave the other cores free
SEQ = int(os.environ.get('SEQ', 256))              # longest text the model sees at once
KV_HEADS = int(os.environ.get('KV_HEADS', 4))      # fewer = smaller attention cache on the board
DROPOUT = float(os.environ.get('DROPOUT', 0))
SAMPLE = os.environ.get('SAMPLE', 'Once upon a time')
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(THREADS)
torch.manual_seed(1337)

# 1) stories
raw = open(TEXT, encoding='utf-8', errors='ignore').read()
stories = [s.strip() for s in raw.split('<|endoftext|>')[:-1] if s.strip()]  # last one is cut off
print(len(stories), 'stories')

# 2) a 512-piece tokenizer, same settings as llama2.c's tinystories.py
sp_path = os.path.join(OUT, 'tok512')
if not os.path.exists(sp_path + '.model'):
    tiny = os.path.join(OUT, 'vocab_text.txt')
    open(tiny, 'w', encoding='utf-8').write('\n'.join(stories[:8000]))
    spm.SentencePieceTrainer.train(input=tiny, model_prefix=sp_path, model_type='bpe', vocab_size=512,
        self_test_sample_size=0, input_format='text', character_coverage=1.0, num_threads=THREADS,
        split_digits=True, allow_whitespace_only_pieces=True, byte_fallback=True,
        unk_surface=r' \342\201\207 ', normalization_rule_name='identity')
    os.remove(tiny)
sp = spm.SentencePieceProcessor(model_file=sp_path + '.model')
with open(sp_path + '.bin', 'wb') as f:  # the tokenizer.bin format llama2.c's run.c reads
    toks = []
    for i in range(sp.vocab_size()):
        t = '\n<s>\n' if i == sp.bos_id() else '\n</s>\n' if i == sp.eos_id() else sp.id_to_piece(i)
        toks.append((t.replace('\u2581', ' ').encode('utf-8'), sp.get_score(i)))
    f.write(struct.pack('I', max(len(b) for b, _ in toks)))
    for b, s in toks:
        f.write(struct.pack('fI', s, len(b))); f.write(b)

# 3) token stream: <s> story <s> story ...
ids = np.concatenate([np.array([sp.bos_id()] + sp.encode(s), dtype=np.uint16) for s in stories])
n_val = len(ids) // 50
train_ids, val_ids = torch.from_numpy(ids[:-n_val].astype(np.int64)), torch.from_numpy(ids[-n_val:].astype(np.int64))
print(f'{len(ids):,} tokens, {len(raw) / len(ids):.2f} characters per token')

# 4) the model: about one million parameters
args = ModelArgs(dim=128, n_layers=5, n_heads=8, n_kv_heads=KV_HEADS, vocab_size=512,
                 hidden_dim=384, multiple_of=32, max_seq_len=SEQ, dropout=DROPOUT)
model = Transformer(args)
n_params = sum(p.numel() for p in model.parameters())
print(f'{n_params:,} parameters')

B, T = 32, args.max_seq_len
LR, MIN_LR, WARMUP = 2e-3, 2e-4, 100
def batch(data):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([data[i:i + T] for i in ix])
    return x, torch.stack([data[i + 1:i + 1 + T] for i in ix])

@torch.no_grad()
def val_loss():
    model.eval(); g = torch.Generator().manual_seed(0); ls = []
    for _ in range(20):
        ix = torch.randint(len(val_ids) - T - 1, (B,), generator=g)
        x = torch.stack([val_ids[i:i + T] for i in ix]); y = torch.stack([val_ids[i + 1:i + 1 + T] for i in ix])
        model(x, y); ls.append(model.last_loss.item())
    model.train(); return sum(ls) / len(ls)

opt = model.configure_optimizers(0.1, LR, (0.9, 0.95), 'cpu')
t0, it, total_iters, best = time.time(), 0, None, 1e9
def save(): torch.save({'model': model.state_dict(), 'args': args.__dict__}, os.path.join(OUT, 'ckpt.pt'))
while True:
    el = (time.time() - t0) / 60
    if total_iters is None and it == 30:  # estimate how many steps fit in the budget
        total_iters = int(30 * MINUTES / el); print('planned steps', total_iters)
    if total_iters and it >= total_iters: break
    n = total_iters or 10**9
    lr = LR * it / WARMUP if it < WARMUP else MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * min(1, (it - WARMUP) / max(1, n - WARMUP))))
    for g in opt.param_groups: g['lr'] = lr
    x, y = batch(train_ids)
    model(x, y); loss = model.last_loss
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if it % 250 == 0:
        v = val_loss(); print(f'step {it} loss {loss.item():.3f} val {v:.3f} lr {lr:.2e} {el:.1f} min', flush=True)
        if v < best: best = v; save()   # keep the best, so over-training on small data does no harm
    it += 1
v = val_loss(); print(f'final val loss {v:.3f} after {it} steps, {(time.time() - t0) / 60:.1f} min')
if v < best: best = v; save()
model.load_state_dict(torch.load(os.path.join(OUT, 'ckpt.pt'))['model']); print(f'exporting the best: val loss {best:.3f}')
model.eval()
version2_export(model, os.path.join(OUT, 'model.bin'))
x = torch.tensor([[sp.bos_id()] + sp.encode(SAMPLE)])
print(sp.decode(model.generate(x, 120, temperature=0.8, top_k=40)[0].tolist()))
