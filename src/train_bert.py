"""Fine-tune a BERT-style encoder on long notes: split the note into 512-token chunks,
encode every chunk, and combine the chunk outputs into one score per code.

Ways to combine the chunks (--agg):
  cls-max   a linear layer on each chunk's [CLS] vector, then the max over chunks per code
  cls-mean  the same, with the mean over chunks
  laat      label-wise attention: each code has its own attention over every token of
            every chunk, so a code can be read off the few words that mention it

    python train_bert.py --data ~/cs441_final/data --encoder ~/cs441_final/models/Bio_ClinicalBERT \
        --out ~/cs441_final/runs/bert_x --agg laat --max-chunks 8
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

import metrics as M
from data import N_LABELS, load_jsonl, load_mimic

CACHE_CHUNKS = 8  # notes are tokenised once up to this many chunks and cached


def load_tokenizer(path, cased):
    kw = {"do_lower_case": False} if cased else {}
    return AutoTokenizer.from_pretrained(path, use_fast=True, **kw)


def tokenize(tok, texts, max_tokens, batch=2000):
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], add_special_tokens=False, truncation=True, max_length=max_tokens,
                  return_attention_mask=False, return_token_type_ids=False)
        out.extend(np.asarray(x, dtype=np.int32) for x in enc["input_ids"])
    return out


def cached_tokens(tok, texts, cache_path, max_tokens):
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path)
        ids, off = z["ids"], z["off"]
        return [ids[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    toks = tokenize(tok, texts, max_tokens)
    if cache_path:
        off = np.zeros(len(toks) + 1, dtype=np.int64)
        off[1:] = np.cumsum([len(t) for t in toks])
        tmp = f"{cache_path}.{os.getpid()}.tmp.npz"  # atomic: parallel jobs may build the same cache
        np.savez(tmp, ids=np.concatenate(toks) if toks else np.zeros(0, np.int32), off=off)
        os.replace(tmp, cache_path)
    return toks


class Batcher:
    """Turns token arrays into padded chunk tensors, grouping notes of similar length."""

    def __init__(self, toks, tok, max_chunks, chunk_len=512):
        self.body = chunk_len - 2
        self.toks = [t[: max_chunks * self.body] for t in toks]
        self.n_chunks = np.array([max(1, math.ceil(len(t) / self.body)) for t in self.toks])
        self.cls, self.sep, self.pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    def batches(self, batch_notes, shuffle, seed=0):
        idx = np.arange(len(self.toks))
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(idx)
            pool = batch_notes * 50  # sort by length inside large shuffled pools
            idx = np.concatenate([p[np.argsort(self.n_chunks[p], kind="stable")]
                                  for p in (idx[i:i + pool] for i in range(0, len(idx), pool))])
            out = [idx[i:i + batch_notes] for i in range(0, len(idx), batch_notes)]
            rng.shuffle(out)
            return out
        idx = idx[np.argsort(self.n_chunks, kind="stable")]
        return [idx[i:i + batch_notes] for i in range(0, len(idx), batch_notes)]

    def collate(self, note_idx):
        chunks, owner, pos = [], [], []  # owner: note of each chunk; pos: its position inside the note
        for j, i in enumerate(note_idx):
            t = self.toks[i]
            for k, s in enumerate(range(0, max(len(t), 1), self.body)):
                chunks.append(np.concatenate([[self.cls], t[s:s + self.body], [self.sep]]))
                owner.append(j)
                pos.append(k)
        L = max(len(c) for c in chunks)
        ids = np.full((len(chunks), L), self.pad, dtype=np.int64)
        mask = np.zeros((len(chunks), L), dtype=np.int64)
        for k, c in enumerate(chunks):
            ids[k, : len(c)] = c
            mask[k, : len(c)] = 1
        return torch.from_numpy(ids), torch.from_numpy(mask), torch.tensor(owner), torch.tensor(pos)


class ChunkClassifier(nn.Module):
    def __init__(self, encoder, n_labels, agg):
        super().__init__()
        self.enc = AutoModel.from_pretrained(encoder, add_pooling_layer=False)
        h = self.enc.config.hidden_size
        self.agg = agg
        if agg == "laat":
            self.first = nn.Linear(h, h, bias=False)
            self.second = nn.Linear(h, n_labels, bias=False)
            self.third = nn.Linear(h, n_labels)
        else:
            self.drop = nn.Dropout(0.1)
            self.out = nn.Linear(h, n_labels)

    def forward(self, ids, mask, owner, pos, n_notes, return_attention=False):
        hs = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state  # (chunks, L, H)
        if self.agg in ("cls-max", "cls-mean"):
            z = self.out(self.drop(hs[:, 0])).float()  # (chunks, labels)
            if self.agg == "cls-max":
                out = torch.full((n_notes, z.shape[1]), -1e4, device=z.device, dtype=z.dtype)
                return out.scatter_reduce(0, owner[:, None].expand_as(z), z, reduce="amax", include_self=True)
            out = torch.zeros((n_notes, z.shape[1]), device=z.device, dtype=z.dtype).index_add_(0, owner, z)
            cnt = torch.zeros(n_notes, device=z.device, dtype=z.dtype).index_add_(0, owner, torch.ones_like(owner, dtype=z.dtype))
            return out / cnt[:, None]
        # label-wise attention over all tokens of a note
        C, L, H = hs.shape
        hs = hs.float()
        max_c = int(pos.max()) + 1
        H_pad = hs.new_zeros((n_notes, max_c, L, H))
        m_pad = mask.new_zeros((n_notes, max_c, L))
        H_pad[owner, pos] = hs
        m_pad[owner, pos] = mask
        H_pad = H_pad.view(n_notes, max_c * L, H)
        m_pad = m_pad.view(n_notes, max_c * L)
        att = self.second(torch.tanh(self.first(H_pad)))  # (notes, tokens, labels)
        att = att.masked_fill(m_pad[:, :, None] == 0, -1e4)
        att = torch.softmax(att, dim=1)
        rep = torch.einsum("ntl,nth->nlh", att, H_pad)  # one vector per (note, label)
        logits = (rep * self.third.weight[None]).sum(-1) + self.third.bias
        if return_attention:
            return logits, att, m_pad
        return logits


@torch.no_grad()
def predict(model, batcher, device, batch_notes=24):
    model.eval()
    out = np.zeros((len(batcher.toks), N_LABELS), dtype=np.float32)
    for b in batcher.batches(batch_notes, shuffle=False):
        ids, mask, owner, pos = (t.to(device) for t in batcher.collate(b))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(ids, mask, owner, pos, len(b))
        out[b] = torch.sigmoid(z.float()).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--cased", action="store_true")
    ap.add_argument("--view", default="full", choices=["full", "narrative"])
    ap.add_argument("--agg", default="laat", choices=["cls-max", "cls-mean", "laat"])
    ap.add_argument("--max-chunks", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0, help="the new output layers learn this many times faster than the encoder")
    ap.add_argument("--batch-notes", type=int, default=8)
    ap.add_argument("--train-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--no-save", action="store_true", help="do not keep the fine-tuned weights")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = "cuda"
    t0 = time.time()

    tok = load_tokenizer(args.encoder, args.cased)
    enc_name = os.path.basename(os.path.normpath(args.encoder))
    cache_dir = os.path.join(args.data, "tok_cache")
    os.makedirs(cache_dir, exist_ok=True)
    max_tokens = CACHE_CHUNKS * 510
    sets = {}
    for split in ("train", "val", "test"):
        x, y, _ = load_mimic(args.data, split, args.view)
        toks = cached_tokens(tok, x, os.path.join(cache_dir, f"{enc_name}_{args.view}_{split}.npz"), max_tokens)
        sets[split] = (toks, y)
        print(f"{split}: {len(toks):,} notes, median tokens {int(np.median([len(t) for t in toks]))}"
              f"  [{time.time() - t0:.0f}s]", flush=True)
    tr_toks, tr_y = sets["train"]
    if args.train_size and args.train_size < len(tr_toks):
        keep = np.random.default_rng(0).permutation(len(tr_toks))[: args.train_size]  # same subset for every run
        tr_toks, tr_y = [tr_toks[i] for i in keep], tr_y[keep]
    train = Batcher(tr_toks, tok, args.max_chunks)
    val = Batcher(sets["val"][0], tok, args.max_chunks)
    va_y = sets["val"][1]
    print(f"train notes {len(tr_toks):,}, chunks/note {train.n_chunks.mean():.2f}", flush=True)

    model = ChunkClassifier(args.encoder, N_LABELS, args.agg).to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": args.lr},
                             {"params": head, "lr": args.lr * args.head_lr_mult}], weight_decay=0.0)
    steps_per_epoch = math.ceil(len(tr_toks) / args.batch_notes)
    total = steps_per_epoch * args.epochs
    warm = int(0.06 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    loss_fn = nn.BCEWithLogitsLoss()
    y_train = torch.from_numpy(tr_y)

    history, best, step = [], None, 0
    ckpt = os.path.join(args.out, "model.pt")
    for epoch in range(args.epochs):
        model.train()
        run, n_run = 0.0, 0
        for b in train.batches(args.batch_notes, shuffle=True, seed=args.seed * 1000 + epoch):
            ids, mask, owner, pos = (t.to(device, non_blocking=True) for t in train.collate(b))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(ids, mask, owner, pos, len(b))
            loss = loss_fn(z.float(), y_train[b].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            run += loss.item()
            n_run += 1
            if step % 500 == 0:
                print(f"  step {step}/{total} loss {run / n_run:.4f} [{time.time() - t0:.0f}s]", flush=True)
                run, n_run = 0.0, 0
        p = predict(model, val, device)
        thr, f1 = M.best_threshold(va_y, p)
        s = M.summary(va_y, p, thr)
        s["epoch"] = epoch + 1
        history.append(s)
        print(f"epoch {epoch + 1}: val micro-F1 {f1:.4f} @thr {thr:.2f}  R@5 {s['recall_at_5']:.4f}"
              f"  mAP {s['map']:.4f}  [{time.time() - t0:.0f}s]", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, thr, epoch + 1, p)
            torch.save(model.state_dict(), ckpt)

    f1, thr, best_epoch, p_val = best
    model.load_state_dict(torch.load(ckpt, map_location=device))
    np.save(os.path.join(args.out, "probs_val.npy"), p_val)
    p_te = predict(model, Batcher(sets["test"][0], tok, args.max_chunks), device)
    np.save(os.path.join(args.out, "probs_mimic_test.npy"), p_te)
    out = {"kind": "bert", "args": vars(args), "n_train": len(tr_toks), "history": history,
           "best_epoch": best_epoch, "threshold": thr, "val": M.summary(va_y, p_val, thr),
           "mimic_test": M.summary(sets["test"][1], p_te, thr),
           "chunks_per_note_train": float(train.n_chunks.mean()), "seconds": time.time() - t0}
    for item in args.extra:
        name, path = item.split("=", 1)
        x, y, _ = load_jsonl(path, "full")
        pe = predict(model, Batcher(tokenize(tok, x, max_tokens), tok, args.max_chunks), device)
        np.save(os.path.join(args.out, f"probs_{name}.npy"), pe)
        out[name] = M.summary(y, pe, thr)
    json.dump(out, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    if args.no_save:
        os.remove(ckpt)
    print(json.dumps({k: out[k] for k in ("best_epoch", "threshold", "val", "mimic_test")}, indent=1))


if __name__ == "__main__":
    main()
