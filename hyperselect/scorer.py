from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .recall import words

ASK = "Would this memory help answer the user's message?"
DIM = 96
MAX_MEMORY, MAX_QUESTION = 96, 120


class Reader:
    def __init__(self, folder, smol=False):
        from tokenizers import Tokenizer, pre_tokenizers

        self.tok = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
        if self.tok.token_to_id("<|im_start|>") is None:
            raise ValueError("Expected a ChatML tokenizer with an <|im_start|> token.")
        if smol:
            self.tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        self.tok.no_padding()
        self.tok.no_truncation()
        self.head, self.tail = (
            self.ids(f"<|im_start|>user\n{ASK}\n\n"),
            self.ids("<|im_end|>\n<|im_start|>assistant\n"),
        )
        self.lengths = {}

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def count(self, text):
        if text not in self.lengths:
            self.lengths[text] = len(self.ids(text + "\n"))
        return self.lengths[text]

    def prefix(self, question):
        return self.head + self.ids(question[:1200])[:MAX_QUESTION] + self.tail

    def memory(self, m, question, bm25):
        return self.ids(f"{m.speaker}: {self.passage(m, question, bm25)}"[:1500])[:MAX_MEMORY]

    def passage(self, m, question, bm25, step=24):
        room = MAX_MEMORY - 8
        if len(m.text) <= 2 * room:
            return m.text
        off = self.tok.encode(m.text, add_special_tokens=False).offsets
        if len(off) <= room:
            return m.text
        idf = {
            w: math.log(1 + bm25.n / (1 + len(bm25.post[w][0])))
            for w in set(words(question))
            if w in bm25.post
        }
        best, start = -1.0, 0
        for a in range(0, len(off) - room + step, step):
            a = min(a, len(off) - room)
            v = sum(idf.get(w, 0) for w in set(words(m.text[off[a][0] : off[a + room - 1][1]])))
            if v > best + 1e-9:
                best, start = v, a
        return m.text[off[start][0] : off[start + room - 1][1]].strip()


class SmolBackbone(nn.Module):
    def __init__(self, folder, layers=20, device="cpu", batch=16, row_tokens=200):
        super().__init__()
        from safetensors.torch import load_file

        c = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
        w = load_file(str(Path(folder) / "model.safetensors"))
        self.L, self.H, self.heads, self.kv = (
            layers,
            c["hidden_size"],
            c["num_attention_heads"],
            c["num_key_value_heads"],
        )
        self.dim, self.eps, self.device, self.row_tokens = (
            self.H // self.heads,
            c["rms_norm_eps"],
            device,
            row_tokens,
        )
        self.rows = 1 if device == "cpu" else batch
        theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]

        def keep(name):
            self.register_buffer(name.replace(".", "_"), w["model." + name + ".weight"].float())

        keep("embed_tokens")
        for i in range(layers):
            for n in (
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                keep(f"layers.{i}.{n}")
        self.register_buffer(
            "inv_freq", 1.0 / theta ** (torch.arange(0, self.dim, 2).float() / self.dim)
        )
        self.to(device)

    def _norm(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def forward(self, ids, pos, mask):
        def w(i, n):
            return getattr(self, f"layers_{i}_{n}")

        B, T = ids.shape
        x = self.embed_tokens[ids]
        a = pos[..., None].float() * self.inv_freq
        a = torch.cat([a, a], -1)[:, None]
        cos, sin, half = a.cos(), a.sin(), self.dim // 2

        def turn(t):
            return t * cos + torch.cat([-t[..., half:], t[..., :half]], -1) * sin

        def split(t, n):
            return t.view(B, T, n, self.dim).transpose(1, 2)

        for i in range(self.L):
            y = self._norm(x, w(i, "input_layernorm"))
            q = turn(split(F.linear(y, w(i, "self_attn_q_proj")), self.heads))
            k = turn(split(F.linear(y, w(i, "self_attn_k_proj")), self.kv)).repeat_interleave(
                self.heads // self.kv, 1
            )
            v = split(F.linear(y, w(i, "self_attn_v_proj")), self.kv).repeat_interleave(
                self.heads // self.kv, 1
            )
            y = (
                F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                .transpose(1, 2)
                .reshape(B, T, self.H)
            )
            x = x + F.linear(y, w(i, "self_attn_o_proj"))
            y = self._norm(x, w(i, "post_attention_layernorm"))
            x = x + F.linear(
                F.silu(F.linear(y, w(i, "mlp_gate_proj"))) * F.linear(y, w(i, "mlp_up_proj")),
                w(i, "mlp_down_proj"),
            )
            yield x

    @torch.inference_mode()
    def states(self, prefix, mems, reduce):
        limit, rows, row, n = max(self.row_tokens, 5 * len(prefix) // 2), [], [], 0
        for j in sorted(range(len(mems)), key=lambda j: len(mems[j])):
            if row and n + len(mems[j]) > limit:
                rows, row, n = rows + [row], [], 0
            row.append(j)
            n += len(mems[j])
        rows, out, P = rows + [row], [None] * len(mems), len(prefix)
        for s in range(0, len(rows), self.rows):
            batch = rows[s : s + self.rows]
            T = max(P + sum(len(mems[j]) for j in row) for row in batch)
            ids, pos = (
                torch.zeros(len(batch), T, dtype=torch.long),
                torch.zeros(len(batch), T, dtype=torch.long),
            )
            own, where = torch.full((len(batch), T), -1), []
            for b, row in enumerate(batch):
                ids[b, :P], pos[b, :P], own[b, :P] = torch.tensor(prefix), torch.arange(P), 0
                a = P
                for r, j in enumerate(row):
                    e = a + len(mems[j])
                    ids[b, a:e], pos[b, a:e], own[b, a:e] = (
                        torch.tensor(mems[j]),
                        torch.arange(P, P + e - a),
                        r + 1,
                    )
                    where.append((b, a, e, j))
                    a = e
            see = ((own[:, :, None] == own[:, None, :]) | (own[:, None, :] == 0)) & torch.ones(
                T, T, dtype=torch.bool
            ).tril()
            z = torch.stack(
                list(self(ids.to(self.device), pos.to(self.device), see[:, None].to(self.device))), 2
            )
            for b, a, e, j in where:
                out[j] = reduce(z[b, a:e])
        return out


class HFBackbone:
    def __init__(self, folder, layers=None, device="cuda", batch=16):
        from transformers import AutoModel

        self.device, self.batch = device, batch
        kind = torch.float32 if device == "cpu" else torch.bfloat16
        try:
            model = AutoModel.from_pretrained(folder, dtype=kind)
        except TypeError:
            model = AutoModel.from_pretrained(folder, torch_dtype=kind)
        self.model = model.to(device).eval()
        self.H = self.model.config.hidden_size
        self.L = min(layers or 10**6, self.model.config.num_hidden_layers)

    @torch.inference_mode()
    def states(self, prefix, mems, reduce):
        out, P = [None] * len(mems), len(prefix)
        order = sorted(range(len(mems)), key=lambda j: len(mems[j]))
        for s in range(0, len(order), self.batch):
            js = order[s : s + self.batch]
            T = P + max(len(mems[j]) for j in js)
            ids, mask = (
                torch.zeros(len(js), T, dtype=torch.long),
                torch.zeros(len(js), T, dtype=torch.long),
            )
            for b, j in enumerate(js):
                n = P + len(mems[j])
                ids[b, :n], mask[b, :n] = torch.tensor(prefix + mems[j]), 1
            h = self.model(
                input_ids=ids.to(self.device),
                attention_mask=mask.to(self.device),
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states
            for b, j in enumerate(js):
                out[j] = reduce(
                    torch.stack([x[b, P : P + len(mems[j])] for x in h[1 : self.L + 1]], 1).float()
                )
        return out


class Compressor(nn.Module):
    def __init__(self, mean, proj):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("proj", proj)

    def forward(self, z):
        return torch.einsum("tlh,lhk->tlk", F.layer_norm(z, z.shape[-1:]) - self.mean, self.proj)


class CNN(nn.Module):
    def __init__(self, layers, dim=DIM, narrow=32, wide=96, hidden=64, drop=0.4):
        super().__init__()
        self.reduce = nn.Linear(dim, narrow)
        self.conv2d = nn.Conv2d(narrow, narrow, 3, padding=1)
        self.conv1d = nn.Conv1d(narrow * layers, wide, 3, padding=1)
        self.drop = nn.Dropout(drop)
        self.mlp = nn.Sequential(
            nn.Linear(wide, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, 2)
        )

    def forward(self, z, mask):
        x = self.reduce(F.layer_norm(z, z.shape[-1:])) * mask[:, :, None, None]
        x = torch.relu(self.conv2d(x.permute(0, 3, 2, 1))) * mask[:, None, None]
        x = torch.relu(self.conv1d(self.drop(x.flatten(1, 2))))
        return self.mlp(x.masked_fill(~mask[:, None], -1e9).amax(-1))


def pad(zs, device):
    T = max(len(z) for z in zs)
    x, m = (
        torch.zeros(len(zs), T, *zs[0].shape[1:], device=device),
        torch.zeros(len(zs), T, dtype=torch.bool, device=device),
    )
    for b, z in enumerate(zs):
        x[b, : len(z)], m[b, : len(z)] = z.to(device).float(), True
    return x, m


@torch.inference_mode()
def logits(net, zs, device, batch=48):
    out, order = np.zeros(len(zs)), np.argsort([len(z) for z in zs], kind="stable")
    for k in range(0, len(order), batch):
        b = order[k : k + batch]
        r = net(*pad([zs[i] for i in b], device))
        out[b] = (r[:, 1] - r[:, 0]).cpu().numpy()
    return out


class Scorer:
    def __init__(self, backbone, reader, compressor, nets):
        self.backbone, self.reader = backbone, reader
        self.compressor, self.nets = (
            compressor.to(backbone.device).eval(),
            [n.to(backbone.device).eval() for n in nets],
        )

    @classmethod
    def load(cls, path, backbone, reader, only=None):
        from safetensors.torch import load_file

        w, nets = load_file(str(path)), []
        if tuple(w["pca.mean"].shape) != (backbone.L, backbone.H):
            raise ValueError(
                f"Scorer {path} expects (layers, hidden size) = {tuple(w['pca.mean'].shape)}, "
                f"got {(backbone.L, backbone.H)}. Retrain it for this backbone."
            )
        for n in sorted({k.split(".")[0] for k in w if k.startswith("net")}):
            net = CNN(w["pca.mean"].shape[0], w["pca.proj"].shape[2])
            net.load_state_dict({k[len(n) + 1 :]: v for k, v in w.items() if k.startswith(n + ".")})
            nets.append(net)
        if not nets:
            raise ValueError(f"No CNN weights found in {path}.")
        return cls(
            backbone,
            reader,
            Compressor(w["pca.mean"], w["pca.proj"]),
            nets if only is None else [nets[only]],
        )

    @staticmethod
    def save(path, compressor, nets):
        from safetensors.torch import save_file

        w = {"pca.mean": compressor.mean, "pca.proj": compressor.proj}
        for n, net in enumerate(nets):
            w |= {f"net{n}.{k}": v for k, v in net.state_dict().items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().cpu().contiguous().clone() for k, v in w.items()}, str(path))

    def __call__(self, question, memories, bm25):
        zs = self.backbone.states(
            self.reader.prefix(question),
            [self.reader.memory(m, question, bm25) for m in memories],
            self.compressor,
        )
        return np.mean([logits(n, zs, self.backbone.device) for n in self.nets], 0)


def half(name, user, qid):
    return (
        int(user != "locomo-0")
        if name == "locomo_plus"
        else int(hashlib.md5(qid.encode()).hexdigest(), 16) % 2
    )


def auroc(y, s):
    labels, scores = np.asarray(y, bool), np.asarray(s)
    positive, negative = scores[labels], np.sort(scores[~labels])
    if not len(positive) or not len(negative):
        raise ValueError("AUROC requires both positive and negative validation examples.")
    lower = np.searchsorted(negative, positive, side="left")
    upper = np.searchsorted(negative, positive, side="right")
    return float((lower + upper).mean() / (2 * len(negative)))


def fit_pca(backbone, batches):
    kind = torch.float64 if backbone.H <= 1024 and backbone.device != "mps" else torch.float32
    s1 = torch.zeros(backbone.L, backbone.H, dtype=kind, device=backbone.device)
    s2 = torch.zeros(backbone.L, backbone.H, backbone.H, dtype=kind, device=backbone.device)
    n = 0

    def add(z):
        nonlocal n
        x = F.layer_norm(z, z.shape[-1:]).transpose(0, 1).to(kind)
        s1.add_(x.sum(1))
        s2.baddbmm_(x.transpose(1, 2), x)
        n += len(z)

    for prefix, mems in batches:
        backbone.states(prefix, mems, add)
    mean, proj = s1 / n, []
    for layer in range(backbone.L):
        w, v = torch.linalg.eigh(s2[layer] / n - torch.outer(mean[layer], mean[layer]))
        proj.append(v[:, -DIM:].flip(1) / w[-DIM:].flip(0).clamp_min(0).sqrt().clamp_min(0.05))
    return Compressor(mean.float(), torch.stack(proj).float())


def fit_cnn(zs, y, question, use, seed, device, epochs=9, lr=5e-4, log=print):
    torch.manual_seed(seed)
    rng, use = np.random.default_rng(seed), np.asarray(use)
    qs = rng.permutation(np.unique(question[use]))
    if len(qs) < 2:
        raise ValueError("Provide at least two questions to split training and validation.")
    held = set(qs[: max(1, int(0.15 * len(qs)))])
    va, tr = (
        np.array([i for i in use if question[i] in held]),
        np.array([i for i in use if question[i] not in held]),
    )
    if set(y[tr]) != {0, 1} or set(y[va]) != {0, 1}:
        raise ValueError("Both training and validation must contain labels 0 and 1.")
    net = CNN(zs[0].shape[1], zs[0].shape[2]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    weight = torch.tensor([1.0, float((y[tr] == 0).sum() / (y[tr] == 1).sum())], device=device)
    best, state, at = -1.0, None, 0
    for ep in range(epochs):
        net.train()
        order = tr[np.argsort([len(zs[i]) + rng.uniform(0, 12) for i in tr])]
        batches = [order[i : i + 32] for i in range(0, len(order), 32)]
        rng.shuffle(batches)
        for b in batches:
            loss = F.cross_entropy(
                net(*pad([zs[i] for i in b], device)),
                torch.from_numpy(y[b]).long().to(device),
                weight=weight,
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        a = auroc(y[va], logits(net, [zs[i] for i in va], device))
        log(f"Epoch {ep + 1}  Validation AUROC {a:.3f}")
        if a > best:
            best, state, at = a, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep
        if ep - at >= 3:
            break
    net.load_state_dict(state)
    return net.eval(), best


def group_pairs(pairs):
    g = defaultdict(list)
    for n, (name, user, qid, _, _) in enumerate(pairs):
        g[name, user, qid].append(n)
    return g
