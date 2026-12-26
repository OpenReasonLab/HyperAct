from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

STOP = set(
    "a an the of to in on at for and or is are was were be been do does did have has had i you he she it we "
    "they me him her them my your his its our their this that these those what when where who which why how "
    "with from as by about into if so but than then there just can could would should will".split()
)


def words(text):
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP]


def cosine(emb, vec):
    return np.round(emb @ vec, 6)


def ranks(scores):
    r = np.empty(len(scores), int)
    r[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return r


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        counts = [Counter(words(t)) for t in texts]
        self.n, self.k1, self.b = len(counts), k1, b
        self.length = np.array([sum(c.values()) for c in counts], float)
        self.norm = k1 * (1 - b + b * self.length / max(self.length.mean(), 1e-9))
        post = defaultdict(lambda: ([], []))
        for i, c in enumerate(counts):
            for w, f in c.items():
                post[w][0].append(i)
                post[w][1].append(f)
        self.post = {w: (np.array(i), np.array(f, float)) for w, (i, f) in post.items()}

    def scores(self, question):
        s = np.zeros(self.n)
        for w in words(question):
            if w in self.post:
                i, f = self.post[w]
                s[i] += (
                    math.log(1 + (self.n - len(i) + 0.5) / (len(i) + 0.5))
                    * f
                    * (self.k1 + 1)
                    / (f + self.norm[i])
                )
        return s


class EdgeIndex:
    def __init__(self, members, bm25, emb):
        self.n, self.bm25 = len(members), bm25
        self.member = np.array([m for ms in members for m in ms], int)
        self.edge = np.repeat(np.arange(self.n), [len(ms) for ms in members])
        length = np.bincount(self.edge, weights=bm25.length[self.member], minlength=self.n)
        self.norm = bm25.k1 * (1 - bm25.b + bm25.b * length / max(length.mean(), 1e-9))
        v = np.stack([emb[ms].mean(0) for ms in members])
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        self.emb = v / np.where(norms == 0, 1, norms)

    def scores(self, question, qvec):
        s, tf = np.zeros(self.n), np.zeros(self.bm25.n)
        for w in words(question):
            if w in self.bm25.post:
                i, f = self.bm25.post[w]
                tf[i] = f
                e = np.bincount(self.edge, weights=tf[self.member], minlength=self.n)
                tf[i] = 0
                df = np.count_nonzero(e)
                s += (
                    math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                    * e
                    * (self.bm25.k1 + 1)
                    / (e + self.norm)
                )
        return s, cosine(self.emb, qvec)

    def best_rank(self, scores):
        best = np.full(self.bm25.n, 10**6)
        np.minimum.at(best, self.member, ranks(scores)[self.edge])
        return best


class Index:
    def __init__(self, memories, emb):
        self.ids = [m.id for m in memories]
        self.bm25, self.emb = BM25([m.render() for m in memories]), emb

    def scores(self, question, qvec):
        return self.bm25.scores(question), cosine(self.emb, qvec)

    def plain(self, question, qvec, k):
        s = sum(1.0 / (61 + ranks(x)) for x in self.scores(question, qvec))
        return [self.ids[i] for i in np.argsort(-s, kind="stable")[:k]]

    def edge_indexes(self, graph, kinds):
        pos = {i: n for n, i in enumerate(self.ids)}
        members = {k: [[pos[i] for i in ms] for kind, ms in graph.edges if kind == k] for k in kinds}
        return {k: EdgeIndex(ms, self.bm25, self.emb) for k, ms in members.items() if ms}

    def with_edges(self, question, qvec, edges, weight, rank_k, k):
        s = np.zeros(len(self.ids))
        for x in self.scores(question, qvec):
            s += 1.0 / (rank_k + ranks(x))
        for kind, ix in edges.items():
            for x in ix.scores(question, qvec):
                s += weight[kind] / (rank_k + ix.best_rank(x))
        return [self.ids[i] for i in np.argsort(-s, kind="stable")[:k]]
