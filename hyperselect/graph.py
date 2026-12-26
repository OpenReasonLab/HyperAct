from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .recall import cosine, words

KINDS = ("CONTEXT", "PERSON", "LINK", "TOPIC")


@dataclass(frozen=True)
class Memory:
    id: str
    text: str
    speaker: str = ""
    time: str = ""
    order: float = 0.0

    @property
    def session(self):
        return self.id.rsplit(":", 1)[0]

    def render(self):
        return f"Time: {self.time} | Speaker: {self.speaker} | Content: {self.text}"


class Hypergraph:
    def __init__(self, memories):
        self.nodes = {m.id: m for m in memories}
        self.edges = []
        self.incident = defaultdict(list)

    @classmethod
    def build(cls, memories, emb, context_w=4, link_k=4, person_k=4, topic_max=10):
        g = cls(memories)
        g.add_similar(emb, link_k)
        g.add_context(context_w)
        g.add_similar(emb, person_k, same_speaker=True)
        g.add_topics(topic_max)
        return g

    def add(self, kind, members):
        for i in members:
            self.incident[i].append(len(self.edges))
        self.edges.append((kind, tuple(members)))

    def add_context(self, width):
        sessions = defaultdict(list)
        for m in sorted(self.nodes.values(), key=lambda m: m.order):
            sessions[m.session].append(m.id)
        for ids in sessions.values():
            for a in range(max(1, len(ids) - width + 1)):
                if len(ids[a : a + width]) >= 2:
                    self.add("CONTEXT", ids[a : a + width])

    def add_similar(self, emb, k, same_speaker=False):
        ids = list(self.nodes)
        session = np.unique([m.session for m in self.nodes.values()], return_inverse=True)[1]
        speaker = np.unique([m.speaker for m in self.nodes.values()], return_inverse=True)[1]
        for start in range(0, len(ids), 256):
            block = cosine(emb[start : start + 256], emb.T)
            for a, sim in enumerate(block, start):
                ok = session != session[a]
                if same_speaker:
                    ok = ok & (speaker == speaker[a])
                ok = np.flatnonzero(ok)
                if len(ok) > 4 * k:
                    ok = np.sort(ok[np.argpartition(-sim[ok], 4 * k)[: 4 * k]])
                near = ok[np.argsort(-sim[ok], kind="stable")[:k]]
                if len(near):
                    self.add("PERSON" if same_speaker else "LINK", [ids[a], *(ids[b] for b in near)])

    def add_topics(self, max_size):
        where = defaultdict(list)
        for m in self.nodes.values():
            w = words(m.text)
            for key in {*pairwise(w), *(x for x in w if len(x) > 3)}:
                where[key].append(m.id)
        seen = set()
        for _, ids in sorted(where.items(), key=lambda kv: (len(kv[1]), str(kv[0]))):
            if (
                len(ids) <= max_size
                and tuple(ids) not in seen
                and len({self.nodes[i].session for i in ids}) >= 2
            ):
                seen.add(tuple(ids))
                self.add("TOPIC", ids)

    def expand(self, seeds):
        near = {k: {} for k in KINDS}
        for a, s in enumerate(seeds):
            for e in self.incident[s]:
                kind, members = self.edges[e]
                i = members.index(s)
                for j, x in enumerate(members):
                    if x in seeds:
                        continue
                    if kind == "CONTEXT":
                        d = abs(i - j)
                    elif kind == "TOPIC":
                        d = 0.1 * len(members)
                    else:
                        d = j if i == 0 else 4 + i + j
                    near[kind][x] = min(near[kind].get(x, 1e9), d + 0.01 * a)
        queues = [sorted(near[k], key=near[k].get) for k in KINDS]
        longest = max(len(q) for q in queues)
        return list(dict.fromkeys(q[r] for r in range(longest) for q in queues if r < len(q)))

    def as_pairs(self):
        g, seen = Hypergraph(self.nodes.values()), set()
        for kind, members in self.edges:
            ms = sorted(members, key=lambda i: self.nodes[i].order)
            for a, b in pairwise(ms):
                if (kind, a, b) not in seen:
                    seen.add((kind, a, b))
                    g.add(kind, (a, b))
        return g
