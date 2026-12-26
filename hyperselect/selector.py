from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np

from .graph import Hypergraph
from .recall import Index


@dataclass(frozen=True)
class Config:
    context_w: int = 4
    link_k: int = 4
    person_k: int = 4
    topic_max: int = 10

    edge_weight: dict = field(default_factory=lambda: dict(CONTEXT=0.5, LINK=0.5, PERSON=1.0, TOPIC=1.0))
    rank_k: int = 20
    k0: int = 30

    n_seeds: int = 5
    expand_cap: int = 10

    recall_weight: float = 5.0
    max_memories: int = 20
    token_budget: int = 2048

    use_graph: bool = True
    graph_recall: bool = True
    neighbours_only: bool = False
    pairs: bool = False

    @classmethod
    def load(cls, path, **changes):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        return replace(cls(**d), **changes)


VARIANTS = {
    "full": {},
    "pairs": dict(pairs=True),
    "no_graph": dict(use_graph=False, recall_weight=4.0),
    "utility_only": dict(use_graph=False, recall_weight=0.0),
    "expand_only": dict(graph_recall=False, neighbours_only=True, recall_weight=0.0),
}


@dataclass
class Selection:
    recalled: list
    seeds: list
    scored: list
    ranked: list
    chosen: list


class Selector:
    def __init__(self, memories, index: Index, count_tokens, cfg: Config, graph: Hypergraph = None):
        self.cfg, self.index, self.count_tokens = cfg, index, count_tokens
        self.graph, self.edges = None, {}
        if cfg.use_graph:
            g = graph or Hypergraph.build(
                memories, index.emb, cfg.context_w, cfg.link_k, cfg.person_k, cfg.topic_max
            )
            self.graph = g.as_pairs() if cfg.pairs else g
            if cfg.graph_recall:
                self.edges = index.edge_indexes(self.graph, cfg.edge_weight)

    def recall(self, question, qvec):
        c = self.cfg
        if not c.use_graph:
            return self.index.plain(question, qvec, c.k0 + c.expand_cap)
        if not c.graph_recall:
            return self.index.plain(question, qvec, c.k0)
        return self.index.with_edges(question, qvec, self.edges, c.edge_weight, c.rank_k, c.k0)

    def value(self, ids, recalled, utility):
        u = np.array([utility[i] for i in ids], float)
        if not self.cfg.recall_weight:
            return dict(zip(ids, u.tolist(), strict=True))
        z, rank = (u - u.mean()) / (u.std() + 1e-9), {i: r for r, i in enumerate(recalled)}
        return {
            i: float(a + self.cfg.recall_weight * 10 / (10 + rank.get(i, 90)))
            for i, a in zip(ids, z, strict=True)
        }

    def pack(self, ranked, max_memories=None):
        out, used = [], 0
        limit = self.cfg.max_memories if max_memories is None else max_memories
        for i in ranked:
            if len(out) >= limit:
                break
            n = self.count_tokens(i)
            if used + n <= self.cfg.token_budget:
                out.append(i)
                used += n
        return out

    def select(self, question, qvec, score) -> Selection:
        c = self.cfg
        recalled = self.recall(question, qvec)
        utility = dict(score(recalled))
        value = self.value(recalled, recalled, utility)
        seeds = sorted(recalled, key=lambda i: -value[i])[: c.n_seeds]
        near = self.graph.expand(seeds) if c.use_graph else []
        new = [i for i in near if i not in utility][: c.expand_cap]
        if new:
            utility.update(score(new))
        pool = seeds + [i for i in near if i in utility]
        if not c.neighbours_only:
            pool = list(dict.fromkeys(pool + recalled))
        value = self.value(pool, recalled, utility)
        ranked = sorted(pool, key=lambda i: -value[i])
        return Selection(recalled, seeds, list(utility), ranked, self.pack(ranked))
