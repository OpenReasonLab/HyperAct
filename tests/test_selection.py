import unittest

import numpy as np

from hyperselect.graph import Hypergraph, Memory
from hyperselect.recall import Index
from hyperselect.selector import Config, Selector


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.memories = [
            Memory("a:0", "Museum tickets", "Sam", order=0),
            Memory("a:1", "Museum hours", "Lee", order=1),
            Memory("b:0", "Tickets for Saturday", "Sam", order=2),
            Memory("b:1", "Bring water", "Lee", order=3),
            Memory("c:0", "Saturday forecast", "Sam", order=4),
        ]
        self.emb = np.eye(len(self.memories))
        self.index = Index(self.memories, self.emb)

    def test_typed_edges(self):
        graph = Hypergraph.build(self.memories, self.emb, topic_max=2)
        self.assertEqual({kind for kind, _ in graph.edges}, {"CONTEXT", "LINK", "PERSON", "TOPIC"})
        self.assertIn(("TOPIC", ("a:0", "b:0")), graph.edges)
        for kind, ids in graph.edges:
            nodes = [graph.nodes[i] for i in ids]
            sessions = {m.session for m in nodes}
            if kind == "CONTEXT":
                self.assertEqual(len(sessions), 1)
            if kind in ("LINK", "PERSON"):
                self.assertNotIn(nodes[0].session, {m.session for m in nodes[1:]})
            if kind == "PERSON":
                self.assertEqual(len({m.speaker for m in nodes}), 1)
            if kind == "TOPIC":
                self.assertEqual(len(sessions), 2)
                self.assertEqual(len(nodes), 2)

    def test_pairs_follow_time_and_deduplicate_within_type(self):
        graph = Hypergraph(self.memories)
        graph.add("LINK", ["c:0", "a:0", "b:0"])
        graph.add("LINK", ["b:0", "a:0"])
        graph.add("PERSON", ["a:0", "b:0"])
        self.assertCountEqual(
            graph.as_pairs().edges,
            [
                ("LINK", ("a:0", "b:0")),
                ("LINK", ("b:0", "c:0")),
                ("PERSON", ("a:0", "b:0")),
            ],
        )

    def test_expansion_scores_each_candidate_once_within_one_hop(self):
        graph = Hypergraph(self.memories)
        graph.add("CONTEXT", ["a:0", "a:1"])
        graph.add("LINK", ["a:0", "b:0", "b:1"])
        graph.add("TOPIC", ["a:0", "b:0"])
        graph.add("TOPIC", ["b:0", "c:0"])
        for cap, expected in [(0, []), (1, ["b:0"]), (5, ["b:0", "b:1"])]:
            with self.subTest(expand_cap=cap):
                calls = []

                def score(ids, calls=calls):
                    calls.extend(ids)
                    return {i: float(i == "a:0") for i in ids}

                cfg = Config(k0=2, n_seeds=1, expand_cap=cap, graph_recall=False)
                selector = Selector(self.memories, self.index, lambda i: 1, cfg, graph)
                result = selector.select("Museum", self.emb[0], score)
                self.assertEqual(result.seeds, ["a:0"])
                self.assertCountEqual(calls, ["a:0", "a:1"] + expected)
                self.assertCountEqual(result.scored, calls)
                self.assertNotIn("c:0", result.chosen)

    def test_packing_skips_items_that_do_not_fit(self):
        costs = {"a:0": 9, "a:1": 5, "b:0": 4, "b:1": 3, "c:0": 1}
        cfg = Config(token_budget=8, use_graph=False)
        selector = Selector(self.memories, self.index, costs.__getitem__, cfg)
        self.assertEqual(selector.pack(self.index.ids), ["a:1", "b:1"])
        self.assertEqual(selector.pack(self.index.ids, max_memories=1), ["a:1"])
        self.assertEqual(selector.pack(self.index.ids, max_memories=0), [])

    def test_opposite_vectors_give_a_finite_edge_score(self):
        vectors = np.array([[1.0, 0.0], [-1.0, 0.0]])
        index = Index(self.memories[:2], vectors)
        graph = Hypergraph.build(self.memories[:2], vectors)
        edges = index.edge_indexes(graph, ["CONTEXT"])
        _, scores = edges["CONTEXT"].scores("Museum", vectors[0])
        np.testing.assert_array_equal(scores, [0.0])
