import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from hyperselect.graph import Memory
from hyperselect.recall import Index, words
from hyperselect.selector import Config, Selector

ROOT = Path(__file__).resolve().parent


def term_vectors(texts):
    counts = [Counter(words(text)) for text in texts]
    vocabulary = sorted(set().union(*counts))
    rows = np.array([[row[word] for word in vocabulary] for row in counts], dtype=np.float32)
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-9)


def live_callbacks(model_dir, checkpoint, question, nodes, index):
    from hyperselect.scorer import Reader, Scorer, SmolBackbone

    reader = Reader(model_dir, smol=True)
    scorer = Scorer.load(checkpoint, SmolBackbone(model_dir), reader)

    def score(ids):
        scores = scorer(question, [nodes[i] for i in ids], index.bm25)
        return dict(zip(ids, map(float, scores), strict=True))

    def count(memory_id):
        return reader.count(nodes[memory_id].render())

    return score, count


def main():
    parser = argparse.ArgumentParser(description="Select memories for a question about a pottery class.")
    parser.add_argument("--model-dir", type=Path, help="Local SmolLM2-135M-Instruct directory")
    parser.add_argument(
        "--checkpoint", type=Path, help="Matching PCA and CNN scorer in safetensors format"
    )
    args = parser.parse_args()
    if bool(args.model_dir) != bool(args.checkpoint):
        parser.error("Provide both --model-dir and --checkpoint, or omit both to use recorded scores.")

    example = json.loads((ROOT / "examples" / "pottery.json").read_text(encoding="utf-8"))
    question = example["question"]
    memories = [Memory(**row) for row in example["memories"]]
    nodes = {m.id: m for m in memories}
    vectors = term_vectors([m.text for m in memories] + [question])
    index = Index(memories, vectors[:-1])
    config = Config.load(
        ROOT / "configs" / "best.json", k0=1, n_seeds=1, expand_cap=2, max_memories=2, token_budget=48
    )

    if args.model_dir:
        score, count = live_callbacks(args.model_dir, args.checkpoint, question, nodes, index)
    else:

        def score(ids):
            return {i: example["utility"][i] for i in ids}

        count = example["tokens"].__getitem__

    selector = Selector(memories, index, count, config)
    result = selector.select(question, vectors[-1], score)
    added = [i for i in result.scored if i not in result.recalled]
    used = sum(count(i) for i in result.chosen)
    print(question)
    print("Scoring mode:", "local model" if args.model_dir else "recorded scores")
    print("Initial recall:", ", ".join(result.recalled))
    print("New candidates after one hop:", ", ".join(added))
    print(f"Selected memories ({used}/{config.token_budget} tokens):")
    for i in result.chosen:
        print(f"  {i}  {nodes[i].text}")


if __name__ == "__main__":
    main()
