# Memory selection with HyperAct

This experiment takes a question and a history of messages and selects memories that fit a prompt budget. It stops before answer generation. The answer scores in the [paper overview](../README.md#results) come from a separate evaluation.

## Run the example

Use Python 3.10 or later. From the repository root, run these commands in a virtual environment.

```bash
python -m pip install "numpy>=1.26"
python demo.py
```

The [example](../examples/pottery.json) contains seven fictional messages. The initial search finds the studio location. One hop through the graph brings in the packing list and a message about piano practice. Ranking keeps the two messages that answer the question.

```text
Where is my pottery class and what should I bring?
Scoring mode: recorded scores
Initial recall: art:1
New candidates after one hop: art:2, music:2
Selected memories (43/48 tokens):
  art:1  My pottery class meets at Willow Studio.
  art:2  The instructor asked us to bring an apron and a towel.
```

The [demo](../demo.py) builds the graph and runs retrieval, expansion, ranking, and budget selection locally. It uses normalized word counts as vectors. We recorded the utility scores and token counts for this question with a trained scorer and the first 20 layers of SmolLM2-135M-Instruct. Changing the question or messages requires fresh scores. The token budget counts the full formatted memories, including time and speaker.

## What's included

The 80% figure counts the five functional modules in `hyperselect`. It excludes the package initializer, scripts, data, and weights.

| Module | Role |
| --- | --- |
| [graph.py](graph.py) | Groups messages by conversation window, cross-session similarity, speaker, and topic. Supports one-hop expansion and a pairwise comparison. |
| [recall.py](recall.py) | Combines BM25 and cosine rankings for individual memories and each type of hyperedge. |
| [scorer.py](scorer.py) | Defines the scoring prompt, extracts hidden states, fits per-layer PCA projections, and trains and applies a convolutional classifier. |
| [selector.py](selector.py) | Chooses seeds, scores new neighbors, combines utility with retrieval rank, and packs the final context. |
| `bench.py` (pending) | Loads benchmark histories and splits and measures evidence coverage. |

The [experiment configuration](../configs/best.json) retrieves 30 candidates, picks 5 seeds, and scores up to 10 new neighbors. It keeps at most 20 memories within 2,048 tokens. The small example uses one initial candidate, one seed, up to two new neighbors, and a limit of two memories within 48 tokens.

## Use your own memories

1. Create a `Memory` for each message. Use a unique ID such as `session1:3`. The part before the last colon identifies the session. Set `order` to reflect chronology.
2. Build an `Index` with one unit vector per memory in the same order. Encode the question in the same vector space.
3. Pass a token-counting function and a `Config` to `Selector`. Call `select(question, query_vector, score)` with a function that maps the requested IDs to utility scores. Higher scores indicate more useful memories.
4. Read `result.chosen` for the selected IDs. Inspect `recalled`, `seeds`, `scored`, and `ranked` to trace how each candidate entered the result.

## Run the neural scorer

The public release excludes training data, benchmark files, pretrained models, and trained checkpoints. If you already have a local SmolLM2-135M-Instruct directory and a matching scorer checkpoint, you can recompute the example scores on CPU.

```bash
python -m pip install -r requirements.txt
python demo.py --model-dir models/smollm2-135m-instruct --checkpoint checkpoints/scorer.safetensors
```

The model directory must contain `config.json`, `tokenizer.json`, and `model.safetensors`. The checkpoint must contain the PCA projections and CNN weights trained for the same backbone and layer count. The optional `HFBackbone` adapter requires `transformers` and a scorer trained for the chosen model.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The selection tests require only NumPy. Installing the full requirements also enables the scorer tests, which train a small network on synthetic features and verify that saving and reloading it preserves its scores.
