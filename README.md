# HyperAct

**Hypergraph-Guided Efficient Personal Memory Activation via Hidden-State Utility Scoring for AI PCs**<br>
Diandong Liu, Jinyao He, and Yongyi Han

> [!NOTE]
> We have released **4 of the 5 modules (80%)** in our memory selection experiment. These cover hypergraph construction, retrieval, hidden-state utility scoring, and memory selection. The benchmark evaluation module is still pending. [Try the demo](hyperselect/README.md) with just NumPy.
>
> **Around New Year 2027**, we plan to publish the applicable open-source licenses and explain how to obtain the full training set.
>
> Thank you for your interest in HyperAct!
> We appreciate your patience and wish you all a Merry Christmas in advance! 🎄

## Meeting in Montreal

**Yongyi Han**, the corresponding author, is currently applying for a Canadian visa to attend the conference in Montreal and looks forward to meeting you there.

To discuss HyperAct or arrange a meeting in advance, please email [yongyihan@emails.bjut.edu.cn](mailto:yongyihan@emails.bjut.edu.cn) or call **+86 185 1160 1531**.

## Which memories change the answer?

Imagine asking your assistant to plan your first morning in Tokyo. It remembers the bookstore you saved in Jinbocho and suggests leaving at 9 a.m. But you once mentioned that you prefer to head out after 10 a.m. on vacation. Remembering both details moves the suggested departure to 10:30.

HyperAct helps a small language model running on a PC find the memories it needs to answer a particular question, even when those memories appear in separate conversations.

<details>
<summary>Figure 1. Explore four examples from the paper</summary>

![Four examples show how a departure preference, a pending quote, a scheduling conflict, and a past quiz change an assistant's advice.](figures/memory-examples.png)

</details>

## How HyperAct works

![HyperAct trains a scorer offline, then uses it to select and expand a set of connected memories for a local language model.](figures/hyperact-overview.png)

*Figure 2. A family's Saturday plans change twice. The final answer reflects the cancellation and explains why the family called off the outing.*

1. **Connect related memories.** A versioned hypergraph links user states, events, intentions, and dependencies as plans change.
2. **Score each candidate.** A lightweight convolutional neural network trained for the local model reads its hidden states to estimate how useful each memory is for the current question.
3. **Expand the search by one hop.** HyperAct visits the immediate neighbors of the highest-scoring memories, scores the new candidates, and selects the most useful memories that fit the token budget.

A hypergraph's main advantage over a pairwise graph is that a single hyperedge can link many related memory nodes, letting HyperAct use hidden-state utility scores to efficiently select useful memories and skip entire groups of irrelevant nodes.

## Results

We evaluated four local language models on three adapted benchmarks, LoCoMo+-Act, LongMemEval-Act, and EverMemBench-Act. Across all 12 combinations, HyperAct scored **3.00 percentage points higher** on average than ARTEM while using **51.3% fewer memory tokens** in the final prompt (Table 1).

The token count covers only the memories passed to the model for answer generation. Scoring each candidate requires a separate forward pass.
