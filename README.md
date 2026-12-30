# HyperAct

> [!NOTE]
> **Frozen data release.** [Act Benchmarks](benchmarks/README.md) contains **5,287 questions**, their full histories and references, and a [five-run scorer](evaluation/README.md). [HyperAct Training](training/README.md) includes 15,000 core samples, 14,000 additional samples for training on higher-order dependencies, and 6,000 optional samples with activated context.
>
> Thank you for your interest in HyperAct!
> We appreciate your patience and wish you all a Happy New Year in advance! 🎉

## Test sets and reference answers

| Benchmark | Questions | Messages | Answer keys |
| --- | ---: | ---: | --- |
| [LoCoMo+-Act](benchmarks/inputs/locomo_plus_act.jsonl) | 2,387 | 5,817 | [2,070 answers and 317 rubrics](benchmarks/references/locomo_plus_act.jsonl) |
| [EverMemBench-Act](benchmarks/inputs/evermembench_act.jsonl) | 2,400 | 41,960 | [2,400 answers](benchmarks/references/evermembench_act.jsonl) |
| [LongMemEval-Act](benchmarks/inputs/longmemeval_act.jsonl) | 500 | 220,313 | [500 answers](benchmarks/references/longmemeval_act.jsonl) |
| **Total** | **5,287** | **268,090** | **5,287 records** |

Use `history_id` to find the [conversation](benchmarks/contexts) and `qid` to match each question to its [reference](benchmarks/references). See the [scoring guide](evaluation/README.md) for the five-run voting rules and examples.

## Verify the data

Run these commands from the repository root with Python 3.10 or later.

```bash
python training/validate.py
python benchmarks/prepare.py --check
```

## Meeting in Montreal

**Yongyi Han** of Beijing University of Technology is the corresponding author of the HyperAct paper. She is currently applying for a Canadian visa to attend the conference in Montreal and looks forward to meeting you there to discuss HyperAct and exchange ideas.

For more details about HyperAct or to arrange a meeting in advance, please contact Yongyi Han at [yongyihan@emails.bjut.edu.cn](mailto:yongyihan@emails.bjut.edu.cn) or call **+86 185 1160 1531**.

## Which memories change the answer?

Imagine asking your assistant to plan your first morning in Tokyo. It remembers the bookstore you saved in Jinbocho and suggests leaving at 9 a.m. But you once mentioned that you prefer to head out after 10 a.m. on vacation. Remembering both details moves the suggested departure to 10:30.

HyperAct helps a small language model running on a PC find the memories it needs to answer a particular question, even when those memories appear in separate conversations.

<details>
<summary>Figure 1. Explore four examples from the paper</summary>

![Four examples show how a departure preference, a pending quote, a scheduling conflict, and a past quiz change an assistant's advice.](figures/memory-examples.png)

*In panel B, the assistant overlooks M4 (red stripes) and suggests checking costs before Daniel sends his quotes. In panel C, it remembers M4 (green stripes) but misses M5, the exam that rules out a 10 a.m. meeting.*

</details>

## What happens when plans change?

![HyperAct selects memories to answer a question about a family's Saturday plans. The diagram shows how the model scores candidate memories and chooses which ones to include in the prompt.](figures/hyperact-overview.png)

*Figure 2. A family switches from the zoo to the science museum when the forecast calls for rain. Later, they cancel the outing because their child has a fever. When someone asks about Saturday's plans, HyperAct helps the assistant recall both the cancellation and its cause.*

## Results reported in the paper

We evaluated four local language models on three adapted benchmarks, LoCoMo+-Act, LongMemEval-Act, and EverMemBench-Act. Across all 12 combinations in Table 1, HyperAct scored 3.00, 10.87, and 14.82 percentage points higher on average than [ARTEM (AAAI 2026)](https://doi.org/10.1609/aaai.v40i30.39773), [H²Memory (AAAI 2026)](https://doi.org/10.1609/aaai.v40i37.40385), and [Cog-RAG (AAAI 2026)](https://doi.org/10.1609/aaai.v40i37.40363), respectively.

<a name="references"></a>

<details>
<summary><strong>References</strong></summary>

1. Cassandra Hui-Ming Tan, Budhitama Subagdja, and Ah-Hwee Tan (2026). [ARTEM: Enhancing Large Language Model Agents with Spatial-Temporal Episodic Memory](https://doi.org/10.1609/aaai.v40i30.39773). *Proceedings of the AAAI Conference on Artificial Intelligence*, 40(30), 25753–25760.
2. Zhaopei Huang et al. (2026). [Mem-PAL: Towards Memory-based Personalized Dialogue Assistants for Long-term User-Agent Interaction](https://doi.org/10.1609/aaai.v40i37.40385). *Proceedings of the AAAI Conference on Artificial Intelligence*, 40(37), 31229–31237.
3. Hao Hu et al. (2026). [Cog-RAG: Cognitive-Inspired Dual-Hypergraph with Theme Alignment Retrieval-Augmented Generation](https://doi.org/10.1609/aaai.v40i37.40363). *Proceedings of the AAAI Conference on Artificial Intelligence*, 40(37), 31032–31040.
4. Yifei Li et al. (2026). [Locomo-Plus: Beyond-Factual Cognitive Memory Evaluation Framework for LLM Agents](https://aclanthology.org/2026.acl-long.1150/). *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 25085–25100.
5. Di Wu et al. (2025). [LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html). *The Thirteenth International Conference on Learning Representations*.
6. Chuanrui Hu et al. (2026). [Evaluating Long-Horizon Memory for Multi-Party Collaborative Dialogues](https://arxiv.org/abs/2602.01313). *arXiv:2602.01313*.

</details>
