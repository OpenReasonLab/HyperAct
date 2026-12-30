# Act Benchmarks

This frozen evaluation set includes 5,287 English questions, 523 complete histories and 268,090 messages. All files are local.

| Complete records | Questions | Conversation files |
| --- | ---: | --- |
| [LoCoMo+-Act](locomo_plus_act.jsonl) | 2,387 | [18 histories](contexts/locomo_plus_act) |
| [EverMemBench-Act](evermembench_act.jsonl) | 2,400 | [5 histories](contexts/evermembench_act) |
| [LongMemEval-Act](longmemeval_act.jsonl) | 500 | [500 histories](contexts/longmemeval_act) |
| **Total** | **5,287** | **523 histories** |

LoCoMo+-Act includes 597 cognitive questions (25.01%). EverMemBench-Act includes 1,638 multiple-choice and 762 open-ended questions. Each LongMemEval-Act question has its own history.

## Reading the data

All JSONL files use UTF-8 and contain one JSON object per line. The three files in this directory are the canonical records. The [manifest](manifest.json) lists the original SHA-256 checksums, question counts, category counts and ordered history parts.

1. Read one row from [inputs](inputs). Each row includes the question, `qid`, `history_id` and applicable speaker, time and option fields. Use the IDs for lookup only.
2. Find `history_id` in the matching dataset under [contexts](contexts). Read the `part-*.jsonl` files in filename order. Each line is one complete conversation. No history spans two files. Within a history, `memories` gives message IDs, text, speaker, time and numeric order. Preserve that order and use neutral message positions when prompting.
3. Match the generated answer to [references](references) by dataset and `qid`. The reference files contain answer keys, evidence IDs and applicable rubrics. Multiple-choice keys include the option letter and its text. Evidence IDs are local to the corresponding history. Keep all labels, rubrics and evidence metadata out of the model prompt.
4. Record the judgments using the [five-run scoring guide](../evaluation/README.md).

## Offline verification

Run from the repository root with Python 3.10 or later. No model, external download or dependency installation is required.

```bash
python benchmarks/prepare.py --check
```

For loaders that expect one complete history file per benchmark, run the following optional command. It writes the three question files and their matching `contexts/*.jsonl` files into a new `benchmarks/prepared/` directory. Use `--out` for another destination.

```bash
python benchmarks/prepare.py
```

## Reading references

Of the 5,287 questions, 4,970 contain a reference string, including option letters and abstention guidance. The remaining 317 LoCoMo-Plus items have no single canonical response. Each preserves `answer: null`, the scoring rubric, the relation and two cue turns. Award 1 for a response that uses the relevant earlier context naturally and consistently, or 0 otherwise.

For adversarial questions, judge whether the response rejects or corrects an unsupported premise. LoCoMo commonsense items `LQ0563` and `LQ1202` have reference answers without annotated evidence IDs. LongMemEval includes 30 intentional abstentions with no supporting turn.
