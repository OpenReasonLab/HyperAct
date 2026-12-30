# HyperAct Training

The [data directory](data) contains 14 JSONL files. The [manifest](manifest.json) lists file sizes, row counts and SHA-256 checksums.

| Split | Candidate rows | Positive | Negative | Question groups |
| --- | ---: | ---: | ---: | ---: |
| [Core training](data/core/train.jsonl) | 15,000 | 10,000 | 5,000 | 5,000 |
| [Higher-order training](data/high_order/train_high_order.jsonl) | 14,000 | 8,000 | 6,000 | 3,490 |
| [Optional activated context](data/optional/train_linked.jsonl) | 6,000 | 3,400 | 2,600 | 3,152 |
| [Core validation](data/core/val.jsonl) | 11,795 | 1,135 | 10,660 | 600 |
| [Higher-order validation](data/high_order/val_high_order.jsonl) | 8,058 | 1,319 | 6,739 | 417 |

## Training and validation

The optional split includes previously activated memories.

Use only `instruction`, `input` and `response` as classifier inputs. The response field holds a candidate memory. The target is `label`, with 1 for useful and 0 for irrelevant. Keep identifiers, relation types, difficulty and sampling metadata out of the prompt. Preserve the supplied user-level splits and group candidates by `group_id` for ranking.

The [417 validation questions](data/high_order/questions_high_order_val.jsonl) refer to the [memory records](data/memory_store). Of these, 327 have at least three labeled memories. Some validation items have incomplete answer text. These internal validation records are separate from the [three evaluation benchmarks](../benchmarks/README.md).

## Verify the files

From the repository root, run the following with Python 3.10 or later.

```bash
python training/validate.py
```

The check verifies the frozen files, membership and timestamps of candidate memories, group and label counts, user separation and consistency between higher-order validation labels and evidence IDs.
