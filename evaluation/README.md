# Five-run answer scoring

Use Python 3.10 or later from the repository root. The [frozen question files](../benchmarks/README.md) are ready to use. The script aggregates existing judgments without calling a model or sending data to an external service.

```bash
python evaluation/score.py --benchmarks benchmarks --judgments votes.jsonl --output scores.json
```

## Recording results

1. Use the [question inputs](../benchmarks/inputs) and [histories](../benchmarks/contexts) for five runs. Keep the run order consistent across all three datasets.
2. Create `votes.jsonl` in the repository root. Record all 5,287 questions using the [examples below](#judgment-file). For each question, copy the `qid` from the input file and use its filename without `.jsonl` as the dataset name.
3. For 1,638 multiple-choice questions, enter five predicted option letters. For the other 3,649 questions, have **GPT-4o** and **Gemini 3.5 Flash** independently evaluate each run against the [references](../benchmarks/references). This gives five pairs of grades per question. For questions with a rubric, give both judges the rubric and the two recorded cue turns.
4. Run the command above. The scorer checks option letters, aggregates grades and reports the score, sample standard deviation, five run scores and tie count. It accepts completed votes and predictions. It does not generate answers or call model judges.

## Judgment file

Supply one JSON object per line for every question. Use the dataset filename without `.jsonl` and copy the exact `qid`. Keep the same run order across all datasets. The following examples illustrate the input format with fictional IDs and grades.

```jsonl
{"dataset":"locomo_plus_act","qid":"example-a","scores":[[1,0.5],[1,1],[0.5,0],[1,1],[0,1]]}
{"dataset":"evermembench_act","qid":"example-b","predictions":["A","B","A","A","C"]}
{"dataset":"longmemeval_act","qid":"example-c","scores":[[1,0],[1,1],[1,0],[0,0],[0,1]],"tie_break":1}
```

* For judged responses, each inner pair contains two independent numeric judgments for a single run. Only LoCoMo+-Act single-hop, multi-hop and commonsense questions allow 0, 0.5 or 1. All other judged questions allow 0 or 1.
* For EverMemBench-Act multiple-choice questions, enter five option letters. The scorer trims whitespace and ignores letter case. Each prediction earns one point if it matches the reference and zero otherwise.
* The scorer rejects missing or duplicate rows, unknown IDs, invalid grades and malformed runs.

## Aggregation

1. For judged questions, use the most frequent grade across all ten votes. A unique plurality is sufficient. If several grades tie for first place, the script requests an explicit `tie_break` chosen from the tied grades. Adjudicate the response against the reference before supplying it. The report counts these decisions.
2. For multiple choice, award one point when at least three of the five predictions match the correct option. Otherwise award zero.
3. Compute each dataset's main score as 100 times the sum of its final question grades divided by its question count. Keep full precision until display.
4. Compute `average.score` as the arithmetic mean of the three dataset scores. Each dataset carries one third of the weight.
5. For variability, average the two judgments within each run on each judged item. Use the single correctness indicator for each multiple-choice item. Convert each run to a dataset percentage. Report the sample standard deviation of those five percentages with denominator 4. For `average.std`, first average the three dataset percentages at each run index, then take the sample standard deviation of the five means.

The main score comes from per-question voting. The five `runs` and their `std` describe variability only. Present `score ± std` in percentage points. The explicit tie procedure and sample standard deviation are conventions for this edition.

To run the scoring tests, including a test covering all 5,287 questions, use the following command.

```bash
python -m unittest discover -s tests -p test_evaluation.py -v
```
