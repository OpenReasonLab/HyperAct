import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

SIZES = {"locomo_plus_act": 2387, "evermembench_act": 2400, "longmemeval_act": 500}
PARTIAL = {"single-hop", "multi-hop", "commonsense"}
CATEGORIES = {
    "locomo_plus_act": PARTIAL | {"temporal", "adversarial", "cognitive"},
    "evermembench_act": {"multiple-choice", "open-ended"},
}
RUNS = 5


def unique_fields(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError(f"Duplicate JSON key {key!r}")
        row[key] = value
    return row


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            location = f"{path}:{number}"
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
            except ValueError as error:
                raise ValueError(f"{location}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            qid = row.get("qid")
            if not isinstance(qid, str) or not qid or qid.strip() != qid:
                raise ValueError(
                    f"{location}: expected a nonempty string qid without surrounding spaces"
                )
            yield location, row


def option(value):
    if not isinstance(value, str) or not re.fullmatch("[A-Za-z]", value.strip()):
        raise ValueError("Expected one option letter")
    return value.strip().upper()


def load_questions(directory):
    questions = {}
    for name, expected in SIZES.items():
        path = directory / f"{name}.jsonl"
        count = 0
        for location, row in rows(path):
            key = name, row["qid"]
            if key in questions:
                raise ValueError(f"{location}: duplicate qid {key[1]!r}")
            category = row.get("category")
            if not isinstance(category, str) or not category.strip():
                raise ValueError(f"{location}: missing category")
            if name in CATEGORIES and category not in CATEGORIES[name]:
                raise ValueError(f"{location}: unknown category {category!r} for {name}")
            answer = None
            if name == "evermembench_act" and category == "multiple-choice":
                try:
                    answer = option(row.get("answer"))
                except ValueError as error:
                    raise ValueError(f"{location}: invalid reference answer. {error}") from error
            questions[key] = category, answer
            count += 1
        if count != expected:
            raise ValueError(f"{path}: expected {expected} questions, found {count}")
    return questions


def grade(value, allowed):
    if type(value) not in (int, float) or value not in allowed:
        raise ValueError(f"Expected a numeric grade in {allowed}, got {value!r}")
    return value


def score_item(name, category, answer, row):
    if name == "evermembench_act" and category == "multiple-choice":
        predictions = row.get("predictions")
        if (
            "scores" in row
            or "tie_break" in row
            or not isinstance(predictions, list)
            or len(predictions) != RUNS
        ):
            raise ValueError(
                "Multiple-choice questions require five predictions and no judge scores or tie_break"
            )
        matches = [int(option(prediction) == answer) for prediction in predictions]
        return int(sum(matches) > RUNS // 2), matches

    pairs = row.get("scores")
    if "predictions" in row or not isinstance(pairs, list) or len(pairs) != RUNS:
        raise ValueError("Expected five pairs of judge scores and no predictions")
    allowed = (0, 0.5, 1) if name == "locomo_plus_act" and category in PARTIAL else (0, 1)
    votes = Counter()
    runs = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Each run requires exactly two judge scores")
        first, second = (grade(value, allowed) for value in pair)
        votes.update((first, second))
        runs.append((first + second) / 2)
    peak = max(votes.values())
    leaders = sorted(value for value, count in votes.items() if count == peak)
    if len(leaders) == 1:
        if "tie_break" in row:
            raise ValueError("Only tied modes can have a tie_break")
        return leaders[0], runs
    if "tie_break" not in row:
        raise ValueError(f"Tied modes {leaders}. Adjudicate the tie and supply tie_break on this row")
    return grade(row["tie_break"], leaders), runs


def summary(score, runs):
    return {"score": score, "std": statistics.stdev(runs), "runs": runs}


def evaluate(directory, judgments):
    pending = load_questions(directory)
    totals = {name: 0 for name in SIZES}
    run_totals = {name: [0] * RUNS for name in SIZES}
    adjudications = Counter()
    seen = set()
    for location, row in rows(judgments):
        name = row.get("dataset")
        if not isinstance(name, str) or name not in SIZES:
            raise ValueError(f"{location}: unknown dataset {name!r}")
        key = name, row["qid"]
        if key in seen:
            raise ValueError(f"{location}: duplicate judgment for {key}")
        if key not in pending:
            raise ValueError(f"{location}: unknown question {key}")
        seen.add(key)
        category, answer = pending.pop(key)
        try:
            final, runs = score_item(name, category, answer, row)
        except ValueError as error:
            raise ValueError(f"{location}: {key}: {error}") from error
        totals[name] += final
        adjudications[name] += int("tie_break" in row)
        for index, score in enumerate(runs):
            run_totals[name][index] += score
    if pending:
        raise ValueError(
            f"Missing judgments for {len(pending)} questions, including {next(iter(pending))}"
        )

    datasets = {}
    for name, size in SIZES.items():
        runs = [100 * value / size for value in run_totals[name]]
        datasets[name] = {
            "questions": size,
            "adjudicated_ties": adjudications[name],
            **summary(100 * totals[name] / size, runs),
        }
    macro = statistics.mean(dataset["score"] for dataset in datasets.values())
    macro_runs = [
        statistics.mean(dataset["runs"][i] for dataset in datasets.values()) for i in range(RUNS)
    ]
    return {"datasets": datasets, "average": summary(macro, macro_runs)}


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate five runs across the three HyperAct benchmarks."
    )
    parser.add_argument(
        "--benchmarks", type=Path, required=True, help="Directory of benchmark JSONL files"
    )
    parser.add_argument("--judgments", type=Path, required=True, help="One JSONL row per question")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of standard output")
    args = parser.parse_args()
    try:
        if args.output:
            inputs = [args.judgments, *(args.benchmarks / f"{name}.jsonl" for name in SIZES)]
            if any(path.resolve() == args.output.resolve() for path in inputs):
                raise ValueError("The output path must differ from every input path")
        report = json.dumps(evaluate(args.benchmarks, args.judgments), indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
