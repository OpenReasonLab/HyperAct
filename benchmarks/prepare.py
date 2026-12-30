import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
SIZES = {"locomo_plus_act": 2387, "evermembench_act": 2400, "longmemeval_act": 500}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_rows(path, digest):
    content = path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == digest, f"Checksum mismatch for {path}")
    return [json.loads(line) for line in content.splitlines()]


def process(name, spec, seen, out):
    filename = name + ".jsonl"
    questions = read_rows(ROOT / filename, spec["questions_sha256"])
    inputs = read_rows(ROOT / "inputs" / filename, spec["inputs_sha256"])
    refs = read_rows(ROOT / "references" / filename, spec["references_sha256"])
    require(len(questions) == SIZES[name] == spec["questions"], f"Incorrect size for {name}")
    require(Counter(q["category"] for q in questions) == spec["categories"], name)
    pending = defaultdict(list)
    rubrics = 0
    for q, prompt, ref in zip(questions, inputs, refs, strict=True):
        key = q["qid"]
        require(key and key not in seen and q["question"].strip(), f"Invalid question {key}")
        seen.add(key)
        fields = ("qid", "history_id", "question", "time", "speaker", "options")
        require(prompt == {k: q[k] for k in fields if q.get(k) is not None}, f"Input mismatch for {key}")
        for field in ("qid", "history_id", "category", "answer", "evidence", "rubric", "relation"):
            require(q.get(field) == ref.get(field), f"Reference mismatch for {key} in {field}")
        if q["answer"] is None:
            rubrics += 1
            require(q["category"] == "cognitive" and q["rubric"] and len(q["evidence"]) == 2, key)
        else:
            require(isinstance(q["answer"], str) and q["answer"].strip(), key)
        if q["category"] == "multiple-choice":
            require(q["options"][q["answer"]] == ref["answer_text"], key)
        pending[q["history_id"]].append((q, ref))
    require(rubrics == spec["rubric_only"], f"Incorrect rubric count for {name}")
    destination = (out / "contexts" / filename).open("xb") if out else nullcontext(None)
    digest = hashlib.sha256()
    histories = messages = links = 0
    with destination as stream:
        for part in spec["parts"]:
            path = ROOT / part["path"]
            part_hash = hashlib.sha256()
            with path.open("rb") as source:
                for raw in source:
                    digest.update(raw)
                    part_hash.update(raw)
                    if stream is not None:
                        stream.write(raw)
                    row = json.loads(raw)
                    hid = row["history_id"]
                    require(hid in pending, f"Unreferenced or repeated history {hid}")
                    turns = row["memories"]
                    index = {m["id"]: m for m in turns}
                    require(len(index) == len(turns) > 0, f"Missing or repeated turns for {hid}")
                    require(all(m["text"].strip() for m in turns), f"Empty message in {hid}")
                    require(all(a["order"] <= b["order"] for a, b in zip(turns, turns[1:])), hid)
                    histories += 1
                    messages += len(turns)
                    for q, ref in pending.pop(hid):
                        require(set(q["evidence"]) <= index.keys(), f"Missing evidence for {q['qid']}")
                        links += len(q["evidence"])
                        if q["answer"] is None:
                            require(ref["cue_turns"] == [index[i] for i in q["evidence"]], q["qid"])
            require(part_hash.hexdigest() == part["sha256"], f"Checksum mismatch for {path}")
    require(not pending, f"Missing histories for {name}")
    require(digest.hexdigest() == spec["contexts_sha256"], f"Full history mismatch for {name}")
    require((histories, messages, links) == (spec["histories"], spec["messages"], spec["evidence_links"]), name)
    if out:
        shutil.copyfile(ROOT / filename, out / filename)
    print(f"{name}  {len(questions):,} questions, {histories:,} histories, {messages:,} messages")


def run(out=None):
    specs = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["datasets"]
    require(specs.keys() == SIZES.keys(), "Unexpected dataset list")
    if out:
        (out / "contexts").mkdir(parents=True)
    seen = set()
    for name in SIZES:
        process(name, specs[name], seen, out)
    print(f"Verified all {len(seen):,} questions and associated histories offline.")


def main():
    parser = argparse.ArgumentParser(description="Verify or assemble the frozen Act benchmarks offline.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate the frozen files without writing anything.")
    mode.add_argument("--out", type=Path, help="Choose a new output directory instead of benchmarks/prepared.")
    args = parser.parse_args()
    if args.check:
        run()
        return
    out = args.out or ROOT / "prepared"
    if out.exists():
        parser.error("Output already exists. Use --check or choose an unused --out directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as directory:
        build = Path(directory) / "prepared"
        run(build)
        build.rename(out)
    print(f"Saved the three question files and three complete history files in {out}")


if __name__ == "__main__":
    main()
