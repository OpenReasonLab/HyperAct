import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS = {
    "core/train": ("core_train", 5000, 10000, 5000),
    "core/val": ("core_val", 600, 1135, 10660),
    "high_order/train_high_order": ("high_order_train", 3490, 8000, 6000),
    "high_order/val_high_order": ("high_order_val", 417, 1319, 6739),
    "optional/train_linked": ("high_order_train", 3152, 3400, 2600),
}
QUESTIONS = "high_order/questions_high_order_val"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files():
    paths = set(SPLITS) | {QUESTIONS}
    for store, *_ in SPLITS.values():
        paths.update(f"memory_store/{kind}_{store}" for kind in ("memories", "hyperedges"))
    expected = {f"data/{path}.jsonl" for path in paths}
    files = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["files"]
    check(len(files) == len(expected) and {f["path"] for f in files} == expected, "Unexpected manifest")
    actual = {path.relative_to(ROOT).as_posix() for path in DATA.rglob("*.jsonl")}
    check(actual == expected, f"Missing or extra data files: {sorted(actual ^ expected)}")
    for entry in files:
        path = entry["path"]
        raw = (ROOT / path).read_bytes()
        check(len(raw) == entry["bytes"], f"Size mismatch: {path}")
        check(hashlib.sha256(raw).hexdigest() == entry["sha256"], f"SHA-256 mismatch: {path}")
        check(len(raw.splitlines()) == entry["rows"], f"Row count mismatch: {path}")
    print(f"Verified sizes, SHA-256 and row counts for {len(files)} files.")


def rows(name):
    with (DATA / f"{name}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def indexed(name, key):
    lookup = {}
    for row in rows(name):
        value = row[key]
        check(value and value not in lookup, f"Duplicate or empty {key} in {name}: {value}")
        lookup[value] = row
    return lookup


def render(memory):
    channel = f"[{memory['group']}] " if memory["group"] else ""
    return f"[{memory['time']}] {channel}{memory['speaker']}: {memory['text']}"


def verify_store(store):
    memories = indexed(f"memory_store/memories_{store}", "memory_id")
    edges = indexed(f"memory_store/hyperedges_{store}", "edge_id")
    for key, edge in edges.items():
        members = edge["members"]
        check(len(members) == len(set(members)) >= 2, f"Invalid members in {key}")
        check(all(memories[i]["user_id"] == edge["user_id"] for i in members), f"Invalid owner in {key}")
    return memories


def verify_split(name, memories, expected):
    groups = {}
    candidates = defaultdict(set)
    positives = defaultdict(set)
    ids = set()
    for row in rows(name):
        key, group, user, mid = (row[k] for k in ("id", "group_id", "user_id", "memory_id"))
        check(key not in ids and mid not in candidates[group], f"Duplicate candidate: {key}")
        ids.add(key)
        candidates[group].add(mid)
        identity = (user, row["input"], row["query_time"], row.get("order"))
        check(group and groups.setdefault(group, identity) == identity, f"Group mismatch: {group}")
        label = row["label"]
        check(type(label) is int and label in (0, 1), f"Invalid label: {key}")
        if label:
            positives[group].add(mid)
        memory = memories[mid]
        check(memory["user_id"] == user and render(memory) == row["response"], f"Memory mismatch: {key}")
        check(memory["type"].lower() == row["memory_type"], f"Memory type mismatch: {key}")
        check(memory["time"][:10] <= row["query_time"], f"Future candidate: {key}")
        for context in row.get("context_ids", []):
            source = memories[context]
            check(context != mid and source["user_id"] == user, f"Invalid context: {key}")
            check(render(source) in row["input"], f"Context text mismatch: {key}")

    total = sum(map(len, positives.values()))
    counts = (len(groups), total, len(ids) - total)
    check(counts == expected, f"Unexpected groups or class counts for {name}: {counts}")
    users = {identity[0] for identity in groups.values()}
    check(users == {m["user_id"] for m in memories.values()}, f"User mismatch: {name}")
    if name != "optional/train_linked":
        for group, (_, _, _, order) in groups.items():
            check(0 < len(positives[group]) < len(candidates[group]), f"Missing class: {group}")
            check(order is None or len(positives[group]) == order, f"Order mismatch: {group}")
    if name == "high_order/val_high_order":
        questions = indexed(QUESTIONS, "group_id")
        check(questions.keys() == groups.keys(), "Question groups do not match validation data")
        for group, item in questions.items():
            check((item["user_id"], item["question"]) == groups[group][:2], f"Question mismatch: {group}")
            check(set(item["evidence"]) == positives[group], f"Evidence mismatch: {group}")
    print(f"{name}: {len(users)} users, {len(groups)} groups, {total} positive, {len(ids) - total} negative")
    return users, set(groups)


def main():
    verify_files()
    users = {"train": set(), "val": set()}
    groups = set()
    for name, (store, *expected) in SPLITS.items():
        current, keys = verify_split(name, verify_store(store), tuple(expected))
        check(groups.isdisjoint(keys), f"Reused group IDs in {name}")
        groups.update(keys)
        users[store.rsplit("_", 1)[1]].update(current)
    check(users["train"].isdisjoint(users["val"]), "Training and validation users overlap")
    print("Passed. Training and validation user IDs are disjoint.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Validation failed: {error}") from error
