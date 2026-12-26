import csv
import re
from collections import Counter
from pathlib import Path


def normalize_kegg(text):
    tail = text.split("Answer:")[-1].strip().lower()
    return " ".join(tail.translate(str.maketrans("", "", ".,!?\"'")).split())


def multiple_diseases(text):

    match = re.search(r"Answer:\s*(.+?)(?:<\|im_end\|>|$)", text, re.S)
    answer = match.group(1).strip() if match else ""
    return bool(re.search(",| and ", re.sub(r"\(.*?\)", "", answer)))


def count_results(results, kegg):
    if not results:
        raise ValueError("Empty prediction set")
    if not kegg:
        counts = Counter()
        for r in results:
            gt = r["gt"].split(";")[0].strip().lower()
            if gt not in ("pathogenic", "benign"):
                raise ValueError(f"Invalid binary label: {gt!r}")
            text = r["gen"].lower()
            hit = gt in text
            counts["no_answer"] += int(not text.strip())
            if gt == "pathogenic":
                counts["tp" if hit else "fn"] += 1
            else:
                counts["tn" if hit else "fp"] += 1
        return {key: counts[key] for key in ("tp", "tn", "fp", "fn", "no_answer")}

    gold = [normalize_kegg(r["gt"]) for r in results]
    labels = sorted(set(gold))
    if not all(labels):
        raise ValueError("Empty KEGG reference")
    predicted = [normalize_kegg(r["gen"]) for r in results]
    multi = [multiple_diseases(r["gen"]) for r in results]
    classes = []
    for label in labels:
        tp = sum(label == g and label in p for g, p in zip(gold, predicted, strict=True))
        fp = sum(label != g and label in p for g, p in zip(gold, predicted, strict=True))
        classes.append([tp, fp, gold.count(label) - tp])
    return {
        "classes": classes,
        "no_answer": sum(not any(label in p for label in labels) for p in predicted),
        "multiple": sum(multi),
        "single_hits": sum(g in p and not m for g, p, m in zip(gold, predicted, multi, strict=True)),
    }


def prf(tp, fp, fn):
    return tp / max(1, tp + fp), tp / max(1, tp + fn), 2 * tp / max(1, 2 * tp + fp + fn)


def summarize(counts):

    keys = ("precision", "recall", "f1")
    if "classes" not in counts:
        tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
        n = tp + tn + fp + fn
        return {
            **counts,
            "total": n,
            "accuracy": (tp + tn) / n,
            **dict(zip(keys, prf(tp, fp, fn), strict=True)),
        }
    classes = counts["classes"]
    support = [tp + fn for tp, _, fn in classes]
    n = sum(support)
    result = {
        "total": n,
        "num_classes": len(classes),
        "accuracy": sum(c[0] for c in classes) / n,
        "no_answer": counts["no_answer"],
        "multiple_diseases": counts["multiple"],
        "single_disease_accuracy": counts["single_hits"] / n,
    }
    per_class = [prf(*row) for row in classes]
    micro = prf(*(sum(column) for column in zip(*classes, strict=True)))
    for key, values, pooled in zip(keys, zip(*per_class, strict=True), micro, strict=True):
        result[key] = result["macro_" + key] = sum(values) / len(classes)
        result["weighted_" + key] = (
            sum(x * weight for x, weight in zip(values, support, strict=True)) / n
        )
        result["micro_" + key] = pooled
    return result


def compute_metrics(results, kegg):

    return {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in summarize(count_results(results, kegg)).items()
    }


def write_results_csv(path, results):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "gt", "gen"])
        for i, row in enumerate(results):
            writer.writerow([row.get("example_index", i), row["gt"], row["gen"]])


def read_predictions(path):

    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or ())
        for gt, gen in (
            ("gt", "gen"),
            ("ground_truth", "generation"),
            ("ground_truth", "generated_text"),
        ):
            if {gt, gen} <= fields:
                break
        else:
            raise ValueError("Expected gt/gen or ground_truth with generation or generated_text")
        rows = []
        seen = set()
        for row in reader:
            if row[gt] is None or row[gen] is None:
                raise ValueError(f"Incomplete CSV row at line {reader.line_num}")
            if "index" in fields:
                idx = int(row["index"])
                if idx in seen:
                    raise ValueError(f"Duplicate prediction index {idx}")
                seen.add(idx)
            rows.append({"gt": row[gt], "gen": row[gen]})
        if seen and seen != set(range(len(rows))):
            raise ValueError("Prediction indices must cover 0 to N-1")
        return rows
