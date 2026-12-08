#!/usr/bin/env python3
"""Build the model benchmark tables from the aggregate data published with the site."""
import argparse
import csv
import io
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/models"
DATA = ROOT / "data"
PANELS = {
    "blood": ("Blood · 17 states", "GSE184269_unseen_donors", "Held-out blood donors", "encoder_BRM_consensus"),
    "tian": ("CNS · Tian7", "within_atlas_evaluation", "Tian brain atlas", "QP_simplex"),
    "zhou": ("CNS · Zhou38", "within_atlas_evaluation", "Zhou brain atlas", "QP_simplex"),
}
COUNT_FIELDS = ("true_positive", "false_negative", "false_positive", "true_negative")
BLOOD_METHODS = ("encoder_BRM_consensus", "encoder_decoder", "BRM", "bulk_vae", "adult_bulk_vae", "NNLS_reproducible")
LAYERS = {"cnv_chromosomes": "Chromosome copy number", "native_sbs6": "Substitution profile",
          "methyl_eb50": "Methylation (EB50 fractions)", "sequence_panel": "Targeted coding variants"}
CLASSES = ("ALL", "AML", "Control")


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def summaries():
    scores = {(r["panel"], r["partition"], r["method"]): r for r in read_csv("model-scores.csv")}
    cells = defaultdict(dict)
    for r in read_csv("cell-type-counts.csv"):
        group = cells[r["benchmark"], r["method"]]
        name = r["cell_type"]
        if name in group:
            raise ValueError(f"Duplicate counts for {name}")
        group[name] = tuple(int(r[field]) for field in COUNT_FIELDS)
    summary = {}
    for (panel, method), counts in cells.items():
        label, partition, _, _ = PANELS[panel]
        score = scores[label, partition, method]
        n = int(score["mixtures"])
        if len(counts) != int(score["classes_tested"]) or any(sum(row) != n or min(row) < 0 for row in counts.values()):
            raise ValueError(f"Wrong cell-type denominator for {panel}/{method}")
        tp, fn, fp, tn = map(sum, zip(*counts.values()))
        positives = [r for r in counts.values() if r[0] + r[1]]
        precision, recall, specificity = tp / (tp + fp), tp / (tp + fn), tn / (tn + fp)
        macro = mean(2*t / (2*t + fneg + fpos) for t, fneg, fpos, _ in positives)
        pooled = 2*tp / (2*tp + fp + fn)
        balanced_recall = mean(t / (t + fneg) for t, fneg, _, _ in positives)
        for measured, key in ((macro, "macro_f1"), (pooled, "micro_f1"), (balanced_recall, "macro_recall")):
            if not math.isclose(measured, float(score[key]), abs_tol=1e-9):
                raise ValueError(f"{panel}/{method}: {key} disagrees with model-scores.csv")
        if len(positives) != int(score["classes_with_positives"]):
            raise ValueError(f"Positive class count mismatch for {panel}/{method}")
        summary[panel, method] = dict(benchmark=panel, method=method, acronym=score["method_acronym"],
            label=score["method_label"], mixtures=n, types=len(counts), positive_types=len(positives),
            true_positive=tp, false_negative=fn, false_positive=fp, true_negative=tn, precision=precision,
            recall=recall, specificity=specificity, type_balanced_recall=balanced_recall,
            balanced_accuracy=(recall+specificity)/2, micro_f1=pooled, macro_f1=macro,
            mean_error_pp=float(score["mean_TV_pp"]))
    for panel, (label, partition, _, _) in PANELS.items():
        required = {method for (p, part, method) in scores if (p, part) == (label, partition)}
        if {m for p, m in summary if p == panel} != required:
            raise ValueError(f"Missing evaluation method for {panel}")
    return summary


def percent(value):
    return f"{100*value:.1f}%"


def heatmap(corner, row_labels, column_labels, matrix, caption):
    header = "".join(f'<th scope="col">{escape(x)}</th>' for x in (corner, *column_labels))
    body = []
    for name, row in zip(row_labels, matrix):
        total = sum(row)
        values = []
        for n in row:
            fraction = n / total
            shade = sum(fraction >= limit for limit in (.05, .25, .50, .75, .95))
            values.append(f'<td class="bm-tone-{shade}"><strong>{n:,}</strong><small>{percent(fraction)}</small></td>')
        body.append(f'<tr><th scope="row">{escape(name)}</th>{"".join(values)}</tr>')
    return (f'<table class="bm-matrix"><caption class="bm-sr">{escape(caption)}</caption>'
            f'<thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def matrix_explorer(results):
    panels = []
    for panel, (_, _, name, selected) in PANELS.items():
        group = {m: r for (p, m), r in results.items() if p == panel}
        order = sorted(group, key=lambda m: (
            m != selected, BLOOD_METHODS.index(m) if m in BLOOD_METHODS else len(BLOOD_METHODS), group[m]["acronym"]))
        cards = []
        for method in order:
            r = group[method]
            long_name = f'{r["acronym"]} · {r["label"]}'
            tp, fn, fp, tn = (r[k] for k in COUNT_FIELDS)
            matrix = heatmap("Known / called", ("Present", "Absent"), ("Present", "Absent"),
                             ((tp, fn), (fp, tn)), f"{name}, {long_name}. Counts and percentages within the known class.")
            stats = (f'<p class="bm-stats">Precision <b>{percent(r["precision"])}</b><br>'
                     f'Type-balanced recall <b>{percent(r["type_balanced_recall"])}</b></p>')
            cards.append("\n".join((
                f'<details{" open" if method == selected else ""}>',
                f'<summary>{escape(long_name)}</summary>', matrix, stats, "</details>")))
        note = f'{group[selected]["mixtures"]:,} mixtures · {group[selected]["types"]} types'
        panels.append("\n".join((
            f'<section class="bm-panel" aria-label="{name}">', f'<h3>{name}</h3>',
            f'<p class="bm-meta">{note}</p>', f'<div class="bm-options" data-benchmark="{name}">',
            *cards, "</div>", "</section>")))
    return '<div class="bm-grid">\n' + "\n".join(panels) + '\n</div>'


def overview(results):
    rows = []
    for panel, (_, _, name, selected) in PANELS.items():
        r = results[panel, selected]
        rows.append((name, r["acronym"], f'{r["mixtures"]:,}', f'{r["positive_types"]} / {r["types"]}',
                     percent(r["macro_f1"]), f'{r["mean_error_pp"]:.2f}'))
    return table(("Evaluation set", "Figure 4 method", "Mixtures", "Types present / tested", "Macro F1", "Mean error (pp)"), rows)


def blood_table(results):
    fields = ("precision", "recall", "specificity", "type_balanced_recall", "micro_f1", "macro_f1")
    rows = []
    for m in BLOOD_METHODS:
        r = results["blood", m]
        rows.append([r["acronym"], *(percent(r[k]) for k in fields), f'{r["mean_error_pp"]:.2f}'])
    return table(("Method", "Precision", "Recall", "Specificity", "Type-balanced recall", "Pooled F1", "Macro F1", "Mean error (pp)"), rows)


def paired_sets():
    rows = read_csv("blood-paired-sets.csv")
    pairs = {(int(r["eb50_exact"]), int(r["bvae_exact"])): int(r["mixtures"]) for r in rows}
    if len(rows) != 4 or len(pairs) != 4 or min(pairs.values()) < 0:
        raise ValueError("Incomplete paired-result table")
    both, eb, bv, neither = (pairs[k] for k in ((1,1), (1,0), (0,1), (0,0)))
    total = sum(pairs.values())
    n = eb + bv
    p = min(1.0, 2 * sum(math.comb(n,k) for k in range(min(eb,bv)+1)) / 2**n)
    return (table(("Result", "bVAE correct", "bVAE incorrect"), [("EB50 correct", both, eb), ("EB50 incorrect", bv, neither)])
            + f"\n\nEB50 recovered the exact set in **{both+eb}/{total}** mixtures and bVAE in **{both+bv}/{total}**. "
              f"The two-sided exact McNemar test on the {n} discordant pairs gives nominal *p* = {p:.4f}. "
              "The simulations reuse six donors and twelve coverage patterns. This comparison describes the benchmark.")


def clinical_results():
    counts = {}
    for r in read_csv("clinical-group-counts.csv"):
        key = (r["method"], r["recorded_group"], r["predicted_group"])
        if key in counts or int(r["donors"]) < 0:
            raise ValueError(f"Invalid clinical count {key}")
        counts[key] = int(r["donors"])
    rows, figures = [], []
    for method, name in LAYERS.items():
        matrix = [[counts[method, t, p] for p in (*CLASSES, "No call")] for t in CLASSES]
        known = list(map(sum, matrix))
        if known != [6, 2, 7]:
            raise ValueError("Clinical comparison requires the same 15 donors per layer")
        called = sum(sum(r[:-1]) for r in matrix)
        correct = sum(row[i] for i, row in enumerate(matrix))
        if not called:
            rows.append((name, "0 / 15", "—", "—", "—"))
            continue
        predicted = [sum(row[i] for row in matrix) for i in range(len(CLASSES))]
        balanced = mean(matrix[i][i] / k for i, k in enumerate(known))
        macro = mean(2 * matrix[i][i] / (k + predicted[i]) for i, k in enumerate(known))
        rows.append((name, f"{called} / 15", f"{correct} / 15", percent(balanced), percent(macro)))
        show_no_calls = any(r[-1] for r in matrix)
        columns = (*CLASSES, "No call") if show_no_calls else CLASSES
        shown = matrix if show_no_calls else [r[:-1] for r in matrix]
        chart = heatmap("Known / called", CLASSES, columns, shown, f"{name}. Recorded versus predicted group for 15 donors.")
        figures.append(f'<section class="bm-panel" aria-label="{name}"><h3>{name}</h3>{chart}</section>')
    return (table(("Molecular layer", "Classified", "Correct", "Balanced recall", "Macro F1"), rows),
            '<div class="bm-grid bm-clinical">\n' + "\n".join(figures) + '\n</div>')


def replace_sections(path, sections):
    text = path.read_text(encoding="utf-8")
    for key, block in sections.items():
        before, after = f"<!-- BEGIN {key} -->", f"<!-- END {key} -->"
        if text.count(before) != 1 or text.count(after) != 1:
            raise ValueError(f"Missing benchmark section {key} in {path}")
        start = text.index(before) + len(before)
        end = text.index(after, start)
        text = text[:start] + "\n\n" + block + "\n\n" + text[end:]
    return text


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify committed tables without writing")
    check = cli.parse_args().check
    results = summaries()
    rows = list(results.values())
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(v,".12g") if isinstance(v,float) else v for k,v in r.items()})
    clinical, matrices = clinical_results()
    landing, diagnosis = ROOT / "index.md", ROOT / "clinical.md"
    outputs = {
        DATA / "detection-summary.csv": buffer.getvalue(),
        landing: replace_sections(landing, dict(overview=overview(results), matrices=matrix_explorer(results),
                                               blood=blood_table(results), paired=paired_sets())),
        diagnosis: replace_sections(diagnosis, dict(clinical=clinical, matrices=matrices)),
    }
    for path, expected in outputs.items():
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise SystemExit(f"Out of date: {path}. Run scripts/build_model_benchmarks.py.")
        else:
            path.write_text(expected, encoding="utf-8")
    print(f"Verified {len(results)} model-by-panel matrices and {len(LAYERS)} clinical layers.")


if __name__ == "__main__":
    main()
