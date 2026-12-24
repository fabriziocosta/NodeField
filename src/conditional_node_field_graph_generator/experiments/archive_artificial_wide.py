"""Archive complete four-level runs and independently score graph/parameter control."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from conditional_node_field_graph_generator.extensions.demo.artificial_grammar_plots import (
    METHOD_LABELS, plot_generated, summary as grammar_summary,
)
from conditional_node_field_graph_generator.extensions.demo.artificial_parameter_control import analyze_wide_archive


def archive_complete(source, destination):
    source=Path(source); destination=Path(destination)
    copied=[]
    for study in ("whole","motif"):
        for path in sorted((source/study).glob("wide-*.json")):
            try:
                data=json.loads(path.read_text())
                meta=data["metadata"]
                expected=len(meta["classes"])*meta["draws"]*len(meta["methods"])
                if meta["protocol"]!="wide" or len(data["rows"])!=expected:
                    print(f"Skipping incomplete {path}: {len(data['rows'])}/{expected}",flush=True)
                    continue
            except (json.JSONDecodeError,KeyError) as exc:
                print(f"Skipping unavailable {path}: {exc}",flush=True)
                continue
            out=destination/study/(path.name+".gz")
            out.parent.mkdir(parents=True,exist_ok=True)
            compressed=gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0)
            if not out.exists() or out.read_bytes()!=compressed:
                tmp=out.with_suffix(".tmp");tmp.write_bytes(compressed);tmp.replace(out)
                copied.append(str(out))
    if not list(destination.glob("*/*.json.gz")):
        print("No complete wide runs yet.",flush=True)
        return False
    rows,metadata,measured,stats=analyze_wide_archive(destination)
    print(f"Independently verified {len(rows)} graph outputs.",flush=True)
    lines=["# Four-level cycle–path–star experiment",
           "",
           "A pair-balanced 64-class fractional factorial over cycle length 3–6, path length 1–4, arms 2–5 and arm length 1–4. "
           "Each pair of parameter levels occurs four times. Sixteen held-out classes have a same-node/edge-count training class, "
           "and all four levels occur in both splits. This is not the complete 256-class Cartesian product.",
           "",
           "## Complete runs only","",
           "| Proposal | Seed | Training graphs | Requests | Held-out requests | Field epochs | Proposal / head steps | Budget |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (study,seed),m in sorted(metadata.items()):
        lines.append(f"| {study} | {seed} | {m['train_count']} | {len(m['classes'])*m['draws']} | "
                     f"{len(m['heldout'])*m['draws']} | {m['epochs']} | {m['proposal_steps']} / {m['head_steps']} | {m['budget']} |")
    lines+=["","## Complete-graph exact recovery","",
            "| Proposal | Method | Exact / all | Held-out exact / all |",
            "|---|---|---:|---:|"]
    for (study,method),g in rows.groupby(["study","method"],sort=False):
        h=g[g.heldout]
        lines.append(f"| {study} | {METHOD_LABELS[method]} | {int(g.exact_class.sum())}/{len(g)} ({g.exact_class.mean():.1%}) | "
                     f"{int(h.exact_class.sum())}/{len(h)} ({h.exact_class.mean():.1%}) |")
    lines+=["","## Per-parameter control","",
            "Pearson/Spearman correlation and MAE apply only where the component is structurally measurable. "
            "Exact counts and coverage use all generated graphs, including failed initializations. Arm-length exactness requires every arm to match.",
            "",
            "| Proposal | Method | Parameter | Measurable | Pearson | Spearman | MAE | Exact / all |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    def fmt(v):return "n/a" if v!=v else f"{v:.3f}"
    for r in stats[stats.split=="all"].itertuples():
        lines.append(f"| {r.study} | {METHOD_LABELS[r.method]} | {r.parameter} | {r.measurable}/{r.draws} ({r.coverage:.0%}) | "
                     f"{fmt(r.pearson)} | {fmt(r.spearman)} | {fmt(r.mean_absolute_error)} | {r.exact_rate:.1%} |")
    lines+=["","The [executed notebook section 12](../../../notebooks/experiments/07_artificial_grammar_generation.ipynb) contains the plots and actual held-out graph renders.",
            "The PNG is generated locally; compressed numerical tables and raw graph archives are committed.",
            "",
            "- [Parameter summary including held-out splits](parameter_summary.csv.gz)",
            "- [By requested value](by_requested_value.csv.gz)",
            "- [Per-graph measurements and individual arm lengths](per_graph_parameters.csv.gz)",
            "- [Independent validation](validation.json)",
            "",
            "## Reproduce",""]
    for (study,seed),m in sorted(metadata.items()):
        lines.append(f"`python -m conditional_node_field_graph_generator.extensions.demo.artificial_grammar_experiment --protocol wide --output .artifacts/artificial_grammar_wide/{study} --seeds {seed} --epochs {m['epochs']} --proposal-steps {m['proposal_steps']} --head-steps {m['head_steps']} --train-per-class {m['train_per_class']} --draws {m['draws']} --budget {m['budget']} --proposal-kind {m['proposal_kind']} --methods {' '.join(m['methods'])}`")
        lines.append("")
    lines.append("After the runs complete, execute `python -m conditional_node_field_graph_generator.experiments.archive_artificial_wide` and rerun section 12.")
    (destination/"README.md").write_text("\n".join(lines)+"\n")
    for study in sorted(rows.study.unique()):
        fig=plot_generated(rows,study,heldout_only=True,max_classes=4)
        fig.savefig(destination/f"{study}_heldout.png",dpi=140)
        import matplotlib.pyplot as plt
        plt.close(fig)
    print("Archived new raw files:",copied,flush=True)
    return True


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(".artifacts/artificial_grammar_wide"))
    parser.add_argument("--destination",type=Path,default=Path("docs/experiment_results/artificial_grammar_wide"))
    args=parser.parse_args()
    raise SystemExit(0 if archive_complete(args.source,args.destination) else 2)
