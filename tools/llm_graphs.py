"""
tools/llm_graphs.py — signed actor graphs from LLM triplets, compared with the
rule-based graphs.

  build    triplets.jsonl -> per-year and pooled GraphML with the SAME file
           names, attributes and Wilson aggregation as tools/phase2_build.py,
           then the same pre-registered metrics (metrics.json,
           metrics_summary.md). The output folder also gets a copy of
           dev_config.json, so tools/make_plots.py runs on it unchanged.
  compare  a rule-based and an LLM graph folder: edge overlap, sign agreement,
           reversed edges, camp agreement over time, centrality, and figures.

Which triplets become edges (counted per reason in the manifest):
  * kept: evidence found in the focus text, speaker resolved to a gazetteer
    actor, speaker role "party", polarity support (+1) or oppose (-1);
  * direct graph: target_type "actor" with a resolved target that differs
    from the speaker; dropped as "direction_suspect" when the speaker is also
    the proposal's author (the reversed "X, opposed by Y" pattern) unless
    --keep-suspect is given;
  * co-stance graph (only with --costance; the default is actor-actor
    direct graphs only): target_type "issue" triplets, projected per
    (document, section heading) — the counterpart of the rule-based agenda
    item chunk — exactly like graph/stance.py's CoStanceEdges.
Every kept triplet counts with weight 1.0 (the rule-based tiers do not apply).

Usage:
  python -m tools.llm_graphs build --triplets runs/cops-27b/triplets.jsonl \
      --config result_graphs/dev_config.json --out llm_graphs
  python -m tools.llm_graphs compare --rule result_graphs --llm llm_graphs --out llm_compare
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional

import networkx as nx

from enbgraph.extraction.gazetteer import Gazetteer
from enbgraph.graph.aggregate import aggregate_signed

SIGN = {"support": 1, "oppose": -1}
MAX_EVIDENCE = 3
DIRECT, COSTANCE = "stance-direct", "costance-chunk"


# --------------------------------------------------------------------------- #
# Triplet selection
# --------------------------------------------------------------------------- #
def read_records(paths: Iterable[Path]) -> list[dict]:
    out: list[dict] = []
    for p in paths:
        with p.open(encoding="utf-8") as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


def direction_suspect(rec: dict) -> bool:
    """The speaker is also the author of the proposal it supports/opposes:
    the signature of a reversed "X, opposed by Y, proposed ..." reading."""
    g = rec["grounding"]
    author = g.get("proposal_author_id")
    return author is not None and author == g.get("source_id")


def classify(rec: dict, keep_suspect: bool = False) -> tuple[str, Optional[str]]:
    """-> ("direct" | "issue" | "drop", drop reason or None)."""
    t, g = rec["triplet"], rec["grounding"]
    if not g.get("evidence_found"):
        return "drop", "evidence_not_in_focus"
    if not g.get("source_id"):
        return "drop", "source_unresolved"
    if t.get("source_role") != "party":
        return "drop", f"role_{t.get('source_role')}"
    if t.get("polarity") not in SIGN:
        return "drop", "neutral"
    if t.get("target_type") == "issue":
        return "issue", None
    target = g.get("target_id")
    if not target:
        return "drop", "target_unresolved"
    if target == g["source_id"]:
        return "drop", "self_loop"
    if not keep_suspect and direction_suspect(rec):
        return "drop", "direction_suspect"
    return "direct", None


# --------------------------------------------------------------------------- #
# Graph construction (same bookkeeping as graph/builder.py)
# --------------------------------------------------------------------------- #
def _new_graph(directed: bool, edge_def: str, relation: str, year, cop, unit: str) -> nx.Graph:
    G: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    G.graph.update(year=year, cop=cop, doc_id=None, relation=relation, edge_def=edge_def,
                   directed=directed, source="llm", unit=unit)
    return G


def _add_edge(G: nx.Graph, u: str, v: str, sign: int, evidence: str, relation: str) -> None:
    if not G.is_directed():
        u, v = sorted((u, v))
    if G.has_edge(u, v):
        d = G[u][v]
        d["weight"] += 1.0
        if evidence and len(d["evidence"]) < MAX_EVIDENCE:
            d["evidence"].append(evidence)
    else:
        G.add_edge(u, v, weight=1.0, relation=relation, evidence=[evidence] if evidence else [])
        d = G[u][v]
    d["pos_w"] = d.get("pos_w", 0.0) + (1.0 if sign > 0 else 0.0)
    d["neg_w"] = d.get("neg_w", 0.0) + (1.0 if sign < 0 else 0.0)
    d["n_obs"] = d.get("n_obs", 0) + 1


def _category(actor: str, gaz: Gazetteer, cache: dict[str, str]) -> str:
    if actor not in cache:
        ms = gaz.find(actor, "q")
        cache[actor] = ms[0].category.value if ms else ""
    return cache[actor]


def build_graphs(kept: list[tuple[str, dict]], year, cop, gaz: Gazetteer,
                 cat_cache: dict[str, str]) -> tuple[nx.Graph, nx.Graph]:
    """kept: (kind, record) pairs already filtered by classify()."""
    D = _new_graph(True, "stance:direct", "stance", year, cop, unit="triplet")
    C = _new_graph(False, "costance:chunk", "costance", year, cop, unit="section")
    for _, r in kept:
        g = r["grounding"]
        for a in filter(None, (g.get("source_id"), g.get("target_id"))):
            for H in (D, C):
                if not H.has_node(a):
                    H.add_node(a, category=_category(a, gaz, cat_cache))

    groups: dict[tuple[str, str], dict[tuple[str, int], str]] = defaultdict(dict)
    for kind, r in kept:
        t, g, s = r["triplet"], r["grounding"], r["source"]
        sign, ev = SIGN[t["polarity"]], t["evidence"][:150]
        if kind == "direct":
            _add_edge(D, g["source_id"], g["target_id"], sign, ev, "stance")
        else:
            key = (s["doc_id"], s.get("section_hint") or s["passage_id"])
            groups[key].setdefault((g["source_id"], sign), ev[:60])

    for stancers in groups.values():
        for (a, sa), (b, sb) in combinations(sorted(stancers), 2):
            if a == b:
                continue
            ev = (f"{a}({'+' if sa > 0 else '-'}): {stancers[(a, sa)]} | "
                  f"{b}({'+' if sb > 0 else '-'}): {stancers[(b, sb)]}")
            _add_edge(C, a, b, +1 if sa == sb else -1, ev, "costance")
    return D, C


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def cmd_build(a: argparse.Namespace) -> None:
    from tools.phase2_build import _scalarise, _summary, cmd_analyze

    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    alpha = cfg["alpha_selected"]
    gaz = Gazetteer(a.gazetteer)
    records = read_records(a.triplets)

    reasons: Counter = Counter()
    by_year: dict[int, list[tuple[str, dict]]] = defaultdict(list)
    cop_of: dict[int, str] = {}
    for r in records:
        kind, why = classify(r, a.keep_suspect)
        year = r["source"].get("year")
        if a.years and year not in a.years:
            reasons["year_excluded"] += 1
            continue
        if year is None:
            reasons["no_year"] += 1
            continue
        if kind == "drop":
            reasons[why] += 1
            continue
        reasons[f"kept_{kind}"] += 1
        by_year[year].append((kind, r))
        cop_of[year] = str(r["source"].get("cop") or "")

    a.out.mkdir(parents=True, exist_ok=True)
    runs = sorted({r["extraction"]["run_id"] for r in records})
    models = sorted({r["extraction"]["model"] for r in records})
    manifest: dict[str, Any] = {
        "phase": "llm", "triplets": [str(p) for p in a.triplets], "runs": runs,
        "models": models, "config": str(a.config), "alpha_selected": alpha,
        "keep_suspect": a.keep_suspect, "n_records": len(records),
        "selection": dict(sorted(reasons.items())), "graphs": [],
    }
    cache: dict[str, str] = {}
    pooled: list[tuple[str, dict]] = []
    def selected(D: nx.Graph, C: nx.Graph) -> list[nx.Graph]:
        return [D, C] if a.costance else [D]

    for year in sorted(by_year):
        pooled += by_year[year]
        cop = cop_of[year]
        for G in selected(*build_graphs(by_year[year], year, cop, gaz, cache)):
            aggregate_signed(G, alpha=alpha["per_year"], inplace=True)
            f = a.out / f"COP{cop}-{year}_{G.graph['edge_def'].replace(':', '-')}.graphml"
            nx.write_graphml(_scalarise(G), f)
            manifest["graphs"].append(_summary(G, G.graph["relation"], year, cop, f.name, True))
    for G in selected(*build_graphs(pooled, None, "pooled", gaz, cache)):
        aggregate_signed(G, alpha=alpha["pooled"], inplace=True)
        f = a.out / f"POOLED_{G.graph['edge_def'].replace(':', '-')}.graphml"
        nx.write_graphml(_scalarise(G), f)
        manifest["graphs"].append(_summary(G, G.graph["relation"], None, "pooled", f.name, True))

    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copyfile(a.config, a.out / "dev_config.json")   # lets make_plots run here
    cmd_analyze(argparse.Namespace(out=a.out))
    print("selection:", json.dumps(manifest["selection"]))
    print(f"built {len(manifest['graphs'])} graphs from {len(records)} triplets -> {a.out}")


# --------------------------------------------------------------------------- #
# compare
# --------------------------------------------------------------------------- #
def graph_files(folder: Path, kind: str) -> dict[str, Path]:
    """{"1996": path, ..., "pooled": path} for one edge kind."""
    out: dict[str, Path] = {}
    for p in folder.glob(f"*_{kind}.graphml"):
        if p.name.startswith("POOLED_"):
            out["pooled"] = p
        elif m := re.match(r"COP[^-]*-(\d{4})_", p.name):
            out[m.group(1)] = p
    return out


def signed_edges(G: nx.Graph) -> dict[tuple[str, str], int]:
    return {(u, v): int(d.get("sign", 0)) for u, v, d in G.edges(data=True)}


def overlap(R: nx.Graph, L: nx.Graph) -> dict[str, Any]:
    """Edge-level comparison of two graphs of the same kind."""
    re_, le = signed_edges(R), signed_edges(L)
    if not R.is_directed():
        re_ = {(min(k), max(k)): s for k, s in re_.items()}
        le = {(min(k), max(k)): s for k, s in le.items()}
    shared = re_.keys() & le.keys()
    llm_only = le.keys() - re_.keys()
    reversed_ = {(u, v) for u, v in llm_only if (v, u) in re_ and (v, u) not in le} \
        if R.is_directed() else set()

    def active(G: nx.Graph) -> set[str]:
        return {n for n in G if G.degree(n) > 0}

    union = re_.keys() | le.keys()
    return {
        "rule_edges": len(re_), "llm_edges": len(le), "shared": len(shared),
        "sign_agree": sum(re_[k] == le[k] for k in shared),
        "rule_only": len(re_.keys() - le.keys()), "llm_only": len(llm_only),
        "llm_reversed": len(reversed_),
        "jaccard": round(len(shared) / len(union), 3) if union else None,
        "rule_recall": round(len(shared) / len(re_), 3) if re_ else None,
        "rule_actors": len(active(R)), "llm_actors": len(active(L)),
        "shared_actors": len(active(R) & active(L)),
    }


def centrality(G: nx.Graph) -> dict[str, float]:
    """Weighted in-degree (directed) or degree (undirected), as in phase2_build."""
    deg = dict(G.in_degree(weight="weight")) if isinstance(G, nx.DiGraph) \
        else dict(G.degree(weight="weight"))
    return {n: round(float(v), 2) for n, v in deg.items()}


def top_central(G: nx.Graph, k: int = 10) -> list[tuple[str, float]]:
    return sorted(centrality(G).items(), key=lambda x: -x[1])[:k]


def _metric(metrics: list[dict], edge_def: str, year: str, key: str):
    for r in metrics:
        if r["edge_def"] == edge_def and str(r["year"]) == year:
            return r.get(key)
    return None


def cmd_compare(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    rm = json.loads((a.rule / "metrics.json").read_text(encoding="utf-8"))
    lm = json.loads((a.llm / "metrics.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {"rule": str(a.rule), "llm": str(a.llm), "kinds": {}}

    for kind, edge_def in ((DIRECT, "stance:direct"), (COSTANCE, "costance:chunk")):
        rf, lf = graph_files(a.rule, kind), graph_files(a.llm, kind)
        if kind == COSTANCE and not lf:
            continue                      # LLM co-stance not built (default)
        rows = []
        for year in sorted(rf.keys() | lf.keys(), key=lambda y: (y == "pooled", y)):
            row: dict[str, Any] = {"year": year, "in_rule": year in rf, "in_llm": year in lf}
            if year in rf and year in lf:
                row.update(overlap(nx.read_graphml(rf[year]), nx.read_graphml(lf[year])))
            elif year in lf:
                row["llm_edges"] = nx.read_graphml(lf[year]).number_of_edges()
            else:
                row["rule_edges"] = nx.read_graphml(rf[year]).number_of_edges()
            for key in ("camp_agreement", "frustration", "triangle_balance"):
                row[f"rule_{key}"] = _metric(rm, edge_def, year, key)
                row[f"llm_{key}"] = _metric(lm, edge_def, year, key)
            rows.append(row)
        entry: dict[str, Any] = {"years": rows}
        if "pooled" in rf and "pooled" in lf:
            Rp, Lp = nx.read_graphml(rf["pooled"]), nx.read_graphml(lf["pooled"])
            entry["top_central"] = {"rule": top_central(Rp), "llm": top_central(Lp)}
            rc, lc = centrality(Rp), centrality(Lp)
            names = list(dict.fromkeys(n for n, _ in entry["top_central"]["llm"]
                                       + entry["top_central"]["rule"]))
            entry["centrality_top_union"] = {n: [rc.get(n, 0.0), lc.get(n, 0.0)] for n in names}
        report["kinds"][kind] = entry

    (a.out / "compare.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, a.out / "compare.md")
    figures(report, a.llm, a.out)
    print(f"comparison -> {a.out}/compare.md, compare.json and figures")


def _fmt(v) -> str:
    return "—" if v is None else str(v)


def write_markdown(report: dict, path: Path) -> None:
    lines = [f"# Rule-based vs LLM graphs\n\nrule: `{report['rule']}` · llm: `{report['llm']}`\n"]
    for kind, entry in report["kinds"].items():
        lines += [f"\n## {kind}\n",
                  "| year | rule e | llm e | shared | sign agree | rule-only | llm-only | "
                  "llm reversed | rule recall | camp agr rule | camp agr llm | frustr rule | frustr llm |",
                  "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for r in entry["years"]:
            lines.append("| " + " | ".join(_fmt(r.get(k)) for k in (
                "year", "rule_edges", "llm_edges", "shared", "sign_agree", "rule_only", "llm_only",
                "llm_reversed", "rule_recall", "rule_camp_agreement", "llm_camp_agreement",
                "rule_frustration", "llm_frustration")) + " |")
        if "top_central" in entry:
            lines += ["", "Top actors, pooled (weighted in-degree for the directed graph):", "",
                      "| rank | rule | llm |", "|--:|---|---|"]
            tc = entry["top_central"]
            for i, (r, l) in enumerate(zip(tc["rule"], tc["llm"]), 1):
                lines.append(f"| {i} | {r[0]} ({r[1]}) | {l[0]} ({l[1]}) |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# figures (matplotlib, static; palette slots 1-3 of the validated reference set)
# --------------------------------------------------------------------------- #
C_RULE, C_LLM, C_SHARED = "#2a78d6", "#eb6834", "#1baf7a"


def figures(report: dict, llm_dir: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tools.make_plots import fig_network

    plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.axisbelow": True})
    direct = report["kinds"][DIRECT]["years"]

    # 1. edge composition per year: rule-only | shared | llm-only
    rows = [r for r in direct if r["year"] != "pooled"]
    xs = list(range(len(rows)))
    ro = [r.get("rule_only", r.get("rule_edges", 0)) for r in rows]
    sh = [r.get("shared", 0) for r in rows]
    lo = [r.get("llm_only", r.get("llm_edges", 0)) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for vals, bottom, color, label in (
            (ro, None, C_RULE, "rule-based only"),
            (sh, ro, C_SHARED, "found by both"),
            (lo, [x + y for x, y in zip(ro, sh)], C_LLM, "LLM only")):
        ax.bar(xs, vals, bottom=bottom, color=color, label=label,
               width=0.7, edgecolor="white", linewidth=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["year"] + ("" if r["in_rule"] else "*") for r in rows])
    ax.set_ylabel("directed signed edges")
    ax.set_title("Direct-stance edges per COP: who finds what"
                 + ("\n* no rule-based graph for that year" if not all(r["in_rule"] for r in rows) else ""))
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "1_edges_per_year.png"); plt.close(fig)

    # 2. camp agreement over time, rule vs LLM, direct (solid) and co-stance (dashed)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for kind, ls, lab in ((DIRECT, "-", "direct"), (COSTANCE, "--", "co-stance")):
        if kind not in report["kinds"]:
            continue
        yrs = [r for r in report["kinds"][kind]["years"] if r["year"] != "pooled"]
        for who, c in (("rule", C_RULE), ("llm", C_LLM)):
            pts = [(int(r["year"]), r[f"{who}_camp_agreement"]) for r in yrs
                   if r[f"{who}_camp_agreement"] is not None]
            if pts:
                ax.plot(*zip(*pts), ls, marker="o", ms=5, lw=2, color=c,
                        label=f"{'rule-based' if who == 'rule' else 'LLM'} · {lab}")
    ax.axhline(0.5, color="k", ls=":", alpha=0.5, label="chance (0.5)")
    ax.set_ylim(0.4, 1.02)
    ax.set_xlabel("COP year"); ax.set_ylabel("camp agreement (Annex I vs G-77/China)")
    ax.set_title("Does the signed graph recover the North–South split?")
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(out / "2_camp_agreement.png"); plt.close(fig)

    # 3. centrality, pooled direct graph: top LLM actors with both in-degrees
    cu = report["kinds"][DIRECT].get("centrality_top_union")
    if cu:
        names = list(cu)[::-1]          # union of both top-10s, LLM's order first
        ys = list(range(len(names)))
        fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(names) + 1.6))
        ax.barh([y + 0.2 for y in ys], [cu[n][1] for n in names], 0.38,
                color=C_LLM, label="LLM", edgecolor="white", linewidth=1)
        ax.barh([y - 0.2 for y in ys], [cu[n][0] for n in names], 0.38,
                color=C_RULE, label="rule-based", edgecolor="white", linewidth=1)
        ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=8.5)
        ax.set_xlabel("weighted in-degree, pooled direct graph\n"
                      "(union of each method's top 10; rule-based edges are tier-weighted)")
        ax.set_title("Who is the target of support and opposition?")
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(out / "3_centrality_pooled.png"); plt.close(fig)

    # 4. network drawings of every LLM direct graph (same style as make_plots)
    net = out / "networks"
    net.mkdir(exist_ok=True)
    for year, p in sorted(graph_files(llm_dir, DIRECT).items()):
        title = "Pooled LLM direct-stance network" if year == "pooled" \
            else f"{year} LLM direct-stance network"
        fig_network(llm_dir, p.name, title, net)


# --------------------------------------------------------------------------- #
def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(required=True)

    b = sub.add_parser("build", help="triplets.jsonl -> GraphML + metrics")
    b.set_defaults(fn=cmd_build)
    b.add_argument("--triplets", type=Path, nargs="+", required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--config", type=Path, default=Path("result_graphs/dev_config.json"),
                   help="dev_config.json of the rule-based run (alpha)")
    b.add_argument("--gazetteer", type=Path, default=None)
    b.add_argument("--years", type=int, nargs="*", default=None,
                   help="keep only these years (default: all)")
    b.add_argument("--keep-suspect", action="store_true",
                   help="keep direct edges whose speaker is the proposal's author")
    b.add_argument("--costance", action="store_true",
                   help="also build the co-stance projection of issue triplets "
                        "(default: actor-actor direct graphs only)")

    c = sub.add_parser("compare", help="rule-based vs LLM graph folders")
    c.set_defaults(fn=cmd_compare)
    c.add_argument("--rule", type=Path, default=Path("result_graphs"))
    c.add_argument("--llm", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
