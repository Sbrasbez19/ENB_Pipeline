"""
Tests for tools/llm_graphs.py: triplet selection, graph construction with the
rule-based bookkeeping, and the build -> compare round trip.
"""

import json

import networkx as nx

from tools.llm_graphs import classify, main


def rec(src, tgt, pol="oppose", ttype="actor", author=None, year=2000, cop="6",
        section="Finance", passage="d-p0001", found=True, role="party", i=[0]):
    i[0] += 1
    return {
        "triplet_id": f"t{i[0]}",
        "triplet": {"source_actor": src, "source_role": role, "polarity": pol,
                    "target_type": ttype, "target": tgt, "evidence": f"{src} {pol} {tgt}."},
        "source": {"doc_id": f"doc{year}", "passage_id": passage, "section_hint": section,
                   "cop": cop, "year": year},
        "extraction": {"run_id": "run1", "model": "m"},
        "grounding": {"evidence_found": found, "source_id": src,
                      "target_id": tgt if ttype == "actor" else None,
                      "proposal_author_id": author, "flags": []},
    }


def test_classify():
    assert classify(rec("Canada", "African Group", author="African Group")) == ("direct", None)
    # reversed reading: the speaker is the proposal's own author
    r = rec("African Group", "Canada", author="African Group")
    assert classify(r) == ("drop", "direction_suspect")
    assert classify(r, keep_suspect=True) == ("direct", None)
    assert classify(rec("Japan", None, ttype="issue", pol="support")) == ("issue", None)
    assert classify(rec("Japan", "Japan")) == ("drop", "self_loop")
    assert classify(rec("Japan", "China", pol="neutral")) == ("drop", "neutral")
    assert classify(rec("Japan", "China", role="officer")) == ("drop", "role_officer")
    assert classify(rec("Japan", "China", found=False)) == ("drop", "evidence_not_in_focus")
    assert classify(rec(None, "China")) == ("drop", "source_unresolved")
    assert classify(rec("Japan", None)) == ("drop", "target_unresolved")


def records():
    return [
        # direct: two oppositions and one support towards G-77/China in 2000
        rec("European Union", "G-77/China"), rec("European Union", "G-77/China"),
        rec("Japan", "G-77/China", pol="support"),
        rec("African Group", "Canada", author="African Group"),          # suspect
        # issue stances in one section -> co-stance pairs
        rec("United States", None, ttype="issue", pol="support"),
        rec("Japan", None, ttype="issue", pol="support"),
        rec("China", None, ttype="issue", pol="oppose"),
        # another year
        rec("United States", "European Union", year=2001, cop="7"),
    ]


def write(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return path


def config(tmp_path):
    cfg = tmp_path / "dev_config.json"
    cfg.write_text(json.dumps({"alpha_selected": {"per_year": 0.32, "pooled": 0.32}}),
                   encoding="utf-8")
    return cfg


def test_build(tmp_path):
    trip = write(tmp_path / "triplets.jsonl", records())
    out = tmp_path / "g"
    main(["build", "--triplets", str(trip), "--out", str(out), "--config", str(config(tmp_path)),
          "--costance"])

    D = nx.read_graphml(out / "COP6-2000_stance-direct.graphml")
    e = D["European Union"]["G-77/China"]
    assert e["n_obs"] == 2 and e["neg_w"] == 2.0 and e["sign"] == -1
    assert D["Japan"]["G-77/China"]["sign"] == 1
    assert not D.has_edge("African Group", "Canada")          # dropped as suspect

    C = nx.read_graphml(out / "COP6-2000_costance-chunk.graphml")
    assert not C.is_directed()
    assert C["Japan"]["United States"]["sign"] == 1             # both support
    assert C["China"]["Japan"]["sign"] == -1                    # opposite signs

    pooled = nx.read_graphml(out / "POOLED_stance-direct.graphml")
    assert pooled.has_edge("United States", "European Union")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["direction_suspect"] == 1
    assert manifest["selection"]["kept_direct"] == 4
    assert (out / "metrics.json").is_file() and (out / "dev_config.json").is_file()


def test_build_default_is_actor_actor_only(tmp_path):
    out = tmp_path / "g"
    main(["build", "--triplets", str(write(tmp_path / "t.jsonl", records())),
          "--out", str(out), "--config", str(config(tmp_path))])
    assert (out / "COP6-2000_stance-direct.graphml").is_file()
    assert not list(out.glob("*costance*"))


def test_compare(tmp_path):
    cfg = config(tmp_path)
    rule, llm = tmp_path / "rule", tmp_path / "llm"
    main(["build", "--triplets", str(write(tmp_path / "a.jsonl", records()[:3])),
          "--out", str(rule), "--config", str(cfg)])
    # the LLM side: one shared edge with the same sign, one reversed, one new
    main(["build", "--triplets", str(write(tmp_path / "b.jsonl", [
        rec("European Union", "G-77/China"), rec("G-77/China", "Japan", pol="support"),
        rec("China", "European Union")])), "--out", str(llm), "--config", str(cfg)])
    out = tmp_path / "cmp"
    main(["compare", "--rule", str(rule), "--llm", str(llm), "--out", str(out)])

    rep = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    y = next(r for r in rep["kinds"]["stance-direct"]["years"] if r["year"] == "2000")
    assert (y["rule_edges"], y["llm_edges"], y["shared"], y["sign_agree"]) == (2, 3, 1, 1)
    assert y["llm_only"] == 2 and y["llm_reversed"] == 1 and y["rule_recall"] == 0.5
    assert (out / "compare.md").is_file() and (out / "1_edges_per_year.png").is_file()
    assert (out / "2_camp_agreement.png").is_file()
