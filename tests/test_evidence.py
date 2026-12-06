import pytest

from aurora.evidence import EvidenceGraph, EvidenceNode


def test_repeated_reports_from_same_group_are_not_counted_as_independent():
    graph = EvidenceGraph()
    graph.add(EvidenceNode("source-a", "source", "Original dataset", independence_group="study-1"))
    graph.add(EvidenceNode("report-1", "report", "Paper A", derived_from=("source-a",)))
    graph.add(EvidenceNode("report-2", "report", "Paper B", derived_from=("source-a",)))
    report = graph.independence_report(("report-1", "report-2"))
    assert report["independent_group_count"] == 1


def test_independent_sources_are_counted_separately():
    graph = EvidenceGraph()
    graph.add(EvidenceNode("s1", "source", "Source 1", independence_group="study-1"))
    graph.add(EvidenceNode("s2", "source", "Source 2", independence_group="study-2"))
    assert graph.independent_source_groups(("s1", "s2")) == ("study-1", "study-2")


def test_unknown_parent_and_duplicate_node_are_rejected():
    graph = EvidenceGraph()
    with pytest.raises(ValueError, match="unknown parent"):
        graph.add(EvidenceNode("child", "claim", "Claim", derived_from=("missing",)))
    graph.add(EvidenceNode("a", "source", "A"))
    with pytest.raises(ValueError, match="duplicate"):
        graph.add(EvidenceNode("a", "source", "Again"))


def test_unknown_evidence_reference_is_rejected():
    with pytest.raises(ValueError, match="unknown evidence"):
        EvidenceGraph().independence_report(("missing",))
