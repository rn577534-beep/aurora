import pytest

from aurora.audit import TransformationAuditTrail, TransformationRecord


def test_audit_trail_accepts_a_contiguous_digest_chain():
    first = "a" * 64
    second = "b" * 64
    third = "c" * 64
    trail = TransformationAuditTrail(first)
    trail.append(TransformationRecord(
        operation="unit_conversion",
        input_sha256=first,
        output_sha256=second,
        parameters={"factor": 1000},
        code_reference="analysis.convert_units:v1",
    ))
    trail.append(TransformationRecord(
        operation="filter",
        input_sha256=second,
        output_sha256=third,
        description="Pre-registered range filter",
    ))
    assert trail.verify()
    assert trail.current_sha256 == third
    assert len(trail.to_dict()["records"]) == 2


def test_audit_trail_rejects_disconnected_or_invalid_digests():
    trail = TransformationAuditTrail("a" * 64)
    with pytest.raises(ValueError, match="does not match"):
        trail.append(TransformationRecord(
            operation="bad_step",
            input_sha256="b" * 64,
            output_sha256="c" * 64,
        ))
    with pytest.raises(ValueError, match="SHA-256"):
        TransformationAuditTrail("not-a-digest")
