"""Tests for collecting, filtering, and grouping review findings."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest

from proofline import (
    AsyncProoflineClient,
    ProoflineClient,
    ReviewOutcome,
    collect_findings,
    group_findings,
    models,
)

from . import fixtures
from .http_server import Reply, Server

ASSESSMENT_STAGING = UUID("00000000-0000-4000-8000-000000000011")
ASSESSMENT_PROD = UUID("00000000-0000-4000-8000-000000000012")
FINDING_A = UUID("00000000-0000-4000-8000-000000000101")
FINDING_B = UUID("00000000-0000-4000-8000-000000000102")
FINDING_C = UUID("00000000-0000-4000-8000-000000000103")
FINDING_D = UUID("00000000-0000-4000-8000-000000000104")
FINDING_E = UUID("00000000-0000-4000-8000-000000000105")
FINDING_F = UUID("00000000-0000-4000-8000-000000000106")


def _finding(
    finding_id: UUID,
    *,
    severity: str = "SERIOUS",
    risk_domain: str = "error_handling",
    lifecycle_state: str = "NEW",
    claim: str = "Synthetic claim.",
    fingerprint: str | None = None,
    remediation: str | None = None,
    validation: str | None = None,
    latest_validation: dict[str, Any] | None = None,
    github_comment_url: str | None = None,
) -> dict[str, Any]:
    item = fixtures.finding()
    item["id"] = str(finding_id)
    item["severity"] = severity
    item["risk_domain"] = risk_domain
    item["lifecycle_state"] = lifecycle_state
    item["claim"] = claim
    if fingerprint is not None:
        item["finding_fingerprint"] = fingerprint
    if remediation is not None:
        item["remediation"] = remediation
    if validation is not None:
        item["validation"] = validation
    if latest_validation is not None:
        item["latest_validation"] = latest_validation
    if github_comment_url is not None:
        item["github_comment_url"] = github_comment_url
    return item


def _rich_review_payload() -> dict[str, Any]:
    staging = {
        **fixtures.assessment("COMPLETED"),
        "id": str(ASSESSMENT_STAGING),
        "environment_display_name": "staging",
        "findings": [
            _finding(
                FINDING_A,
                severity="WARNING",
                risk_domain="edge_case",
                lifecycle_state="NEW",
                claim="Missing timeout on upstream call in staging.",
                fingerprint="fp-timeout",
                remediation="Pass explicit timeout seconds.",
            ),
            _finding(
                FINDING_B,
                severity="SERIOUS",
                risk_domain="authorization",
                lifecycle_state="RESOLVED",
                claim="Resolved admin bypass.",
                validation="FIXED",
            ),
        ],
    }
    prod = {
        **fixtures.assessment("INCOMPLETE"),
        "id": str(ASSESSMENT_PROD),
        "environment_display_name": "production",
        "reason_codes": ["WORLD_UNAVAILABLE"],
        "findings": [
            _finding(
                FINDING_C,
                severity="CRITICAL",
                risk_domain="authorization",
                lifecycle_state="REINTRODUCED",
                claim="Missing timeout / auth check in production.",
                fingerprint="fp-timeout",
                latest_validation={
                    "recorded_at": "2026-11-01T00:00:00Z",
                    "source": "UI",
                    "validation": "CONFIRMED",
                },
                github_comment_url="https://github.com/org/repo/pull/1#discussion_r1",
            ),
            _finding(
                FINDING_D,
                severity="NOTE",
                risk_domain="maintainability",
                lifecycle_state="UNCHANGED",
                claim="Un-fingerprinted style observation.",
            ),
        ],
    }
    code = {
        **fixtures.code_assessment("COMPLETED"),
        "findings": [
            _finding(
                FINDING_E,
                severity="SERIOUS",
                risk_domain="logic",
                lifecycle_state="NEW",
                claim="Code-only race condition.",
                fingerprint="fp-timeout",
            ),
            _finding(
                FINDING_F,
                severity="SERIOUS",
                risk_domain="[withheld: environment value]",
                lifecycle_state="NEW",
                claim="Withheld sentinel finding.",
            ),
        ],
    }
    payload = fixtures.review("COMPLETED")
    payload["assessment_count"] = 2
    payload["environment_display_names"] = ["staging", "production"]
    payload["finding_count"] = 4
    payload["assessments"] = [staging, prod]
    payload["code_assessment"] = code
    return payload


def test_collect_findings_defaults_order_and_provenance() -> None:
    detail = models.CustomerReviewDetail.from_dict(_rich_review_payload())
    records = collect_findings(detail)

    assert [record.id for record in records] == [FINDING_C, FINDING_E, FINDING_A, FINDING_D]
    assert [record.severity for record in records] == ["CRITICAL", "SERIOUS", "WARNING", "NOTE"]

    prod_record = records[0]
    assert prod_record.source == "environment"
    assert prod_record.assessment_id == ASSESSMENT_PROD
    assert prod_record.assessment_status == "INCOMPLETE"
    assert prod_record.environment_display_name == "production"
    assert prod_record.validation == "CONFIRMED"
    assert prod_record.github_comment_url == "https://github.com/org/repo/pull/1#discussion_r1"
    assert prod_record.withheld is False

    code_record = records[1]
    assert code_record.source == "code"
    assert code_record.assessment_id == fixtures.CODE_ASSESSMENT
    assert code_record.assessment_status == "COMPLETED"
    assert code_record.environment_display_name is None
    assert code_record.remediation is None


def test_collect_findings_filters_and_validation_edge_cases() -> None:
    detail = models.CustomerReviewDetail.from_dict(_rich_review_payload())

    assert [r.id for r in collect_findings(detail, min_severity="serious")] == [
        FINDING_C,
        FINDING_E,
    ]
    assert [r.id for r in collect_findings(detail, include_code_assessment=False)] == [
        FINDING_C,
        FINDING_A,
        FINDING_D,
    ]
    assert [r.id for r in collect_findings(detail, include_resolved=True)] == [
        FINDING_C,
        FINDING_B,
        FINDING_E,
        FINDING_A,
        FINDING_D,
    ]
    assert [r.id for r in collect_findings(detail, include_withheld=True)] == [
        FINDING_C,
        FINDING_E,
        FINDING_F,
        FINDING_A,
        FINDING_D,
    ]
    assert [r.id for r in collect_findings(detail, environments=["staging"])] == [FINDING_A]
    assert [r.id for r in collect_findings(detail, risk_domains=["AUTHORIZATION"])] == [FINDING_C]
    assert [r.id for r in collect_findings(detail, lifecycle_states=["unchanged"])] == [FINDING_D]
    assert [
        r.id
        for r in collect_findings(detail, include_resolved=True, validations=["fixed", "confirmed"])
    ] == [FINDING_C, FINDING_B]

    empty_outcome = ReviewOutcome("TIMED_OUT", "https://proofline.sh/orgs/1/reviews/2")
    assert collect_findings(empty_outcome) == []

    with pytest.raises(ValueError, match="Unknown min_severity"):
        collect_findings(detail, min_severity="SEVERE")

    with pytest.raises(ValueError, match="Unknown min_severity"):
        collect_findings(empty_outcome, min_severity="SEVERE")

    for kwargs in (
        {"environments": "staging"},
        {"risk_domains": "authorization"},
        {"lifecycle_states": "NEW"},
        {"validations": b"CONFIRMED"},
    ):
        with pytest.raises(TypeError, match="collection of strings"):
            collect_findings(detail, **kwargs)  # type: ignore[arg-type]


def test_group_findings_merges_fingerprints_and_preserves_unfingerprinted() -> None:
    detail = models.CustomerReviewDetail.from_dict(_rich_review_payload())
    records = collect_findings(detail)
    groups = group_findings(records)

    assert len(groups) == 2

    fp_group = groups[0]
    assert fp_group.key == "fp-timeout"
    assert fp_group.fingerprint == "fp-timeout"
    assert fp_group.primary.id == FINDING_C
    assert [r.id for r in fp_group.records] == [FINDING_C, FINDING_E, FINDING_A]
    assert fp_group.environments == ("production", "staging")
    assert fp_group.includes_code_assessment is True

    note_group = groups[1]
    assert note_group.fingerprint is None
    assert note_group.primary.id == FINDING_D
    assert note_group.environments == ("production",)
    assert note_group.includes_code_assessment is False


def test_group_findings_keeps_multiple_unfingerprinted_and_synthetic_keys_distinct() -> None:
    collision_key = f"finding:environment:{ASSESSMENT_STAGING}:{FINDING_A}:0"
    payload = fixtures.review("COMPLETED")
    payload["assessments"] = [
        {
            **fixtures.assessment("COMPLETED"),
            "id": str(ASSESSMENT_STAGING),
            "environment_display_name": "staging",
            "findings": [
                _finding(FINDING_A, severity="WARNING", claim="Un-fingerprinted one"),
                _finding(FINDING_B, severity="WARNING", claim="Un-fingerprinted two"),
                _finding(
                    FINDING_C,
                    severity="SERIOUS",
                    claim="Fingerprinted matching synthetic format",
                    fingerprint=collision_key,
                ),
            ],
        }
    ]
    detail = models.CustomerReviewDetail.from_dict(payload)
    groups = group_findings(collect_findings(detail))

    assert len(groups) == 3
    assert groups[0].fingerprint == collision_key
    assert groups[0].primary.id == FINDING_C
    assert [g.primary.id for g in groups[1:]] == [FINDING_A, FINDING_B]
    assert all(g.fingerprint is None and len(g.records) == 1 for g in groups[1:])


def test_group_findings_prefers_environment_when_severities_tie() -> None:
    payload = fixtures.review("COMPLETED")
    payload["assessments"] = [
        {
            **fixtures.assessment("COMPLETED"),
            "id": str(ASSESSMENT_STAGING),
            "environment_display_name": "staging",
            "findings": [
                _finding(FINDING_A, severity="SERIOUS", fingerprint="fp-tie"),
            ],
        }
    ]
    payload["code_assessment"] = {
        **fixtures.code_assessment("COMPLETED"),
        "findings": [
            _finding(FINDING_E, severity="SERIOUS", fingerprint="fp-tie"),
        ],
    }
    detail = models.CustomerReviewDetail.from_dict(payload)
    # Reverse input order to verify tie-breaking prefers environment over code.
    records = list(reversed(collect_findings(detail)))
    groups = group_findings(records)

    assert len(groups) == 1
    assert groups[0].primary.id == FINDING_A
    assert groups[0].primary.source == "environment"


async def test_collect_and_group_findings_end_to_end_http() -> None:
    payload = _rich_review_payload()
    with Server(lambda request, _: Reply(body=payload)) as peer:
        with ProoflineClient(fixtures.TOKEN, base_url=peer.url) as sync_client:
            sync_outcome = sync_client.wait_for_review(fixtures.ORG, fixtures.REVIEW, timeout=2)
            sync_groups = group_findings(collect_findings(sync_outcome, min_severity="WARNING"))
            assert len(sync_groups) == 1
            assert sync_groups[0].fingerprint == "fp-timeout"
            assert sync_groups[0].primary.id == FINDING_C

        async with AsyncProoflineClient(fixtures.TOKEN, base_url=peer.url) as async_client:
            async_outcome = await async_client.wait_for_review(
                fixtures.ORG, fixtures.REVIEW, timeout=2
            )
            async_records = collect_findings(async_outcome, min_severity="WARNING")
            assert [r.id for r in async_records] == [FINDING_C, FINDING_E, FINDING_A]
