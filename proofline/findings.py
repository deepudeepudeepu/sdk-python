"""Collect, filter, and group findings across review assessments with provenance."""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from ._generated.models.customer_finding import CustomerFinding
from ._generated.models.customer_finding_validation import CustomerFindingValidation
from ._generated.models.customer_review_detail import CustomerReviewDetail
from ._generated.types import Unset
from .outcomes import ReviewOutcome, text

FindingSource = Literal["environment", "code"]

_WITHHELD_MARKER = "[withheld: environment value]"

# Current finding vocabulary uses CRITICAL / SERIOUS / WARNING / NOTE;
# HIGH / MEDIUM / LOW / INFO remain mapped for historical fixtures and callers.
SEVERITY_RANK: dict[str, int] = {
    "CRITICAL": 4,
    "SERIOUS": 3,
    "HIGH": 3,
    "WARNING": 2,
    "MEDIUM": 2,
    "NOTE": 1,
    "LOW": 1,
    "INFO": 1,
}


def _optional_text(value: object) -> str | None:
    return text(value)


def _severity_rank(severity: str) -> int:
    return SEVERITY_RANK.get(severity.strip().upper(), 0)


def _normalized_set(values: Collection[str] | None, *, casefold: bool) -> frozenset[str] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError("Pass filter values as a collection of strings, not a single string.")
    if casefold:
        return frozenset(item.strip().upper() for item in values)
    return frozenset(values)


@dataclass(frozen=True)
class FindingRecord:
    """A finding paired with the assessment provenance that produced it."""

    finding: CustomerFinding
    source: FindingSource
    assessment_id: UUID
    assessment_status: str
    environment_display_name: str | None = None

    @property
    def id(self) -> UUID:
        return self.finding.id

    @property
    def severity(self) -> str:
        return self.finding.severity

    @property
    def risk_domain(self) -> str:
        return self.finding.risk_domain

    @property
    def lifecycle_state(self) -> str:
        return self.finding.lifecycle_state

    @property
    def claim(self) -> str:
        return self.finding.claim

    @property
    def impact(self) -> str:
        return self.finding.impact

    @property
    def remediation(self) -> str | None:
        return _optional_text(self.finding.remediation)

    @property
    def finding_fingerprint(self) -> str | None:
        return _optional_text(self.finding.finding_fingerprint)

    @property
    def validation(self) -> str | None:
        direct = _optional_text(self.finding.validation)
        if direct is not None:
            return direct
        latest = self.finding.latest_validation
        if isinstance(latest, CustomerFindingValidation):
            return _optional_text(latest.validation)
        return None

    @property
    def github_comment_url(self) -> str | None:
        return _optional_text(self.finding.github_comment_url)

    @property
    def withheld(self) -> bool:
        return self.finding.risk_domain == _WITHHELD_MARKER


@dataclass(frozen=True)
class FindingGroup:
    """Findings sharing one semantic fingerprint across assessments."""

    key: str
    fingerprint: str | None
    primary: FindingRecord
    records: tuple[FindingRecord, ...]
    environments: tuple[str, ...]
    includes_code_assessment: bool


def _iter_review_records(
    review: CustomerReviewDetail,
    *,
    include_code_assessment: bool,
) -> Iterable[FindingRecord]:
    for assessment in review.assessments:
        for item in assessment.findings:
            yield FindingRecord(
                finding=item,
                source="environment",
                assessment_id=assessment.id,
                assessment_status=assessment.status,
                environment_display_name=assessment.environment_display_name,
            )
    if include_code_assessment and not isinstance(review.code_assessment, Unset):
        code = review.code_assessment
        if code is not None:
            for item in code.findings:
                yield FindingRecord(
                    finding=item,
                    source="code",
                    assessment_id=code.id,
                    assessment_status=str(code.status),
                    environment_display_name=None,
                )


def collect_findings(
    source: CustomerReviewDetail | ReviewOutcome,
    *,
    include_code_assessment: bool = True,
    include_resolved: bool = False,
    include_withheld: bool = False,
    min_severity: str | None = None,
    risk_domains: Collection[str] | None = None,
    lifecycle_states: Collection[str] | None = None,
    validations: Collection[str] | None = None,
    environments: Collection[str] | None = None,
) -> list[FindingRecord]:
    """Collect and filter findings from a review or ReviewOutcome, highest severity first."""
    min_rank = 0
    if min_severity is not None:
        normalized_min = min_severity.strip().upper()
        if normalized_min not in SEVERITY_RANK:
            supported = ", ".join(sorted(SEVERITY_RANK))
            raise ValueError(
                f"Unknown min_severity {min_severity!r}. Expected one of: {supported}."
            )
        min_rank = SEVERITY_RANK[normalized_min]

    review = source.review if isinstance(source, ReviewOutcome) else source
    if review is None:
        return []

    domain_filter = _normalized_set(risk_domains, casefold=True)
    lifecycle_filter = _normalized_set(lifecycle_states, casefold=True)
    validation_filter = _normalized_set(validations, casefold=True)
    environment_filter = _normalized_set(environments, casefold=False)

    collected: list[FindingRecord] = []
    for record in _iter_review_records(review, include_code_assessment=include_code_assessment):
        if not include_withheld and record.withheld:
            continue
        if not include_resolved and record.lifecycle_state.strip().upper() == "RESOLVED":
            continue
        if min_rank and _severity_rank(record.severity) < min_rank:
            continue
        if domain_filter is not None and record.risk_domain.strip().upper() not in domain_filter:
            continue
        if (
            lifecycle_filter is not None
            and record.lifecycle_state.strip().upper() not in lifecycle_filter
        ):
            continue
        if validation_filter is not None:
            decision = record.validation
            if decision is None or decision.strip().upper() not in validation_filter:
                continue
        if environment_filter is not None:
            if (
                record.environment_display_name is None
                or record.environment_display_name not in environment_filter
            ):
                continue
        collected.append(record)

    collected.sort(
        key=lambda record: (
            -_severity_rank(record.severity),
            0 if record.source == "environment" else 1,
        )
    )
    return collected


def _primary_sort_key(record: FindingRecord) -> tuple[int, int]:
    return (
        -_severity_rank(record.severity),
        0 if record.source == "environment" else 1,
    )


def group_findings(records: Iterable[FindingRecord]) -> list[FindingGroup]:
    """Group findings by semantic fingerprint while preserving un-fingerprinted items."""
    buckets: dict[tuple[bool, str | int], list[FindingRecord]] = {}
    fingerprints: dict[tuple[bool, str | int], str | None] = {}
    group_keys: dict[tuple[bool, str | int], str] = {}
    for index, record in enumerate(records):
        fingerprint = record.finding_fingerprint
        if fingerprint is not None:
            bucket_key: tuple[bool, str | int] = (True, fingerprint)
            group_key = fingerprint
        else:
            bucket_key = (False, index)
            group_key = f"finding:{record.source}:{record.assessment_id}:{record.id}:{index}"
        if bucket_key not in buckets:
            buckets[bucket_key] = []
            fingerprints[bucket_key] = fingerprint
            group_keys[bucket_key] = group_key
        buckets[bucket_key].append(record)

    groups: list[FindingGroup] = []
    for bucket_key, items in buckets.items():
        primary = min(items, key=_primary_sort_key)
        environments = tuple(
            dict.fromkeys(
                item.environment_display_name
                for item in items
                if item.environment_display_name is not None
            )
        )
        groups.append(
            FindingGroup(
                key=group_keys[bucket_key],
                fingerprint=fingerprints[bucket_key],
                primary=primary,
                records=tuple(items),
                environments=environments,
                includes_code_assessment=any(item.source == "code" for item in items),
            )
        )

    groups.sort(key=lambda group: _primary_sort_key(group.primary))
    return groups
