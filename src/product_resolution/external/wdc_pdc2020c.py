"""PDC2020-C record adapter into the separated external-offer contract."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from product_resolution.external.contracts import (
    EvaluationLabel,
    ExternalOffer,
    IdentityAttributes,
    ObservedPrice,
    SourceProvenance,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _optional_text(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{field_name} must be text-like or null")
    return str(value)


def _required_id(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("PDC2020-C id must be a non-empty string or integer")
    identifier = str(value).strip()
    if not identifier:
        raise ValueError("PDC2020-C id must be a non-empty string or integer")
    return identifier


def _source_domain(value: Any) -> str | None:
    """Return a normalized HTTP(S) hostname without retaining the raw URL."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise ValueError("PDC2020-C url must be text or null")
    try:
        parsed = urlsplit(value.strip())
        _ = parsed.port
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return None
        host = parsed.hostname.encode("idna").decode("ascii").lower().rstrip(".")
        return host or None
    except (ValueError, UnicodeError):
        return None


def pdc_record_to_external_offer(
    record: Mapping[str, Any],
    *,
    corpus_sha256: str,
    source_member: str,
    row_number: int,
) -> ExternalOffer:
    """Convert one source row while keeping URL, price and labels out of features.

    The observation timestamp is deliberately null because the PDC2020-C record
    schema reviewed here does not provide a verified offer observation timestamp.
    """
    if _SHA256_RE.fullmatch(corpus_sha256) is None:
        raise ValueError("corpus_sha256 must be a lowercase SHA-256 digest")
    member_path = PurePosixPath(source_member)
    if (
        not source_member
        or not member_path.parts
        or member_path.is_absolute()
        or "\\" in source_member
        or any(part in {"", ".", ".."} for part in member_path.parts)
    ):
        raise ValueError("source_member must be a safe relative source path")
    if isinstance(row_number, bool) or not isinstance(row_number, int) or row_number < 1:
        raise ValueError("row_number must be a positive integer")

    offer_id = _required_id(record.get("id"))
    cluster = record.get("cluster_id")
    if cluster is not None:
        cluster_id = _required_id(cluster)
        label = EvaluationLabel(cluster_id)
    else:
        label = None

    identity = IdentityAttributes(
        brand=_optional_text(record.get("brand"), "brand"),
        title=_optional_text(record.get("title"), "title"),
        description=_optional_text(record.get("description"), "description"),
    )
    price = _optional_text(record.get("price"), "price")
    currency = _optional_text(record.get("priceCurrency"), "priceCurrency")
    provenance = SourceProvenance(
        source_dataset="wdc-pdc2020-c",
        source_release="PDC2020-C",
        offer_id=offer_id,
        source_domain=_source_domain(record.get("url")),
        marketplace_id=None,
        merchant_id=None,
        merchant_name=None,
        record_provenance={
            "corpus_sha256": corpus_sha256,
            "source_member": member_path.as_posix(),
            "row_number": str(row_number),
            "record_sha256": hashlib.sha256(
                json.dumps(
                    dict(record),
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
            ).hexdigest(),
        },
    )
    return ExternalOffer(
        identity=identity,
        provenance=provenance,
        observed_price=ObservedPrice(
            price=price,
            currency=currency,
            observed_at=None,
        ),
        evaluation_label=label,
    )
