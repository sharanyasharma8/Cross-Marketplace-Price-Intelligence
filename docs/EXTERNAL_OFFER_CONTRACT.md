# External offer contract and feature boundary

This contract supplements the current WDC \`Offer\` model. It does not modify or replace \`product_resolution.schema.Offer\`, its loader, official benchmark partitions or the \`OfferFeatures\` identity-only allow-list.

## Four independent data groups

| Group | Fields | Purpose | Predictive matching features? |
|---|---|---|---|
| Predictive identity | \`brand\`, \`title\`, \`description\` | Offer content used to compare product identity | **Yes; only these three fields** |
| Source provenance | \`source_dataset\`, \`source_release\`, source-scoped stable \`offer_id\`, \`source_domain\`, optional \`marketplace_id\`, optional \`merchant_id\`, optional \`merchant_name\`, source record hash/path/row reference | Audit and identify source records | **No** |
| Observed-price metadata | original \`price\`, explicit \`currency\`, \`observed_at\` timestamp | Currency-safe price and temporal freshness analysis | **No** |
| Ground-truth entity label | \`product_entity_id\` | Labelled benchmark join and evaluation only | **No** |

\`ExternalOffer\` stores these groups in frozen dataclasses: \`IdentityAttributes\`, \`SourceProvenance\`, \`ObservedPrice\` and optional \`EvaluationLabel\`. \`predictive_identity()\` returns only the identity group. Provenance, price, timestamp and label are not flattened into a feature dictionary.

## Canonical identifiers and provenance

An offer ID is unique only within its dataset/release namespace. Compose a stable canonical key from \`(source_dataset, source_release, offer_id)\`; do not assume a source integer/string ID is globally unique. Preserve its source representation.

Record provenance should include source dataset/release, archive or shard SHA-256, archive member/file and row ordinal when available. Never embed a raw product URL in a public report. Keep source URLs only in the local access-controlled raw source file, and write a minimal derived hostname sidecar only where permitted.

\`source_domain\` is the hostname parsed from a source URL. It does not imply a marketplace platform, legal merchant, country, parent company or seller identity. These must be sourced independently or left null. Never infer country from currency or top-level domain.

## Price and time semantics

Preserve \`price\`, \`currency\` and \`observed_at\` exactly as supplied. Null remains null. Do not infer currency, apply FX, parse ambiguous locale formats into invented values, or replace an old snapshot with current time. If a source has no timestamp, \`observed_at = null\`.

## Labels and leakage boundary

\`product_entity_id\` is evaluation-only. It must not enter identity normalization, retrieval, model features, thresholds, clustering features or candidate selection unless a separate authorized supervised-learning protocol explicitly allows it. A dataset's \`product_id\` is a source ID and is not automatically this project's gold \`product_entity_id\`.

## Validation requirements for future adapters

- Reject duplicate JSON object keys, blank IDs and unsupported ID types.
- Namespace offer IDs by dataset and release.
- Distinguish identical duplicate IDs from conflicting records and snapshots.
- Preserve price/currency/timestamp verbatim; surface inconsistent snapshots rather than silently choosing one.
- Preserve archive/shard provenance; verify byte size and SHA-256 before parsing.
- Require core identity and offer identifiers, while allowing explicitly nullable metadata.
- Keep raw URLs in local access-controlled storage; emit only the minimum authorized provenance sidecar.
- Keep provenance, prices, timestamps and labels out of the predictive view by construction, and test the boundary.


## PDC2020-C mapping adapter

\`product_resolution.external.pdc_record_to_external_offer\` maps one PDC2020-C source row into the separated contract. Callers must pass the source corpus SHA-256, source member identifier and one-based row number. The adapter validates identifiers and provenance, normalizes only the URL hostname, and discards the exact URL. It preserves price and currency as source text; because the reviewed PDC2020-C offer record does not provide a verified observation timestamp, \`observed_at\` remains null. The source \`cluster_id\` is carried only as an optional \`EvaluationLabel\`, never as identity text.

The PDC row digest uses canonical JSON serialization. The adapter does not set marketplace or merchant IDs/names because URL host alone cannot establish those identities.
