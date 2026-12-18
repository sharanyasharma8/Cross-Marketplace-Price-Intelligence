# Data integration readiness

## Decision

Data foundation acceptance: passed for the approved unseen configuration. The source-level investigation and focused acceptance evidence support integrating the data foundation into `integration/end-to-end-v1`, subject to keeping the upstream-invalid configurations blocked.

This report does not approve model performance, model training, test scoring, or the use of the blocked configurations. No records were modified and no validator was weakened.

## Revisions and evidence

| Item | Revision / run | Outcome |
|---|---|---|
| Source-level investigation revision | `3538db4142fac2c71fcfabb170b5330c766ee375` | 27/27 configurations investigated; source attribution complete |
| Focused acceptance checkout | `1bfae02c786363b5953c935f5250eb70eacefa9a` | Clean GitHub Actions checkout; 80pair / small / unseen accepted |
| Focused acceptance workflow | Run #1 / 48150769037 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48150769037) | Passed; all steps succeeded |
| Focused acceptance artifact | Artifact 16210342454 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48150769037/artifacts/16210342454) | Three report files only; ZIP SHA-256 `6c408298a402f4f6edadbed0cd7605eb0fc1a5775a4dcea161025473f86eb22d` |
| Full source investigation | Run #40 / 48144220917 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917) | 27/27 profiled; investigation and artifact upload passed; matrix correctly identified 18 integrity failures |
| Investigation evidence artifact | Artifact 16207807777 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220917/artifacts/16207807777) | 58 JSON/Markdown files; 21,342,847 bytes; ZIP SHA-256 `ae7aa744894768a31c1123e071694f3ce756233bcd390ee60d203fb3070237bc` |
| CI on focused-acceptance commit | CI run #537 / 48150769021 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48150769021) | Passed on Python 3.11 and 3.12; 153 tests per version |
| CI on investigation revision | CI run #515 / 48144220955 (Link: Link: https://github.com/sharanyasharma8/Cross-Marketplace-Price-Intelligence/actions/runs/48144220955) | Passed on Python 3.11 and 3.12; 153 tests per version |

The focused acceptance was run in a fresh Actions checkout of `1bfae02c786363b5953c935f5250eb70eacefa9a`. It is the exact code revision tested by workflow run `48150769037`; this report was added after that acceptance run. CI run `48150769021` also ran on that same revision. The earlier source investigation and CI runs are anchored to `3538db4142fac2c71fcfabb170b5330c766ee375`.

## Environment and reproduction

The focused workflow used `ubuntu-latest`, CPython 3.11.18, `actions/checkout@v4`, `astral-sh/setup-uv@v5`, and the repository's locked dependency set.

Commands executed:

```bash
uv python install 3.11
uv sync --locked --no-dev

uv run --no-sync python scripts/download_wdc.py \
  --dataset 80pair \
  --data-dir data/raw/wdc-products

uv run --no-sync python scripts/profile_wdc.py \
  --data-dir data/raw/wdc-products/extracted \
  --task pairwise \
  --corner-case-percent 80 \
  --development-size small \
  --evaluation unseen \
  --output-dir reports/data-quality/wdc-focused-acceptance
```

A post-profile assertion step independently loaded all three typed partitions, recomputed the source partition hashes, re-ran `validate_splits`, checked the manifest/archive provenance, inspected the canonical `Offer` / `OfferFeatures` dataclass fields, and projected every offer occurrence through `offer_to_features(..., profile="identity")`. The workflow did not train a model or score the test split.

### Focused acceptance result: 80pair / small / unseen

Result: PASS

| Check | Measured result |
|---|---|
| Official archive URL | `https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/80pair.zip` |
| Archive size | 21,985,075 bytes |
| Archive SHA-256 | `b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a` |
| Manifest | URL, byte size, local SHA-256, timestamp/integrity marker checked successfully |
| ZIP integrity | Full ZIP CRC test passed |
| Train / validation / test rows | 2,500 / 2,500 / 4,500 |
| Train labels (0 / 1) | 2,000 / 500 |
| Validation labels (0 / 1) | 2,000 / 500 |
| Test labels (0 / 1) | 4,000 / 500 |
| Entity membership | Unseen: 0 of 500 test entities overlap development |
| Offer / ordered-pair / unordered-pair overlap | Zero across train-validation, train-test, and validation-test |
| Partition provenance | All three loaded source hashes recomputed and matched |
| Identity feature projection | 19,000 offer endpoint occurrences checked |
| Model training / test scoring | Not performed |

Partition SHA-256 values:

| Partition | Selected official member | SHA-256 |
|---|---|---|
| Train | `wdcproducts80cc20rnd000un_train_small.json.gz` | `1915a92de76ddbf63a6c4d7ff3162df98f505033a8ad12ee7072b78b083d77c6` |
| Validation | `wdcproducts80cc20rnd000un_valid_small.json.gz` | `892e8d39cc8230dce5039a4bded16be1237d5c5c37b94a37404226d349ef3df8` |
| Test | `wdcproducts80cc20rnd100un_gs.json.gz` | `258f9b408e715410f07480bf4ad39788a10d5cee1512e322091de43dafae1297` |

The acceptance assertion verified the canonical `Offer` field contract: `offer_id`, `brand`, `title`, `description`, `price`, `price_currency`, `product_entity_id`, and `source_fields`. The identity-only `OfferFeatures` projection contains only `brand`, `title`, and `description`; price, currency, offer identifiers, entity identifiers, labels, and split metadata are excluded from that model-facing projection.

### CI result

On commit `1bfae02c786363b5953c935f5250eb70eacefa9a`, run `48150769021` passed both matrix jobs:

- Python 3.11.18: Ruff lint, Ruff format check (85 files), strict mypy (47 source files), 153 tests passed.
- Python 3.12.16: Ruff lint, Ruff format check (85 files), strict mypy (47 source files), 153 tests passed.

The full-matrix workflow's top-level conclusion is a failure by design when the quality runner detects invalid source partitions. It profiled all 27 cells, wrote the reports, then returned non-zero because 18 configurations violate the split contract. The separate raw-source investigation step and report artifact upload both succeeded. This status must not be misrepresented as a lint, typing, download, loader, or test-suite regression.

## Benchmark configuration disposition

The 27 configurations are the Cartesian product of archive family (20pair, 50pair, 80pair), development size (small, medium, large), and evaluation mode (seen, half-seen, unseen).

Eligible for empirical evaluation: all nine unseen configurations.

| Archive | Eligible development sizes |
|---|---|
| 20pair | small, medium, large |
| 50pair | small, medium, large |
| 80pair | small, medium, large |

Blocked: all eighteen seen and half-seen configurations.

| Archive | Blocked development sizes |
|---|---|
| 20pair | small, medium, large, for both seen and half-seen |
| 50pair | small, medium, large, for both seen and half-seen |
| 80pair | small, medium, large, for both seen and half-seen |

The validation distinguishes product-entity membership from offer/pair split isolation:

- Seen mode expects 100% of test product entities to occur in development.
- Half-seen mode expects 50% test entity membership.
- Unseen mode expects zero test-entity overlap with development.
- Those entity membership rules do not relax offer isolation. Offer IDs must remain disjoint across train, validation, and test for every mode. Ordered pair IDs and unordered offer-pair identities are checked separately.
- The source investigation found four shared offer IDs between validation and test in every seen configuration. The half-seen configurations contained 202–380 shared offer IDs, with train/test and validation/test boundary overlaps, as well as ordered and/or unordered pair reuse. All nine unseen cells had zero offer, ordered-pair, and unordered-pair overlap.

The 18 failures are already present in the original JSON members in the acquired archives. The investigation found no archive/member selection errors, no source-to-loader identifier mismatches, no source pair-ID construction mismatches, and no local partition-hash mismatches. The source report retains 29,169 distinct affected raw source rows as evidence.

Do not delete, filter, reassign, regenerate, or rewrite official records to force a pass. Do not loosen the validator. The blocked cells stay blocked unless an authoritative corrected release or source explanation resolves the conflict.

## Archive provenance versus publisher authentication

The archive SHA-256 values above, and those in the source investigation, are the digests of the bytes retrieved and recorded in the local downloader manifest. The manifest confirms the configured source URL, retrieval timestamp, byte size, local digest, and local integrity marker. ZIP CRC verifies internal member consistency.

WDC does not publish signed upstream archive checksums in the evidence reviewed. Therefore these checks establish reproducible local byte provenance and archive/member integrity; they do not authenticate the bytes against a publisher-signed checksum. An authoritative upstream checksum or corrected source release remains an external dependency for resolving the blocked configurations.

## Shared-contract compatibility

The PR #7 comparison is against `integration/end-to-end-v1` at `e9d243e15a922ba1fae25c403f17dbf093811482`. At the comparison reviewed, PR #7 was ahead of that base and not behind it.

- `src/product_resolution/schema.py` is byte-identical on the integration base, PR #7, and PR #8. No shared dataclass fields or schema names are changed by this data-foundation branch.
- Public loader signatures remain stable: `load_pairwise(path, config, split)`, `load_multiclass(path, config, split)`, and `load_benchmark_split(data_dir, config, split)` still return the same typed example shapes.
- The loader hardening rejects malformed identifiers (including null, blank, boolean, or unsupported types) rather than silently coercing them. This is intentional data-boundary strictness, not an interface change.
- The canonical `Offer` continues to expose `offer_id`, identity text, price/currency, `product_entity_id`, and source fields. The explicit identity feature projection continues to exclude IDs, labels, entity metadata, price, and currency.
- PR #8's retrieval and pairwise experiment code consumes the existing `Offer`, `PairwiseExample`, `OfferFeatures`, and identity-feature helper; its retrieval modules do not require a loader rewrite. PR #7 does not change any retrieval, reranking, clustering, classical-model, or Transformer implementation.
- README changes occupy separate sections. PR #7's README edit documents data acquisition/quality reporting; PR #8's README edit changes the project description. Reconcile the two normally during integration; no source-level API conflict was identified.

No breaking change to shared schemas or loader interfaces was identified. PR #8 still needs its integration checks rerun after the data branch is integrated because it was developed against the pre-integration base.

## Integration risks and required order

1. Integrate PR #7 into `integration/end-to-end-v1` first, after review. Keep the 18 invalid configurations explicitly blocked and preserve the focused acceptance workflow and investigation report.
2. Update PR #8's branch against the integration head containing PR #7. Resolve any ordinary documentation/workflow context conflicts without changing Account 2 retrieval modules solely to accommodate data-loader hardening.
3. Re-run PR #8 CI and its WDC Block / pairwise retrieval validations on the integrated base. Its existing WDC Block benchmark artifact is separate from, and does not clear, the WDC Products seen/half-seen split failures.
4. Allow downstream classical/Transformer integration only against approved data configurations and their own independent checks. Do not present the data acceptance result as model-performance evidence.

Remaining risks are limited and explicit: the 18 source configurations remain blocked; publisher-authenticated archive checksums are unavailable in the reviewed source; PR #8 must be revalidated after rebasing/updating against the new integration base. No code or data change in this workstream resolves those external or downstream conditions.

## Review boundary

PR #7 is prepared for review on `integration/account1-data-quality`. This work does not merge PR #7, PR #8, or any branch into `main`. It does not train models, score a test set, or make claims about model performance.

## Shared feature-contract revision after the original focused run

The original focused real-data acceptance run (#1) validated archive provenance, all three unseen partitions, disjointness and the identity projection on the PR #7 revision. At that historical revision, OfferFeatures still had optional price/currency attributes, which were asserted to be None for identity features. PR #12 subsequently tightened the public dataclass itself to exactly brand, title and description. The focused acceptance workflow has therefore been updated to assert exactly those three fields and the absence of price/currency attributes. Its push trigger now includes the integration and shared-contract branches, and manual dispatch is enabled so the stricter schema can be validated with the existing 80pair/small/unseen acceptance without rerunning the 27-cell source investigation.