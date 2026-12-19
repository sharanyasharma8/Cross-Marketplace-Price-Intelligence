# External source provenance and marketplace coverage decision

**Audit date:** 10 December 2026  
**Scope:** WDC Products PDC2020-C source URL recovery and Pricelists.org Global Product / Global Offer release 2026-11.2.

## Executive decision

| Candidate | Decision | Reason |
|---|---|---|
| WDC Products pairwise IDs joined to PDC2020-C | **Schema-level GO; empirical join pending** | The official documentation says pairwise and PDC corpus records share the unique offer \`id\`; PDC2020-C exposes the source \`url\`. A streaming exact-ID join is feasible. The 4.3 GB corpus has not been downloaded and scanned in this environment, so coverage, duplicate conflicts, source-host counts, cross-host entities and price coverage are deliberately **not reported as measured**. |
| Pricelists.org Global Product + Global Offer 2026-11.2 | **NO-GO for acquisition, integration and redistribution pending written clarification** | Dataset pages and release manifests say CC-BY-4.0, but the publisher's current license page/footer says CC BY-SA with additional restrictions possible. Terms require Operator consent for automated collection outside its API. Zenodo record-level Rights metadata could not be independently confirmed. Public merchant/source and geographic fields are insufficient for marketplace evaluation. |

The repository's existing \`Offer\` schema and WDC loaders are unchanged. A separate external-offer contract and a local-only WDC join auditor are proposed. The auditor stores raw URLs only in the local downloaded corpus and emits a minimum sidecar containing offer ID, source hostname, resolution status, row count and cluster-ID agreement. It does not publish corpus rows, exact URLs or a measured sidecar.

## 1. WDC PDC2020-C source join

### Official facts and join feasibility

The [official WDC Products documentation](https://webdatacommons.org/largescaleproductcorpus/wdc-products/index.html) says the benchmark contains 11,715 offers and 2,162 product entities. The records were extracted from Common Crawl in 2020 from 3,259 e-shops using Schema.org product annotations. Pairwise benchmark files store offer IDs with \`_left\` / \`_right\` suffixes. The documentation states these IDs uniquely identify offers; \`url\` is present in the PDC2020 corpus and points to the webpage from which the offer was extracted. PDC2020-C is the cleansed source corpus underlying WDC Products, and the official page provides a 4.3 GB compressed download. See the official field descriptions and download table: [WDC Products, sections 2 and 5](https://webdatacommons.org/largescaleproductcorpus/wdc-products/index.html).

The [official PDC sample](https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/sample_corpus.json) demonstrates a row containing \`id\`, \`cluster_id\`, \`price\`, \`priceCurrency\` and \`url\`. It establishes record shape, not selected-benchmark join coverage.

**Feasibility conclusion:** exact string-normalized equality of the pairwise endpoint \`id\` to the corpus \`id\` is the correct candidate join. This is a deterministic key join, not fuzzy matching. Duplicate IDs and conflicting records must be detected; no arbitrary URL is selected when source records conflict.

### What has and has not been measured

| Requested measurement | Status |
|---|---|
| Selected offer-ID inventory | Implemented from all rows in official \`20pair.zip\`, \`50pair.zip\` and \`80pair.zip\`; needs local archives |
| ID coverage / unmatched IDs | Implemented; not measured on the real 4.3 GB corpus in this environment |
| Duplicate corpus IDs / duplicate rows / conflicting records and domains | Implemented; not measured on the real corpus |
| Missing and malformed URLs | Implemented as record counts and offer-resolution statuses; not measured |
| Distinct source hosts and offers per host | Implemented; not measured |
| Product entities with offers across multiple hosts | Implemented only when PDC and benchmark cluster IDs agree; not measured |
| Same-currency, positive numeric prices across at least two hosts | Implemented only for unique snapshots that exactly agree with benchmark price/currency; no FX or locale guessing; not measured |
| Entities with insufficient host or same-currency price coverage | Implemented; not measured |

**Why metrics are not claimed:** the working container had no usable outbound network or Git clone access and could not acquire PDC2020-C or the three official pairwise ZIPs. The sample is not a substitute for the complete corpus. No coverage percentage, host count, duplicate count or multi-host entity count is inferred from that sample or WDC's 3,259-e-shop extraction statement.

### Streaming and local storage

Run:

\`\`\`bash
uv run --no-sync python scripts/audit_wdc_pdc2020c_domains.py --download
\`\`\`

This downloads the official PDC2020-C corpus to \`data/raw/pdc2020-c/wdcproducts_corpus_with_url.json.gz\` and missing pairwise ZIPs to \`data/raw/wdc-products/\`. Directories are created with owner-only permissions where supported; raw files are set to mode \`0600\`. \`data/raw/\` and \`data/processed/\` are already gitignored.

The auditor builds a selected ID set from the pairwise ZIPs and streams the gzip JSONL corpus line by line. It does not decompress the full corpus to disk or load it into memory. It retains only selected-ID diagnostics. It validates ZIP CRCs, rejects duplicate archive members and unsafe member paths, rejects duplicate JSON keys and non-finite JSON constants, and downloads atomically through a temporary \`.part\` file.

Outputs stay under \`data/processed/wdc-pdc2020c-domain-audit/\`:

- \`wdc_pdc2020c_domain_audit.json\` and \`.md\`: aggregate quality/coverage metrics, local corpus SHA-256, local pairwise archive sizes/hashes and host counts. Exact source URLs are never copied to these reports.
- \`offer_to_source_domain.jsonl\`: one row per selected offer ID with hostname only, resolution status, PDC row count, cluster-ID agreement and whether its unique price/currency snapshot matches the pairwise record. No URLs, paths, identity text, price, currency or merchant name are included. File mode is \`0600\`; output directory mode is \`0700\` where supported.

Resolution statuses distinguish \`resolved_unique\`, \`resolved_duplicate_identical\`, \`conflicting_source_records\`, \`conflicting_domains\`, \`missing_source_record\`, \`missing_url\` and \`malformed_url\`. No arbitrary conflicting source row is selected. PDC/benchmark \`cluster_id\` disagreements are surfaced and excluded from entity-coverage calculations.

To use already acquired files:

\`\`\`bash
uv run --no-sync python scripts/audit_wdc_pdc2020c_domains.py \\
  --corpus data/raw/pdc2020-c/wdcproducts_corpus_with_url.json.gz \\
  --benchmark-dir data/raw/wdc-products
\`\`\`

### Meaning and limitations of a recovered host

A URL hostname identifies the website host referenced by a source record. It does **not** prove a legal merchant, marketplace platform, parent company or country. A website can host multiple merchants; a merchant can operate multiple domains; and a marketplace can host many sellers on one domain. The sidecar is therefore named \`offer_to_source_domain\`, not \`offer_to_marketplace\`.

Host extraction preserves the full hostname in lowercase IDNA form rather than collapsing subdomains or guessing a registrable parent. Country is never inferred from currency or TLD. Price/currency are used only for a same-currency coverage diagnostic, not as matching features. Same-currency price coverage additionally requires a unique numeric snapshot that exactly agrees with the pairwise benchmark snapshot.

WDC's reviewed official benchmark and download pages do not provide an explicit data licence for PDC2020-C. The WDC source-code repository's BSD-3-Clause notice is not treated as a licence for the separate corpus. No blanket redistribution or commercial-use claim is made. Keep corpus, raw URLs and hostname sidecar local pending authoritative data-rights review. SHA-256 digests provide local byte provenance, not publisher-signed authenticity.

## 2. Pricelists.org Global Product and Global Offer due diligence

### Release and schema

The publisher pages identify both candidate releases as \`2026-11.2\`:

- [Global Product](https://www.pricelists.org/en/datasets/global-products): 10,636,629 records, 120 files, 1,439.5 MB.
- [Global Offer](https://www.pricelists.org/en/datasets/global-offers): 49,816,260 records, 432 files, 1,611.1 MB.

The publisher manifests contain release IDs, generation timestamps, record counts, byte sizes, shard SHA-256 values and a dataset-level \`license: CC-BY-4.0\` entry:

- [Global Product 2026-11.2 manifest](https://pricelists.org/datasets/releases/pricelists-global-products/2026-11.2/manifest.json), generated 2026-11-23 19:23:32 UTC.
- [Global Offer 2026-11.2 manifest](https://pricelists.org/datasets/releases/pricelists-global-offers/2026-11.2/manifest.json), generated 2026-11-23 20:50:19 UTC.

The publisher cites [Zenodo DOI 10.5281/zenodo.24482447 (Product)](https://doi.org/10.5281/zenodo.24482447) and [10.5281/zenodo.24482759 (Offer)](https://doi.org/10.5281/zenodo.24482759). Direct Zenodo record/API pages could not be retrieved in this audit, so the actual Zenodo Rights metadata and any record/file-level licence metadata were **not** independently confirmed. Zenodo's own guidance says reuse depends on the licence recorded in the record's Rights section and that mixed per-file licences are possible ([Zenodo reuse guidance](https://support.zenodo.org/help/en-gb/2-content/21-can-i-get-permission-to-use-a-specific-record); [Zenodo mixed-licence guidance](https://help.zenodo.org/docs/deposit/describe-records/licenses/)). A publisher manifest string is not a substitute for inspecting the deposited record and file-level terms.

### Licence conflict and publisher terms

The catalogue and both release manifests display \`CC-BY-4.0\`. In contrast, the publisher's [Licenses page](https://pricelists.org/en/licenses/) and dataset-page footers describe price data as covered by a **Creative Commons Attribution-ShareAlike** licence with “additional restrictions possible”. The publisher's [Terms of Service](https://pricelists.org/en/terms) (last updated 20 May 2026) state at clause 5.2 that automated collection outside the provided API requires Operator consent; clause 8.2 defers data licensing to the Licenses page.

The statements are not sufficiently reconciled to approve acquisition, modification, commercial use or redistribution. CC-BY and CC-BY-SA impose different downstream obligations; the latter ordinarily requires adaptations to be shared under the same licence. Added-restriction wording and the API-consent clause also need interpretation. This audit does not decide which statement legally controls.

**Required before reconsideration:** obtain written publisher confirmation that identifies both \`2026-11.2\` releases and their exact Zenodo record/file IDs; confirms the controlling licence for each dataset and all shards; lists attribution and modification notices; clarifies ShareAlike obligations and additional restrictions; confirms whether commercial use and redistribution of originals and derivatives are allowed; and confirms whether static release downloads require separate consent or whether the API clause applies only to scraping.

### Merchant, source and geography qualification

| Concept | Global Product | Global Offer | Research qualification |
|---|---|---|---|
| Stable identifiers | \`product_id\`, \`gtin\`, \`mpn\` | \`offer_id\`, \`product_id\` | Publisher dataset keys. \`product_id\` is publisher-defined, not independently established gold truth for this project. GTIN/MPN have their own validation caveats. |
| Identity text | \`brand\`, \`name\` | \`merchant_name\` | Product \`name\` is merchant-feed text; the publisher says it is responsible for verifying redistribution rights. |
| Merchant identity | Aggregate \`seller_count\` | \`merchant_name\` string | No stable merchant ID in the public offer schema. Names can be aliased or duplicated; independence cannot be verified from these fields alone. |
| Price | \`price_snapshot\`, \`currency\`, \`price_observed_at\` | \`price\`, \`currency\`, \`observed_at\` | Historical snapshots; preserve values as supplied. No FX or freshness assumptions. |
| Source link | \`product_url\`, \`best_offer_url\`, \`live_data_url\` | \`offer_url\` redirect | Raw affiliate URLs are not published. Redirects are not the merchant source domain. |
| Geography | No country field | No country field | Dataset is partitioned by listing currency, not country. Do not infer geography from currency. |

The publisher says stores submit offers and its systems validate, deduplicate and standardize the data. It describes \`seller_count\` as its own measure of independent sellers. These are publisher assertions; without stable merchant keys or source URLs this audit cannot independently test seller independence, aliases, parent companies or marketplace ownership. A merchant name is not a platform ID.

Price observations are snapshots, not current values. The Product page reports that as measured on 2026-09-21 only 1.4% had refreshed within 48 hours and 8.1% within 30 days; the Offer page says most offers are older than a month. A freshness policy and renewed observations would be needed for live comparison.

### Pricelists decision

**NO-GO for acquisition into this repository, adapter activation, training/evaluation or redistribution.** Reconsider only after written licence/terms clarification and verification of Zenodo Rights and file-level terms. Even then, public fields do not establish marketplace domains or country, and neither \`product_id\` nor \`merchant_name\` may be treated as this project's gold entity or stable merchant/platform ID without independent validation.

## 3. Final foundation decision

PDC2020-C is the only investigated candidate with a source URL field that appears joinable to WDC benchmark offers through a shared offer ID. This is a promising **source-domain recovery path**, but the empirical join remains pending. A recovered hostname supports website-origin analysis, not necessarily marketplace platform identity.

Pricelists.org is not an approved fallback. Its reuse permissions conflict, Zenodo rights metadata remain unverified, merchant records do not disclose raw source domains, and its product IDs are not independently established gold labels.

Until the PDC scan is run and the source-host unit of identity validated, the project must not claim measured multi-marketplace coverage or production-grade cross-marketplace price intelligence.
