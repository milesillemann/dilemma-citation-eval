# Data licences

The **code** in this repository is MIT-licensed (see `LICENSE`). The **data** it bundles is listed here with its own terms. Nothing in this repository is a scrape of copyrighted text, and no model weights or training corpora are included.

## Bible texts (`src/dilemma_citation_eval/data/*.tsv.gz`)

One verse per line (`OSIS.key<TAB>text`, e.g. `John.3.16<TAB>For God so loved...`), gzip-compressed. Only the translations below are bundled.

| Translation | File | Status |
|---|---|---|
| Berean Standard Bible (BSB) | `BSB.tsv.gz` | Public domain. Placed in the public domain on 30 April 2023 (see <https://berean.bible/licensing.htm>). |
| King James Version (KJV, 1769 Oxford text) | `KJV.tsv.gz` | Public domain worldwide except the United Kingdom, where the Crown holds letters patent over printing of the KJV. Fine for research and software use elsewhere; check local rules before printing it in the UK. |
| World English Bible (WEB, Protestant canon) | `WEB.tsv.gz` | Public domain (<https://ebible.org/web/>). "World English Bible" is a trademark of eBible.org: do not use the name for a modified text. |
| American Standard Version (ASV, 1901) | `ASV.tsv.gz` | Public domain. |
| Young's Literal Translation (YLT, 1898) | `YLT.tsv.gz` | Public domain. |

The verse-keyed files were produced from the public-domain texts distributed in the open-source `scrollmapper/bible_databases` repository (code under MIT; the texts inside are the public-domain works above) and, for the WEB, from eBible.org.

Copyrighted translations (NIV, ESV, NASB, NKJV, NLT, CSB and similar) are **not** included and must not be added to this repository.

## Benchmark (`benchmarks/openbible_eval_120.jsonl`)

The 120 questions and their gold verse lists are derived from the topic-to-verse vote data published by **OpenBible.info** (<https://www.openbible.info/labs/topic-search/>), licensed **Creative Commons Attribution 4.0 (CC BY 4.0)**.

> **Attribution required:** "Topic and cross-reference data from OpenBible.info (CC BY 4.0)". Keep this credit in any publication, dataset card or derived benchmark.

The verse texts embedded in the benchmark rows are the public-domain BSB, KJV and WEB texts listed above. The benchmark itself (selection, question wording, gold sets) is released under CC BY 4.0, matching its source.

## Summary

| Artifact | Licence |
|---|---|
| Python code, tests, docs | MIT |
| BSB / KJV / WEB / ASV / YLT verse text | Public domain (see KJV note for the UK) |
| `openbible_eval_120.jsonl` (+ manifest) | CC BY 4.0, attribution to OpenBible.info |
