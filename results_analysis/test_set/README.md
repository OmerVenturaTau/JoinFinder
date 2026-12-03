# results_analysis/test_set

Fixed test-set metadata and evaluation scripts for Geniza cluster pairs.

- `clusters_images_metadata.csv`: canonical 242-image, 85-cluster retrieval test.
- `clusters_images_metadata_results_pairs.xlsx`: tracked pairwise results workbook.
- `cluster_members.xlsx`: separate, externally supplied 234-image, 86-cluster
  benchmark expected by the code (sheet `dj_v1.1.1_cluster_members`). This
  workbook is absent from this checkout.
- `compare_clusters_pairs.py`: evaluates pair scores/plots.
- `report_db_coverage_stats.py`: summarizes DB coverage and top-K neighbor stats.

The tracked CSV fixes benchmark membership independently of database sampling.
Its image and XML paths refer to the original storage environment. Supply
accessible paths and the checkpoint or database latents for the run.
The CSV contains 242 rows in 85 groups with 2–9 images per group.

### Evaluation protocol

The revision distinguishes closed-set source validation (held-out pages from
known manuscript identities), retrospective manuscript-disjoint source evaluation,
and cross-collection retrieval on the 242-image expert Geniza benchmark.
The historical development process consulted expert-benchmark results. Treat
that benchmark as development-exposed when interpreting the reported results.
Tracking a benchmark during training and using it as a checkpoint-selection
criterion are separate protocol choices. The exact historical selection record
still requires verification.

For expanded-gallery evaluations, keep the expert queries fixed and record the
added candidate IDs and their source collection. Record whether the metric
uses eligible queries within each library condition or a matched-opportunity
comparison. Those protocols define different evaluation populations.

The revision expanded the gallery from 242 to 1,242 pages by adding either
1,000 source pages or 1,000 pages from the Geniza search pool. Queries and
model weights were held fixed. For uncertainty, the revision used 10,000
manuscript-group bootstrap resamples and 100,000 group-level sign flips with
Holm correction for the paired comparisons. The response describes a separate
prepared anonymized group-level manifest. Verify that artifact before citing
it as downloadable.

The tracked CSV and pairwise workbook cover the canonical expert benchmark.
Run-specific manuscript-disjoint identifiers, expanded-gallery candidate lists,
per-query revision outputs, and statistical-analysis artifacts need to be
verified against the corresponding runs before they can support exact replication.
