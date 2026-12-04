# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-04

### Added

- `JudgeAudit`: sensitivity, specificity and Youden's index of an LLM judge
  from a human audit, with exact intervals and cluster-robust variances.
- `audit_by_group` and `judge_consistency` to test whether the judge errs
  equally for every model.
- `audit_size`, `corrected_std_error` and `naive_bias` for audit planning.
- `correct_rate`: Rogan-Gladen correction with delta method or (cluster)
  bootstrap uncertainty that includes the audit.
- `ppi_rate`: prediction-powered correction when the audit is a random
  subsample of the evaluation.
- `compare_rates`: corrected difference between two models, paired or
  unpaired.
- `threshold_decision`, `decide_many` and `adjust_pvalues`: pass, fail or
  inconclusive decisions with Holm, Bonferroni or Benjamini-Hochberg
  multiplicity control.
- `veracle correct` and `veracle audit-size` command line interface.
- `simulate_evaluation` for simulation studies.

[Unreleased]: https://github.com/yunusimanov/veracle/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yunusimanov/veracle/releases/tag/v0.1.0
