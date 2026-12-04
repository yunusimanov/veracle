# veracle

**Honest numbers from LLM judges.**

When a language model grades another model's answers, its mistakes become
part of the result. A lenient judge inflates pass rates, a strict judge
deflates them, and both shrink the differences between models. The usual
confidence interval treats the judge's verdicts as ground truth and is far
too narrow.

veracle provides the missing statistics:

| Step | Question | Tools |
| --- | --- | --- |
| Audit | How often does the judge agree with humans? | `JudgeAudit`, `audit_size`, `judge_consistency` |
| Correct | What is the true pass rate, and how uncertain is it? | `correct_rate`, `ppi_rate`, `compare_rates` |
| Decide | Did the model clear the bar? Is A better than B? | `threshold_decision`, `decide_many` |

Every interval includes the uncertainty of the human audit, and every
yes or no claim comes with a bound on the probability that it is wrong.

## Where to start

Install the package as described in [Installation](installation.md), then
follow the [Quick start](quickstart.md). The [Theory](theory.md) page
derives the formulas.
