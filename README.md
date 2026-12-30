# Credit-card default: finding more missed cases

This academic project explores how a model can identify people in a historical dataset who missed a credit-card payment. The aim is to show the trade-off between catching more defaults and wrongly flagging more people who do not default. It is not a lending tool.

## Choosing a cutoff

The original project used logistic regression. This revision compares it with a gradient-boosted tree model. A cutoff decides when to flag a client: lower cutoffs catch more defaults but produce more false alarms.

The tree model and its cutoff were selected using 6,000 validation records. To balance catching defaults with limiting false alarms, the cutoff maximises F1, a measure combining precision and recall. The selected cutoff was **29%**. This is a chosen balance for an educational project, not a universally optimal decision: real-world costs and priorities may call for a different cutoff.

| On the same 6,000 test records | Original, 50% cutoff | Revised, 29% | Revised, 30% | Revised, 35% |
| --- | ---: | ---: | ---: | ---: |
| Defaults caught (out of 1,313) | 300 | 742 | 729 | 665 |
| Defaults missed | 1,013 | 571 | 584 | 648 |
| Non-defaults wrongly flagged | 127 | 674 | 635 | 504 |
| Overall correct | 81.0% | 79.3% | 79.7% | 80.8% |
| Flagged cases that actually defaulted | 70.3% | 52.4% | 53.4% | 56.9% |

The selected model catches 442 more defaults than the original but wrongly flags 547 more non-defaults. Higher accuracy alone is not the goal. Probabilities were not calibrated, so the cutoff should not be treated as a validated estimate of real-world risk.

The data are from Taiwan in 2005, and random splits do not establish performance on future borrowers or other populations. No fairness or calibration evaluation has been completed. Demographic variables are used as features; that raises fairness and legal questions. The original test set was inspected in an earlier logistic-model iteration and the 30% and 35% test results were later inspected, so it is not a pristine final audit. A fresh independent, preferably time-based dataset is needed before drawing strong conclusions. This project is not a lending tool.

## How to run it

1. Download the Excel dataset from [UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), and rename it `credit_default_data.xls` in this folder.
2. Install the packages: `python -m pip install -r requirements.txt`.
3. Run `python improved_model.py`. The results are saved in `outputs/model_metrics.json`.

The original submitted analysis is in `credit_default_analysis.py`. The revision uses 18,000 records for training, 6,000 for validation and 6,000 for testing. It compares logistic regression with a gradient-boosted tree model; three tree settings are compared using validation average precision, and the balanced cutoff is selected using validation F1. The original and revised models use the same test records.

## Data credit

Yeh, I. (2009), *Default of Credit Card Clients* [dataset], UCI Machine Learning Repository, https://doi.org/10.24432/C55S3H. The data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data file is linked rather than included.
