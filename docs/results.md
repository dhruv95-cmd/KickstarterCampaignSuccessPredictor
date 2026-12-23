# Results And Business Interpretation

## Held-Out Test

The final Histogram Gradient Boosting model (no class weights) was evaluated on 66,332 reserved campaigns after model selection. ROC AUC = 0.7505 (95% bootstrap CI 0.7468–0.7544); accuracy = 69.1%, precision = 64.5%, recall = 52.0% at threshold 0.50. The original always-fail baseline has 59.6% accuracy but detects zero winners.

## Decision Thresholds

AUC describes ranking across thresholds. At a chosen threshold, the business objective determines which errors to penalize. For logistic regression on 53,067 validation rows:

| Cutoff | Successful campaigns caught | False alarms |
|---|---:|---:|
| 0.33 | 79% | 14,840 |
| 0.50 | 49% | 6,282 |
| 0.67 | 19% | 1,626 |

A platform identifying creators for assistance can prioritize recall; an investor concerned about false-positive opportunities might favor higher precision. These are illustrative historical tradeoffs, not operational recommendations without assessing costs and current data.

## Classification Vs. Amount Prediction

The simple probability × goal forecast achieved the lowest dollar RMSE: $104,457. A fixed 1.17x multiple yielded $106,627, and a Random Forest predicted multiple yielded $269,264. All three dollar approaches had negative R². Modeling the ratio more accurately did not necessarily translate to better monetary decisions.

## Insights And Limitations

A one-standard-deviation increase in log funding goal was associated with about 39% lower odds in the logistic model, controlling for its other modeled features. This is an association rather than a causal estimate. Music and Publishing illustrate how success varies by category even in the same goal band (53.3% and 31.1% for $5,000–$10,000 in historical development data). The dataset is historical and US-heavy. No modern validation, creator history, reward quality or marketing data is included.

## Reusable Metrics

- [Classification comparison CSV](../results/classification_auc.csv)
- [Dollar forecast CSV](../results/funding_forecast_rmse.csv)
- [Final presentation](final-presentation.pdf)
