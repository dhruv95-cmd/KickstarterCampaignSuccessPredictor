# Methodology and reproducibility

## Outcome and partitions

Define success as a completed campaign labeled successful (goal reached); failed campaigns are the negative class. Exclude canceled, live, suspended and unresolved rows. Use the original random seed 810 with a stratified 80/20 random split: 265,340 development and 66,335 reserved test rows before consistency checks. The final cleaned sample contains 265,332 development and 66,332 test rows. The team also compared models trained on historical 2009–2016 observations with 2017 validation observations, using matched development-only random validation size rather than treating the temporal holdout as the final test.

## Feature engineering and leakage

- Outcomes: remove inconsistent state/pledge/goal records and duplicate IDs; check that post-outcome columns cannot enter the feature matrix.
- Funding and location: check positivity and currency consistency, flag extreme goals, log-transform the local-currency goal, and map broken country codes to Unknown.
- Dates: remove impossible date records and derive duration, launch year/month/weekday, and over-60-day flags.
- Name: trim whitespace; create counts for length, words, punctuation, capitalization and missing titles.
- Model encoders and scalers are fitted inside training pipelines, not on validation/test data. Compare encodings and feature selection inside development only.

## Classification

Baseline: always predict failure (ROC AUC = 0.5), as well as a goal-only logistic model. Full models include regularized logistic, KNN, SVC, Naive Bayes, Decision Tree, Random Forest and Histogram Gradient Boosting. Use ROC AUC as the primary ranking metric and also compare accuracy, balanced accuracy, precision, recall and F1. Compare models on shared folds and common subsets; sample smaller sets for expensive SVC. Evaluate class weighting separately rather than confusing ranking gains with threshold-dependent gains.

The final model is Histogram Gradient Boosting without class weights, with cutoff 0.50 determined using development results. The original notebook bootstraps 1,000 paired test outcomes/probabilities to estimate a 95% AUC interval without retraining the model.

## Regression

Fit funding-multiple models on successful campaigns; compare Linear Regression, Ridge, Lasso and Random Forest against a 1.17x fixed benchmark. Compare downstream dollar forecasts on a common validation set: P(success) × goal with no multiplier, fixed multiplier, and predicted multiplier. Evaluate RMSE and R² in dollar units. Multiplicative error scales with large funding goals; tiny goals can create extreme target ratios.

## Reproduction boundaries

The portfolio notebook is adapted from the original team's completed Colab notebook. Code that saved split IDs to team Drive now writes local CSVs; private instructional links and stored outputs are removed. The original notebook preserves historical output and attribution. Install requirements first, then run the notebook from top to bottom. The complete run has not been rerun during the portfolio packaging, and environment dependencies are listed without invented historical version pins.
