# Shark Tank Vs. The Crowd
## Predicting Kickstarter Campaign Success At Launch

**Boston University Questrom School of Business | BA810: Supervised Machine Learning | Fall 2026**

Can we estimate the probability that a crowdfunding campaign reaches its goal before it receives its first pledge? Can we also estimate how much money it will raise?

This team project uses historical Kickstarter data to evaluate classification and regression models with a strict launch-day information boundary. The business objective is decision support for campaign creators, crowdfunding platforms and investors, not a promise of future funding.

### Project At A Glance

| Metric | Result |
|---|---:|
| Original campaigns (2009–early 2018) | 378,661 |
| Completed campaigns with success/failed labels before consistency checks | 331,675 |
| Campaigns reaching goal | 40.4% |
| Median funding goal (USD, development data) | $5,000 |
| Final cleaned development rows | 265,332 |
| Final locked test rows | 66,332 |
| Best test ROC AUC (Histogram Gradient Boosting) | **0.7505** |
| 95% bootstrap confidence interval | 0.7468–0.7544 |
| Test accuracy / recall / precision at 0.50 cutoff | 69.1% / 52.0% / 64.5% |

**Main takeaway:** launch-day information provides a useful ranking of likely successes, but the tested funding amount forecasts are not reliable enough to promise dollar outcomes.

### Explore The Project

- [Original completed Google Colab notebook (with recorded outputs)](https://colab.research.google.com/drive/18BITs9FToBJ0CZBDDw4ToNm7Dgdq0uIw)
- [Portable portfolio notebook](notebooks/kickstarter_success_prediction.ipynb)
- [Full final presentation (16 slides)](docs/final-presentation.pdf)
- [Selected LinkedIn slides](docs/linkedin-selected-slides.pdf)
- [Methodology and reproducibility](docs/methodology.md)
- [Detailed results and decision implications](docs/results.md)
- [Dataset: Kickstarter Projects (Mouillé, 2018)](https://www.kaggle.com/datasets/kemical/kickstarter-projects)

### The Business Problem

Kickstarter campaigns follow an all-or-nothing funding model. A creator who sets an unrealistically high goal risks receiving no funds, while choosing too low a goal may fail to cover delivery costs. A model can help prioritize early review and identify campaigns that may need support, provided its limitations and false-positive/false-negative costs are understood.

We studied two questions:

1. **Classification:** will a campaign meet or exceed its funding goal?
2. **Funding forecast:** can probability of success and a predicted funding multiple produce an accurate estimate of expected dollars?

### Data And Features

The dataset contains 15 original columns. We restricted the model to information knowable at launch:

- Campaign goal in local currency, log-transformed; currency and country.
- Category and subcategory (15 broad categories and 159 subcategories).
- Launch date, deadline, campaign duration and derived calendar features.
- Campaign title length, word count, punctuation, all-caps and missing-title flags.

End-of-campaign pledged amounts, backers, state and realized USD conversions are excluded as model inputs. They are used only as targets, consistency checks or descriptive summaries. This prevents outcome leakage.

The original data has 22 countries and 14 currencies, but approximately 79% of development campaigns were US-based.

### Modeling Workflow

1. Retain only successful and failed campaigns; sort IDs and stratify the random split by outcome.
2. Reserve 20% for testing; use the development partition for all modeling and tuning.
3. Clean outcomes, geographic/currency data, dates and title features through reusable functions.
4. Apply shared preprocessing and model pipelines; use seed 810 and consistent stratified five-fold development cross-validation.
5. Compare model performance on a common 50,000-campaign sample; assess temporal generalization using past years and 2017.
6. Select the final model and cutoff before evaluating the untouched test set.
7. Evaluate classification and funding forecasts separately; interpret the business costs of errors.

### Classification Results

The following comparisons use the same 50,000 development campaigns; these are rounded cross-validation ROC AUC scores, not final-test results.

| Model | ROC AUC |
|---|---:|
| Histogram Gradient Boosting | 0.748 |
| Logistic Regression | 0.727 |
| Random Forest | 0.711 |
| Decision Tree | 0.688 |
| Gaussian Naive Bayes | 0.656 |
| Goal-only Logistic Regression | 0.630 |
| K-Nearest Neighbors (k=5) | 0.629 |
| Always predict failure | 0.500 |

Support Vector Classifiers were evaluated on a smaller sample due to runtime, so they are not listed as directly comparable in this table.

ROC AUC captures ranking: a value of 0.75 means the model ranks a randomly selected successful campaign above a randomly selected failed campaign approximately 75% of the time. This is not the same as 75% accuracy. Our final test accuracy was 69.1%, compared with an always-fail baseline of about 59.6%.

### Funding Forecasts

We compared approaches based on expected funding = probability of success × funding goal × funding multiple.

| Forecast method | Validation dollar RMSE |
|---|---:|
| Probability × goal (no multiple) | **$104,457** |
| Probability × goal × 1.17 fixed multiple | $106,627 |
| Probability × goal × Random Forest predicted multiple | $269,264 |

All three approaches had negative R² on the evaluated validation set, performing worse than a mean-based predictor in squared-error terms. The Random Forest improved estimates of the funding ratio yet amplified errors when applied to large goals. This is why a model should be evaluated in the units of the actual business decision.

### Practical Interpretation

- The funding goal was the strongest controllable predictor in the models; larger goals were associated with a lower probability of reaching them.
- Category matters. Historical campaigns asking $5,000–$10,000 succeeded 53.3% of the time in Music versus 31.1% in Publishing.
- Threshold choice matters: ranking performance alone does not prescribe when to flag a campaign. A platform offering coaching may accept more false alarms to capture more viable campaigns.
- A creator should start with the minimum budget that realistically delivers the project, not a model-generated funding promise.

### My Contribution: Dhruv Thakkar

My work focused on three sections of the team notebook:

- **Section 3.2 — Data preparation:** audited funding goals, country and currency; flagged 520 goals under $10 and 90 above $10 million in the development data; handled 167 broken country codes; implemented and validated geographic and monetary feature engineering.
- **Section 5 — Success prediction:** developed shared preprocessing and Logistic Regression pipeline helpers, evaluated the always-fail and goal-only benchmarks, compared KNN and linear/RBF SVC, and tuned logistic regularization.
- **Section 8 — Dollar forecasts:** modeled successful campaigns' funding multiples using Linear Regression, Ridge, Lasso and Random Forest; evaluated a 1.17x benchmark and compared the downstream dollar forecasts.

The project connects my professional background in insurance and risk advisory to model evaluation, evidence-based decisions and communicating uncertainty.

### Reproduce The Work

The original notebook is a shared, completed course artifact. The portfolio copy retains the modeling logic and authorship, removes saved cell outputs and private course links, and replaces team Drive split exports with local CSV exports. It is not a newly benchmarked run.

1. Clone the repository and create a Python environment.
2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   jupyter notebook notebooks/kickstarter_success_prediction.ipynb
   ```

3. Run cells in order. KaggleHub downloads the 2018 CSV from the cited dataset; internet access is required.
4. Full cross-validation, tuning and bootstrap evaluation may take substantial time. The final-test cell guards against repeated evaluation in one session.

For quick review, use the original Colab notebook and the presentation above. Exact historical library versions were not recorded; reproducibility may vary with versions or upstream dataset changes.

### Limitations

- Historical data ends in early 2018; it may not represent current platform behavior.
- The US-heavy sample limits geographic generalization.
- Available features omit video quality, rewards, creator history, detailed text meaning and marketing.
- Classification performance does not establish causal effects or guarantee an individual campaign's outcome.
- Dollar errors are strongly influenced by outliers; all tested dollar forecasts had negative R².
- Pledges and all-or-nothing expected amounts are not net cash received after fees or payment failures.

### Team And Sources

Original team: **Adrian Marcell, Ruining Shan, Omar Tawfik and Dhruv Thakkar** (BA810 Team B1-06). See the notebook's contribution statement and AI-use disclosure for details of each person's work. This is a personal portfolio presentation of collaborative academic work, not a solo project.

Data source: Mouillé, M. (2018). *Kickstarter Projects* [Data set], Kaggle. https://www.kaggle.com/datasets/kemical/kickstarter-projects

No original dataset is redistributed here. No open-source license is asserted for shared team work; obtain the team's approval before broader redistribution.
