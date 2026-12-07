# Iron-Deficiency-Anemia-Classification

Comparative Analysis of Class Imbalance Handling Techniques for Machine Learning-Based Iron Deficiency Anemia Classification

Purwanti Nurthifal · Department of AI and Big Data, Soonchunhyang University · 2026

# Research overview
Iron deficiency anemia (IDA) classification is challenging when positive cases represent only a small fraction of the dataset. A classifier may achieve high overall accuracy while missing minority-class cases. This study compares data-level, algorithm-level and decision-level approaches to class imbalance using Logistic Regression (LR) and Gradient Boosting (GB).
The objective is to examine the precision–recall trade-off and determine whether classification threshold adjustment alone can provide a competitive alternative to conventional imbalance-handling techniques under the experimental conditions of this study.

Dataset
The cleaned dataset was obtained from Pullakhandam and McRoy (2024), based on the National Health and Nutrition Examination Survey (NHANES).

| Characteristic | Value |
| --- | ---: |
| Observations | 19,995 |
| Original columns | 30 |
| Selected predictors | 23 |
| Non-IDA (0) | 18,996 (95%) |
| IDA (1) | 999 (5%) |
| Training observations | 15,996 |
| Test observations | 3,999 |

Non-IDA means not classified as iron deficiency anemia. See [dataset documentation](Data/README.md) for attribution, preprocessing and license information. The source repository declares CC BY 4.0; any dataset-specific or third-party terms should be checked before redistribution.

Experimental design
Two classifiers are evaluated with four training configurations each, producing eight pipelines.
Approach	Method	LR	GB
Reference	Baseline (no imbalance handling)	Yes	Yes
Data-level	Random Oversampling (ROS)	Yes	Yes
Data-level	SMOTE	Yes	Yes
Algorithm-level	Class Weight	Yes	Yes


Class weighting is implemented through class_weight for LR and balanced sample_weight for GB. Resampling and fold-specific weighting are restricted to training data.
Experimental workflow
1. Inspect the dataset, define the binary target and select predictors.
2. Perform an 80:20 stratified train–test split (random_state=42).
3. Evaluate eight pipelines using stratified five-fold cross-validation at threshold 0.50.
4. Generate training-set out-of-fold (OOF) probabilities for each pipeline.
5. Conduct two distinct threshold analyses:
   - Exploratory F1 optimization: adjust only the LR and GB baselines using OOF probabilities, searching 0.05–0.95 in increments of 0.01.
   - Recall-constrained selection: search thresholds 0.01–0.99 in increments of 0.01 across all eight pipelines; maximize precision subject to recall ≥ 0.95. Ties are resolved using F2, recall and threshold in descending order.
6. Compare the ten exploratory configurations and evaluate the OOF-selected configuration on the test set without test-based threshold reselection.
7. Conduct exploratory paired McNemar tests with Holm correction and paired bootstrap analysis (2,000 resamples).
Evaluation metrics include precision, recall, F1, F2, ROC-AUC and Average Precision (AP). The notebook retains the legacy column name PR_AUC for AP calculated with average_precision_score, not trapezoidal PR-curve area.
Results
All tables below report the original experimental results used in the thesis.
Five-fold cross-validation
Mean validation metrics at the default threshold of 0.50:
Model	Method	Precision	Recall	F1	ROC-AUC	AP
LR	Baseline	0.7907	0.6007	0.6826	0.9845	0.7951
LR	ROS	0.4732	0.9687	0.6356	0.9854	0.7860
LR	SMOTE	0.4986	0.9575	0.6553	0.9851	0.7923
LR	Class Weight	0.4754	0.9700	0.6378	0.9855	0.7877
GB	Baseline	0.7780	0.7146	0.7445	0.9899	0.8365
GB	ROS	0.5988	0.9587	0.7367	0.9856	0.8290
GB	SMOTE	0.6702	0.8810	0.7612	0.9896	0.8221
GB	Class Weight	0.5984	0.9549	0.7353	0.9865	0.8315


Exploratory baseline threshold adjustment
Thresholds were selected by maximizing F1 on training OOF predictions. The following scores are from the test set.
Model	Threshold	Precision	Recall	F1
LR Baseline	0.50	0.7793	0.5650	0.6551
LR Baseline	0.22	0.6783	0.7800	0.7256
GB Baseline	0.50	0.7766	0.7300	0.7526
GB Baseline	0.33	0.7102	0.8700	0.7820


GB Baseline at 0.33 achieved the highest test F1 among the ten exploratory configurations. This is distinct from the final recall-constrained model selection.
Final model selection
The highest-precision eligible configuration in the training OOF search was Gradient Boosting Baseline at threshold 0.21, with precision 0.6303, recall 0.9537 and F2 0.8649.

Its test-set performance was:
Metric	Score
Classification threshold	0.21
Precision	0.6346
Recall	0.9550
F1-score	0.7625
F2-score	0.8674
ROC-AUC	0.9895
Average Precision	0.8244


Confusion matrix (test set)
Actual / Predicted	Non-IDA	IDA
Non-IDA	3,689	110
IDA	9	191


The selected configuration correctly identified 191 of 200 IDA cases, meeting the recall requirement on the test set while producing 110 false positives.
Statistical comparisons
All six exploratory McNemar comparisons between F1-optimal baselines and default-threshold imbalance-handling configurations were significant after Holm correction at the 0.05 level. In five of six comparisons, the individual paired bootstrap 95% confidence intervals indicated lower F1 and higher recall for imbalance handling relative to the F1-optimal baseline. The GB SMOTE intervals included or touched zero.

These tests concern the exploratory configurations, not statistical superiority of the final GB Baseline at threshold 0.21. McNemar tests paired correctness rather than recall or F1 specifically.
Key findings
- At threshold 0.50, imbalance handling increased recall but reduced precision relative to the corresponding baseline in cross-validation.
- Adjusting the baseline threshold improved test F1 for both classifiers without resampling or class weighting.
- Under the predefined OOF recall constraint, GB Baseline at threshold 0.21 provided the highest precision among eligible configurations.
- Threshold adjustment can be a competitive alternative under these experimental conditions; the preferred approach depends on the evaluation objective and the acceptable precision–recall trade-off.

## Repository structure

```text
iron-deficiency-anemia-classification/
├── README.md
├── IDA_Classification.ipynb
├── requirements.txt
├── data/
│   ├── README.md
│   └── cleaned_data_with_categorical_variables.csv
└── results/
    └── figures/
        ├── confusion_matrix.png
        ├── experimental_workflow.png
        └── threshold_analysis.png
```

The CSV may be obtained from the original repository if it is not redistributed here. The dependency file is intended to document a tested environment once finalized. Running the notebook generates research figures in results/figures/, including OOF precision comparison, threshold trade-off, final confusion matrix and exploratory F1 comparison.

installation and usage
Use Python 3 and install the required packages:

```python -m pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn scipy statsmodels jupyter```

Once the repository's dependency file is finalized, use python -m pip install -r requirements.txt instead.
1. Download or clone the repository.
2. Obtain cleaned_data_with_categorical_variables.csv from the original data repository under the applicable terms and place it in data/.
3. From the repository root, launch jupyter notebook and open IDA_Classification.ipynb.
4. Execute cells in order in a fresh kernel. In Google Colab, upload the notebook and CSV to the working directory.
The archived notebook already contains the original outputs; execution is not required to inspect them. Preserve a copy before rerunning.

Research limitations
- Hemoglobin is both a predictor and a component of the IDA target definition, which limits interpretation as independent clinical diagnosis. Ferritin is excluded from the predictors.
- No external validation or systematic hyperparameter optimization was performed.
- Standard SMOTE does not explicitly preserve categorical feature semantics.
- The test set was previously inspected in exploratory comparisons and is not a fully untouched independent holdout.
- Bootstrap intervals are individual intervals without multiplicity adjustment. The statistical comparisons do not evaluate the final threshold of 0.21.
This project is an academic classification experiment, not a clinically validated diagnostic tool.

# Reproducibility note
The notebook preserves the original thesis outputs. Documentation and supporting code for file paths, figure export, fonts and model lookup were revised for repository use without regenerating those outputs.

Subsequent Google Colab executions completed but produced variations in some Gradient Boosting results, including GB ROS cross-validation and test metrics, GB ROS and GB Class Weight OOF thresholds, and related statistical comparisons. The selected final model, threshold and reported final test metrics remained unchanged. For example, the GB ROS OOF threshold changed from 0.57 to 0.62, while the selected GB Baseline threshold remained 0.21.

The exact cause of these variations has not been established. The original software environment was not fully recorded. A fixed random state of 42 is retained, but exact numerical reproducibility across environments has not been established. The results presented here are historical thesis results rather than a claim of exact replication.
Reference and attribution
Pullakhandam, S., & McRoy, S. (2024). Classification and explanation of iron deficiency anemia from complete blood count data using machine learning. BioMedInformatics. https://doi.org/10.3390/biomedinformatics4010036
- Original research repository
- NHANES — CDC
- [Dataset documentation and attribution](data/README.md)
- CC BY 4.0 license (declared by the source repository; not a blanket license for this thesis or repository)

  
Author

Purwanti Nurthifal

Department of AI and Big Data

Soonchunhyang University, South Korea

