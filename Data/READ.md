Dataset
Source and attribution
The dataset used in this graduation thesis was obtained from the cleaned dataset published by Siddartha Pullakhandam and Susan McRoy (2024). The original data were derived from the National Health and Nutrition Examination Survey (NHANES), conducted by the National Center for Health Statistics (NCHS), Centers for Disease Control and Prevention (CDC).
- Original repository: Classification_of_IDA
- Original data source: NHANES
- Repository license: CC BY 4.0
- Original license notice: LICENSE.md
Dataset overview
Expected filename: cleaned_data_with_categorical_variables.csv
Characteristic	Value
Observations	19,995
Original columns	30
Selected predictor variables	23
Missing values	0
Duplicate rows	0


The binary target is iron deficiency anemia (IDA), encoded as 1 for IDA and 0 for Non-IDA (not classified as IDA).
Class	Count	Proportion
Non-IDA (0)	18,996	95.00%
IDA (1)	999	5.00%
Total	19,995	100.00%


Preprocessing in this study
The notebook uses the cleaned CSV as input. The target is encoded from IDA_status. Seven columns are excluded from the predictor matrix: SEQN, Survey_Year, LBXFER, Anemia_status, ID_status, IDA_status, and IDA_Status.

The data are split into training (80%) and test (20%) sets using stratified sampling with random_state=42. Resampling is applied only to training data within the relevant experimental pipelines. These operations are performed in the notebook rather than by overwriting the input CSV.

Hemoglobin (LBXHGB) is retained as a predictor and also contributes to the target definition. This overlap should be considered when interpreting classification performance.
License and reuse
The original repository declares the Creative Commons Attribution 4.0 International (CC BY 4.0) license. For material covered by this license, sharing and adaptation are permitted with appropriate attribution, a link to the license, and an indication of changes, if any. The original authors retain credit for the published dataset. This thesis does not claim authorship of the source dataset.

Check the original repository for any dataset-specific or third-party notices before redistribution. The repository-level license has been identified, but separate dataset-specific terms have not been independently verified.
Reference
Pullakhandam, S., & McRoy, S. (2024). Classification and explanation of iron deficiency anemia from complete blood count data using machine learning. BioMedInformatics. https://doi.org/10.3390/biomedinformatics4010036.
