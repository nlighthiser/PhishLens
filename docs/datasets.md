# PhishLens Training Datasets

## Website Detection

### PhiUSIIL Phishing URL Dataset

- Source: UCI Machine Learning Repository
- Authors: Arvind Prasad and Shalini Chandra
- Total records: 235,795
- Legitimate URLs: 134,850
- Phishing URLs: 100,945
- License: CC BY 4.0
- DOI: 10.1016/j.cose.2023.103545
- URL: https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset

## Email Detection

### MeAJOR Email Corpus

- Source: Zenodo
- Institution: Polytechnic of Porto
- Total records: 108,685
- Content: Anonymized legitimate and phishing emails
- DOI: 10.5281/zenodo.18471483
- URL: https://zenodo.org/records/18471483

## SMS Detection

### SMS Phishing Dataset for Machine Learning and Pattern Recognition

- Source: Mendeley Data
- Authors: Sandhya Mishra and Devpriya Soni
- Total records: 5,971
- License: CC BY 4.0
- DOI: 10.17632/f45bkkt8pr.1
- URL: https://data.mendeley.com/datasets/f45bkkt8pr/1

### SMS Spam Collection

- Source: UCI Machine Learning Repository
- Total records: 5,574
- URL: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

## Dataset Management

Raw datasets are stored locally on the Linux backend server and excluded from version control.

Dataset preprocessing will include:

- Missing value analysis
- Duplicate detection
- Label normalization
- Data leakage prevention
- Feature extraction
- Training, validation, and testing separation
- Class imbalance analysis

## Security and Privacy

Suspicious URLs will be processed as text without visiting the associated websites.

Raw emails, SMS messages, and phishing URLs will not be uploaded to GitHub. Dataset attribution and applicable licensing requirements will be preserved.

## Additional URL Training Dataset

### LegitPhish Dataset — Version 2

- Source: Mendeley Data
- Authors: Rachana Potpelwar, Uday Kulkarni, and Jaishri Waghmare
- Reported records: 101,219
- License: Creative Commons Attribution 4.0 International
- DOI: 10.17632/hx4m73v2sf.2
- URL: https://data.mendeley.com/datasets/hx4m73v2sf/2

### Purpose

The original PhiUSIIL dataset contains structural differences between legitimate and phishing URLs that may introduce dataset bias.

LegitPhish provides additional URL examples intended to improve the diversity and generalization of the PhishLens website classifier.

### Data Management

- Original classification labels are converted to the standardized PhishLens format.
- Duplicate inputs and conflicting classifications are removed.
- Registered domains are grouped to reduce data leakage.
- Original validation and testing partitions are protected.
- Additional validation and testing partitions are created.
- Original training datasets and baseline models are preserved.
- Raw and processed datasets remain excluded from version control.

### Evaluation

Models trained on the improved dataset will be compared with the original classifiers. Performance measurements will include precision, recall, F1 score, average precision, false positive rates, and false negative rates.

Dataset diversity, domain concentration, and source-specific biases will also be evaluated before selecting a deployment model.

## PhreshPhish Dataset

- Source: Hugging Face
- Repository: phreshphish/phreshphish
- License: CC BY 4.0
- Published version: 1.0.1
- Research paper: arXiv:2507.10854
- URL: https://huggingface.co/datasets/phreshphish/phreshphish

### Purpose

PhreshPhish is used to investigate and reduce
structural biases identified in the earlier
URL training datasets.

Only URL, classification label, and collection
date fields are retrieved.

### Data Separation

The official training source is divided into
training, validation, and calibration partitions.

The official testing source remains reserved
for final evaluation.

Overlapping domains and identical inputs are
removed to reduce data leakage.

Historical models and dataset partitions are
preserved for comparative research.

### Security

Suspicious URLs are processed as text only.
No malicious webpages are intentionally visited.
Raw datasets and generated models remain local.
