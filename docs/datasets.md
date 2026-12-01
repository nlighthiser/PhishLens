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
