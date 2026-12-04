# Phishing Detector App

## About the Project

The Phishing Detector App is an Android application that I developed to help people identify potential phishing attempts through websites, emails, and text messages. As a cybersecurity major at Illinois State University, I wanted to create something that could help people protect themselves online, regardless of how much experience they have with technology.

One of my main goals for this project was to train my own machine learning models instead of relying on an existing AI service to determine whether something is phishing. I used Android Studio to develop the application and set up a separate Linux computer to host the backend, machine learning models, and database.

As I continued working on the project, I came up with more ideas for features that could make the application more useful. This included allowing users to upload screenshots, take pictures, scan documents, and verify email addresses using a database containing 10,000 companies.

I plan to continue working on this project after the semester ends and eventually expand it into more than just an Android application.

## Project Name Change

Originally, this project was named PhishLens. During development, I found out that there was already an existing company using that name. I decided to change the name to Phishing Detector App to avoid any confusion between my project and the company.

Some of the original files, folders, package names, and Linux services still reference PhishLens because they were created before I decided to change the name. They are all part of the same project.

My project is not affiliated with the existing company.

## Application Features

- Website phishing detection
- Email phishing detection
- SMS and text message phishing detection
- Automatic content type detection
- Phishing risk scores from 0 to 100
- Screenshot scanning
- Camera and image scanning
- PDF, TXT, and EML file scanning
- Optical character recognition (OCR)
- Company email domain verification
- Database containing 10,000 companies
- Remote connection to a dedicated Linux server
- Individually trained machine learning models

## Artificial Intelligence

For this project, I used supervised machine learning. I collected datasets containing examples of legitimate and phishing websites, emails, and text messages.

I decided to train three separate models because websites, emails, and text messages all have different characteristics that can be used to identify phishing attempts.

I used Python and scikit-learn to develop, train, and evaluate the models. Throughout the project, I trained multiple versions of the models to see which ones performed the best.

### AI Models

| Model | Technology |
|---|---|
| Website | Logistic Regression and Extra Trees ensemble |
| Email | Logistic Regression ensemble with TF-IDF |
| SMS | Logistic Regression ensemble with TF-IDF |
| SMS V4 | Incremental linear text classification |

### AI Techniques Used

- Supervised machine learning
- Binary classification
- Ensemble learning
- Word and character TF-IDF
- Feature extraction
- Probability calibration
- Classification thresholds
- Dataset cleaning
- Data preprocessing
- Model evaluation
- Data leakage prevention

### Use of Generative AI During Development

Throughout the development of this project, I used generative AI as a resource when I was stuck, had questions, or needed help troubleshooting an issue. The application itself does not rely on ChatGPT or any other generative AI API to make phishing predictions. Instead, it uses machine learning models that I trained and evaluated specifically for this project.

## AI Model Performance

Below are the results from evaluating the machine learning models.

| Metric | Website | Email | SMS V4 |
|---|---:|---:|---:|
| Accuracy | 89.60% | 98.08% | 99.13% |
| Precision | 98.17% | 98.22% | 93.02% |
| Recall | 76.30% | 97.49% | 98.77% |
| F1 Score | 85.87% | 97.85% | 95.81% |
| ROC-AUC | 97.67% | 99.79% | 99.97% |
| Evaluation Records | 110,204 | 7,830 | 805 |

The website and SMS results are from testing datasets, while the email results are from a validation subset. These results represent the performance of the individual models and not necessarily the overall accuracy of the entire application.

### SMS Model Improvements

One of the models I wanted to improve was the SMS model. Scam messages are constantly changing, and I wanted the model to be able to recognize more recent examples of phishing and scam messages.

I added 8,264 modern scam examples to the training data and compared the updated model to the original model.

| Metric | Original SMS | SMS V4 |
|---|---:|---:|
| Accuracy | 98.39% | 99.13% |
| Precision | 86.96% | 93.02% |
| False Positives | 12 | 6 |
| Modern Scam Recall | 93.61% | 98.06% |

The updated model reduced false positives by 50% on the original testing dataset.

I also tested the model against a separate dataset containing 2,067 modern scam messages. The original model missed 132 messages, while the updated model only missed 40.

Since this dataset only contained malicious messages, it was used to evaluate recall rather than overall accuracy.

I selected SMS V4 for integration into the application, although the version currently running on the live server still needs to be confirmed.

## System Architecture

For this project, I decided to use two separate computers. My main computer runs Windows and is where I develop and test the Android application. My second computer runs Ubuntu Linux and acts as the server for the application.

I wanted to use a separate server because it allows me to make changes to the backend and machine learning models without having to completely rebuild the Android application every time.

It also gave me an opportunity to learn more about Linux, server administration, networking, and how applications communicate with servers.

```mermaid
flowchart TD
    A[Android Application] --> B[HTTPS Connection]
    B --> C[Tailscale Funnel]
    C --> D[Linux Backend API]
    D --> E[Website AI Model]
    D --> F[Email AI Model]
    D --> G[SMS AI Model]
    D --> H[OCR Service]
    D --> I[Company Database]
    E --> J[Analysis Results]
    F --> J
    G --> J
    H --> J
    I --> J
    J --> A
```

### Windows Development Computer

- Windows operating system
- Android Studio
- Kotlin
- Jetpack Compose
- Gradle
- Android Emulator
- BlueStacks

### Linux Backend Server

- HP laptop
- Ubuntu 24.04 LTS
- Intel Core i5-1135G7 processor
- 8 logical CPU threads
- Approximately 12 GB of RAM
- Approximately 512 GB of storage
- Python
- FastAPI
- SQLite
- Tailscale

## Required APIs and Services

| API or Service | Purpose |
|---|---|
| FastAPI | Allows the Android application to communicate with the backend. |
| Uvicorn | Runs the Python backend server. |
| Tailscale Funnel | Allows the application to connect to the server remotely. |
| Wikidata | Provides company and website information for the database. |
| Android Camera Interfaces | Allows users to take pictures within the application. |
| Android Storage Access Framework | Allows users to select and upload files. |
| Tesseract OCR | Extracts text from images and screenshots. |

### Backend API Endpoints

| Endpoint | Purpose |
|---|---|
| GET /health | Checks whether the server and models are running. |
| POST /v1/analyze | Analyzes websites, emails, and text messages. |
| POST /v1/domain | Performs domain analysis. |
| POST /v1/extract | Extracts text from uploaded files. |
| POST /v1/sender | Verifies company email domains. |

## Required Accounts

| Account | Purpose |
|---|---|
| GitHub | Stores the project code, documentation, and development history. |
| Tailscale | Allows remote connectivity to the Linux server. |

There is no paid AI API account required for this application. The machine learning models are hosted on my own Linux computer.

## Required Software and Platforms

### Android Development

- Android Studio
- Android SDK
- Kotlin
- Jetpack Compose
- Material Design 3
- Gradle
- Java Development Kit (JDK)
- Android Emulator
- BlueStacks

### Backend Development

- Ubuntu Linux
- Python
- FastAPI
- Uvicorn
- SQLite
- systemd
- OpenSSH
- Tailscale

### Machine Learning and Data Processing

- scikit-learn
- Pandas
- NumPy
- skops
- Tesseract OCR
- Poppler
- Pillow

### Version Control

- Git
- GitHub
- GitHub CLI

## Repository Structure

| Directory or File | Purpose |
|---|---|
| ai/ | Machine learning code and resources. |
| backend/ | Backend application and API code. |
| backups/ | Development backups. |
| config/ | Project configuration files. |
| database/ | Company database resources. |
| datasets/ | Training and testing dataset resources. |
| docs/ | Additional project documentation. |
| logs/ | Development and testing logs. |
| scripts/ | Training, installation, and utility scripts. |
| requirements.txt | Required Python dependencies. |
| pytest.ini | Python testing configuration. |
| README.md | Main project documentation. |

Some of the files and configurations still reference the original PhishLens name.

## Training Data

To train the machine learning models, I collected datasets containing both legitimate and phishing content.

I wanted the datasets to contain different types of phishing attempts so the models would not only recognize one specific type of scam.

Some examples of the content included in the datasets are:

- Legitimate website URLs
- Phishing website URLs
- Legitimate emails
- Phishing emails
- Legitimate text messages
- Scam text messages
- Fake account notifications
- Fraudulent payment requests
- Fake delivery notifications
- Account verification scams
- Other social engineering attempts

### Dataset Preparation

Before I could train the models, I needed to clean the datasets and make sure the information was organized properly.

This included:

- Removing duplicate records
- Removing invalid labels
- Removing conflicting classifications
- Checking for missing information
- Separating legitimate and phishing content
- Creating training datasets
- Creating validation datasets
- Creating testing datasets
- Checking for potential data leakage

### Dataset Sizes

The following are dataset sizes recorded during the earlier stages of development.

| Dataset | Original Records | Cleaned Records |
|---|---:|---:|
| Website | 235,795 | 235,370 |
| Email | 108,685 | 104,529 |
| SMS | 5,971 | 5,797 |

Additional data was collected during later stages of development, so these numbers do not represent every record used in later model versions.

I wanted to make sure that the models were being tested on information they had not already seen during training. This was important because testing a model using the same information it was trained on could make the results look better than they actually are.

Dataset-related resources are included in the repository. The original dataset sources, licenses, and redistribution permissions still need to be fully documented.

## Training the AI

I used Python and scikit-learn to train the machine learning models.

Throughout the project, I trained multiple versions of each model and compared the results to determine which version I wanted to use.

### Training Process

1. Collect datasets containing legitimate and phishing content.
2. Inspect and organize the datasets.
3. Remove duplicate and invalid records.
4. Separate the training, validation, and testing datasets.
5. Check for potential data leakage.
6. Extract features from the data.
7. Train the machine learning models.
8. Evaluate the models.
9. Calibrate the probabilities.
10. Determine classification thresholds.
11. Compare the different versions of the models.
12. Select the best-performing models.
13. Integrate the models into the backend.
14. Test the models through the Android application.

One thing I learned while training the models was that adding more data does not always mean the model will perform better.

I trained newer versions of the website and email models, but some of the newer versions actually performed worse than the original models.

Instead of using the newest versions just because they were newer, I decided to keep the versions that performed better.

This was especially important for a cybersecurity application because I wanted to reduce false positives while still being able to detect phishing attempts.

## Company Verification Database

Another feature I wanted to include was the ability to check whether an email address appears to belong to the company it claims to be from.

I created a SQLite database containing 10,000 company reference records using information primarily collected from Wikidata.

The user can enter the name of a company and an email address. The backend then compares the domain of the email address against the information stored in the database.

### Verification Process

1. The user enters the company name.
2. The user enters the email address.
3. The backend searches for the company in the database.
4. The backend extracts the domain from the email address.
5. The domain is compared against the company's reference information.
6. The application returns the verification result.

### Example Tests

| Company | Email Address | Expected Result |
|---|---|---|
| Microsoft | account-security-noreply@accountprotection.microsoft.com | Domain Match |
| Microsoft | support@example.org | Domain Mismatch |
| PayPal | security@paypal.com.example.org | Domain Mismatch |
| State Farm | demo@statefarm.com | Domain Match |

This feature does not guarantee that an email is legitimate. Even if the domain matches the company, there is still a possibility that the email address was spoofed or that an account was compromised.

The purpose of this feature is to give users more information when deciding whether an email might be suspicious.

## Optical Character Recognition (OCR)

I wanted users to have more options than just copying and pasting text into the application.

There are situations where someone might receive a screenshot, a picture, or a document containing suspicious information. Instead of requiring them to manually type everything into the application, I wanted them to be able to upload the file.

I used Tesseract OCR to extract text from images and screenshots. The extracted text can then be sent to the appropriate machine learning model for analysis.

### Supported File Types

- PNG
- JPEG
- WebP
- PDF
- TXT
- EML
- Camera photographs
- Screenshots

### Current OCR Limitations

- Maximum file size of approximately 5 MiB.
- PDF processing is limited to the first three pages.
- OCR is currently configured for English.
- Text extraction depends on the quality of the image.
- Blurry images may produce inaccurate results.
- The application does not currently scan executable files for malware.

## Development Issues and Solutions

Throughout this project, I ran into a lot of different issues. Some were related to Android development, while others were related to Linux, networking, machine learning, and GitHub.

Below are some of the main issues I encountered and how I worked through them.

| Issue | Solution |
|---|---|
| Needed a separate backend server | Installed Ubuntu on a separate HP laptop. |
| Connecting my Windows and Linux computers | Configured SSH and Tailscale. |
| IP addresses changing | Used Tailscale for more consistent connectivity. |
| Application could not connect from other networks | Configured Tailscale Funnel. |
| Having to manually start the server | Configured systemd services. |
| JAVA_HOME errors | Corrected the Java environment configuration. |
| Android application crashing | Reviewed and corrected application package configurations. |
| Duplicate training data | Removed duplicate records before training. |
| Invalid dataset labels | Removed invalid and conflicting classifications. |
| Potential data leakage | Added dataset separation and leakage checks. |
| Website risk scores were confusing | Investigated the model labels and probability calibration. |
| Website V4 performed worse | Kept the better-performing existing model. |
| Email V4 performed worse | Kept the better-performing existing model. |
| SMS model missed newer scams | Added modern scam examples and trained an updated model. |
| OCR was not working | Installed Tesseract and the required dependencies. |
| Application interface was cluttered | Redesigned the application interface. |
| Company database was too small | Expanded it to 10,000 company records. |
| Sender verification needed to be improved | Separated sender verification from phishing content analysis. |
| GitHub authentication problems | Reconfigured GitHub CLI authentication. |
| Linux file permission issues | Investigated file ownership and permissions. |
| Did not have a physical Android phone | Used Android Emulator and BlueStacks. |
| Original project name was already being used | Changed the name to Phishing Detector App. |

### Linux Server and Remote Connectivity

One of the biggest issues I ran into was figuring out how to make the application work when the device running the application and the Linux server were not connected to the same Wi-Fi network.

Originally, I was using local IP addresses to connect to the server. This worked when both computers were on the same network, but it caused problems when switching networks.

I ended up using Tailscale and Tailscale Funnel to create a more consistent way for the application to connect to the backend.

I also set up SSH so that I could work on the Linux computer remotely from my Windows computer.

This made development a lot easier because I could work on both parts of the project without constantly switching between computers.

### Machine Learning Performance

Another issue I ran into was trying to improve the performance of the machine learning models.

At first, I thought that adding more training data would automatically improve the models. However, after training and comparing multiple versions, I found that this was not always the case.

Some newer models had worse performance than the previous versions.

I learned that it was important to look at more than just accuracy. I also needed to consider precision, recall, false positives, and false negatives.

### Android Development

Throughout the Android development process, I ran into several build and configuration issues.

One of the issues was related to JAVA_HOME, which prevented the application from building properly. I corrected the Java environment configuration so I could continue developing the application.

I also had issues with application package names and the application not starting correctly.

Since I do not own an Android phone, I used Android Emulator and BlueStacks to develop and test the application.

### OCR Implementation

When I first started working on the image scanning feature, the backend was not properly extracting text from images.

After troubleshooting the issue, I found that some of the required OCR dependencies were missing from the Linux computer.

I installed Tesseract and the additional dependencies before continuing to test the image and document scanning features.

### GitHub and Version Control

I also ran into issues with GitHub authentication and Linux file permissions.

I had to troubleshoot GitHub CLI authentication so that I could continue uploading changes to the repository.

Using GitHub throughout this project helped me keep track of changes and maintain documentation of the work I was doing.

It also allowed me to keep backups of earlier stages of the project in case something went wrong while making changes.

## Security and Privacy

Since this is a cybersecurity application, I wanted to consider the security of the application itself.

I did not want to create an application that was supposed to help people protect their information while putting their information at risk.

### Security Measures

Security measures implemented or considered during development include:

- HTTPS communication
- SSH key-based authentication
- Network access restrictions
- API rate limiting
- File upload size restrictions
- Input validation
- Separate OCR processing
- Self-hosted machine learning models
- Keeping private credentials separate from public source code

### Privacy Considerations

- Submitted content is processed by the Linux backend.
- Uploaded files are intended to be processed temporarily.
- Users are not required to connect their personal email accounts.
- The application does not automatically monitor text messages.
- No external generative AI API is required to make phishing predictions.
- Private credentials should not be uploaded to GitHub.
- Users should avoid submitting passwords or other sensitive personal information.

Although I considered security throughout the development of this project, the application has not gone through a complete production-level security audit.

## Installation

### Clone the Repository

```bash
git clone https://github.com/nlighthiser/Phishing-Detector-App.git
cd Phishing-Detector-App
```

### Backend Requirements

- Ubuntu Linux
- Python
- Python virtual environment
- Required Python dependencies
- Trained machine learning model artifacts
- SQLite company database
- Tesseract OCR
- Poppler
- Tailscale

### Create a Python Virtual Environment

```bash
python3 -m venv .venv
```

Activate the virtual environment.

```bash
source .venv/bin/activate
```

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Install OCR Dependencies

```bash
sudo apt update
sudo apt install tesseract-ocr poppler-utils
```

### Check Backend Services

The following commands can be used to check the services on my configured Linux server.

```bash
systemctl is-active phishlens-api
systemctl is-active phishlens-public
systemctl is-active phishlens-ocr
```

These services still use the original PhishLens name because they were configured before I changed the project name.

The corresponding systemd services must already be installed and configured before these commands can be used.

### Check Tailscale Connectivity

```bash
tailscale status
sudo tailscale funnel status
```

These commands can be used to check whether Tailscale is running and whether the Funnel connection is configured properly.

### Android Application Installation

1. Obtain the compiled Android APK.
2. Transfer the APK to an Android device or emulator.
3. Install the application.
4. Make sure the Linux backend is running.
5. Make sure the application is configured with the correct backend address.
6. Open the application.
7. Enter or upload content for analysis.

An internet connection is currently required because the machine learning models are hosted on the Linux computer instead of directly on the Android device.

Additional configuration files, trained model artifacts, database files, and Android source files may be required to recreate the complete development environment.

Cloning the repository alone does not automatically install the entire working application.

## How to Use the Application

### Website Analysis

1. Open the application.
2. Enter or paste a suspicious website URL.
3. Submit the URL for analysis.
4. Review the phishing risk score and results.

### Email Analysis

1. Copy the contents of a suspicious email.
2. Paste the email into the application.
3. Submit the email for analysis.
4. Review the results.

### SMS Analysis

1. Copy a suspicious text message.
2. Paste the message into the application.
3. Submit the message for analysis.
4. Review the phishing risk score.

### Screenshot and Document Analysis

1. Select the option to upload a file or take a picture.
2. Select a supported image or document.
3. Submit the file for text extraction.
4. Review the extracted information and analysis results.

### Company Email Verification

1. Open the company verification feature.
2. Enter the name of the company.
3. Enter the email address.
4. Submit the information.
5. Review whether the email domain matches the company's reference information.

## Testing

Throughout the development of this project, I tested different parts of the application to make sure they were working properly.

I tested the machine learning models individually before integrating them into the backend. I also tested communication between the Android application and the Linux server.

### Testing Categories

- Legitimate website analysis
- Phishing website analysis
- Legitimate email analysis
- Phishing email analysis
- Legitimate text message analysis
- Scam text message analysis
- Company domain matching
- Company domain mismatching
- Screenshot text extraction
- Document text extraction
- Remote server connectivity
- Backend API availability
- Machine learning model availability
- Android application startup
- File processing

### Machine Learning Evaluation Methods

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrices
- False positive rates
- False negative rates
- Data leakage checks

### Backend Testing

Python testing scripts are included in the repository.

The available Python tests can be run using the following command:

```bash
python -m pytest
```

Some tests may require additional configuration, database files, or trained model artifacts.

## Current Development Status

- [x] GitHub repository setup
- [x] Linux server setup
- [x] Dataset collection
- [x] Dataset cleaning
- [x] Website machine learning model
- [x] Email machine learning model
- [x] SMS machine learning model
- [x] Machine learning model evaluation
- [x] Backend API development
- [x] Android application development
- [x] Remote server connectivity
- [x] Screenshot scanning
- [x] Document scanning
- [x] OCR implementation
- [x] Company reference database
- [x] Company email verification
- [x] APK compilation
- [x] Android emulator testing
- [x] Project name change
- [x] Project documentation
- [ ] Confirm live SMS V4 deployment
- [ ] Upload remaining Android source code
- [ ] Complete dataset source and licensing documentation
- [ ] Publish final GitHub release
- [ ] Complete production-level security testing
- [ ] Browser extension development
- [ ] Desktop application development
- [ ] iOS application development
- [ ] Permanent home server setup

## Current Limitations

Although the application is able to identify potential phishing attempts, there are still some limitations that I would like to work on in the future.

- An internet connection is currently required.
- The Linux server must be running for the application to work.
- Machine learning models cannot guarantee that every phishing attempt will be detected.
- Legitimate content may occasionally be classified as phishing.
- Phishing content may occasionally be classified as legitimate.
- The company database does not contain every company.
- A matching company domain does not guarantee that an email is legitimate.
- OCR accuracy depends on the quality of the uploaded image.
- The application does not currently replace antivirus software.
- The application has not gone through extensive production-level security testing.

## Future Improvements and Expansion

I do not plan on ending this project just because the semester is over. I have enjoyed working on it and want to continue improving it as I learn more about cybersecurity, machine learning, networking, and software development.

One of the biggest things I want to do next is turn this project into a browser extension. I would like to develop an extension for Google Chrome, Microsoft Edge, and eventually Firefox.

Instead of having to manually copy and paste a website URL into the Android application, the browser extension would be able to analyze websites while someone is browsing the internet and warn them if a website might be a phishing attempt.

I also want to expand the project into other areas. Eventually, I would like to create a desktop application, an iOS application, and a website where people can use the phishing detection tools without having to download an application.

Another idea I have is to integrate the phishing detection system with email platforms such as Gmail and Microsoft Outlook. This could allow users to analyze suspicious emails more easily.

### Planned Browser Extension Features

- Real-time website phishing detection
- Warnings when visiting potentially malicious websites
- Suspicious domain detection
- Website risk scores
- Ability to manually scan a website
- Company and domain verification
- Detection of potentially suspicious links
- Connection to the existing machine learning backend

### Additional Planned Features

- Google Chrome browser extension
- Microsoft Edge browser extension
- Firefox browser extension
- Windows desktop application
- iOS mobile application
- Web-based phishing detection platform
- Gmail integration
- Microsoft Outlook integration
- QR code phishing detection
- Malicious attachment detection
- Improved machine learning accuracy
- Larger company reference database
- Live phishing threat intelligence
- Offline phishing detection
- Additional language support
- Analysis history
- Security dashboards
- User feedback for incorrect classifications
- Automated machine learning model retraining
- Automated model updates
- Improved backend security
- Improved server performance
- Testing on physical Android devices
- Google Play Store release
- Apple App Store release
- Public API for other applications to use

### Future Home Server

Currently, I am using a separate HP laptop running Ubuntu as the backend server for this project.

I plan on building a more permanent home server that I can use to keep this application running while also working on other technology and cybersecurity projects.

I would like to incorporate dedicated networking equipment, additional storage, virtualization, and better server management into this setup.

Some of my goals for the home server include:

- Keeping the application backend running continuously.
- Hosting multiple applications and projects.
- Hosting and training machine learning models.
- Creating virtual machines for testing.
- Setting up a dedicated cybersecurity lab.
- Improving network security.
- Implementing automated backups.
- Learning more about network switches and firewalls.
- Monitoring server performance and availability.
- Improving the reliability of the phishing detection platform.

My long-term goal is to turn this project into a larger cybersecurity platform that can be used across multiple devices instead of limiting it to just an Android application.

I think this project has a lot of potential, and I would like to continue working on it throughout the rest of college and potentially after I graduate.

## Lessons Learned

Throughout this project, I learned a lot about machine learning, Android development, Linux administration, networking, databases, APIs, and troubleshooting.

Before starting this project, I had never developed an application that required this many different technologies to work together.

One of the biggest things I learned was how much work goes into training and evaluating a machine learning model. There is a lot more to it than just collecting data, training a model, and looking at the accuracy.

I learned how important it is to clean the data, prevent data leakage, and properly separate training and testing information.

I also learned that a model having a high accuracy does not necessarily mean that it is the best model to use. This is especially important in cybersecurity because incorrectly identifying something as safe can have serious consequences.

Setting up my own Linux server was another part of the project that I really enjoyed. It allowed me to get more experience with Linux, SSH, networking, remote access, and server administration.

There were several points throughout the project where something was not working the way I expected it to. I had to spend time troubleshooting the issue, researching possible solutions, and testing different configurations until I figured out what was wrong.

I also realized how important documentation is. There were times when I needed to go back and look at something I had previously configured. Keeping track of what I did and how I solved certain problems will make it much easier to continue working on this project in the future.

Overall, I think this project was a good opportunity to apply what I have learned as a cybersecurity major while also learning new skills that I can use in my future career.

I am happy with how far the project has come, but there is still a lot more that I want to do with it.

## Resources and Documentation

Below are some of the resources and technologies used throughout the development of this project.

- Android Developers: https://developer.android.com/
- Kotlin: https://kotlinlang.org/
- Python: https://www.python.org/
- scikit-learn: https://scikit-learn.org/
- FastAPI: https://fastapi.tiangolo.com/
- Uvicorn: https://www.uvicorn.org/
- Ubuntu: https://ubuntu.com/
- Tailscale: https://tailscale.com/
- SQLite: https://www.sqlite.org/
- Wikidata: https://www.wikidata.org/
- Tesseract OCR: https://github.com/tesseract-ocr/tesseract
- Pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
- Git: https://git-scm.com/
- GitHub Documentation: https://docs.github.com/

## Developer

**Nikolas Lighthiser**

Illinois State University

School of Information Technology

Bachelor of Science in Cybersecurity

GitHub: https://github.com/nlighthiser

Project Repository: https://github.com/nlighthiser/Phishing-Detector-App

## Disclaimer

The Phishing Detector App is an independent cybersecurity project that was originally developed for educational purposes. I plan to continue developing and improving the application beyond the course.

The application is intended to help users identify potential phishing attempts, but it cannot guarantee that content is safe or malicious.

Users should always independently verify suspicious websites, emails, text messages, and requests for personal information before clicking links, downloading files, providing information, or making financial decisions.

This project is not affiliated with the company using the original PhishLens name or any of the companies included in the company reference database.

The application is intended for educational and defensive cybersecurity purposes.
