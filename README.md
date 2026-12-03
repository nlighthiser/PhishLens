
# PhishLens
AI-Powered Phishing Detection Application

## About the Project

PhishLens is an Android application I developed to help people determine if websites, emails, and text messages are potentially phishing attempts. As a cybersecurity major at Illinois State University, I wanted to create something that could help people protect themselves from common cybersecurity threats, even if they do not have much experience with technology.

My goal was to train my own AI models instead of having the application rely on something like ChatGPT to determine if content is malicious. I developed the application using Android Studio and set up a separate Linux computer to host the AI models, database, and backend. Throughout development, I also added the ability to scan screenshots, pictures, and documents, as well as verify email addresses against a database of 10,000 companies.

## Application Features

- Website phishing detection
- Email phishing detection
- SMS phishing detection
- Automatic content type detection
- Phishing risk scores from 0 to 100
- Screenshot and image scanning
- Camera capture
- PDF, TXT, and EML file scanning
- Optical character recognition (OCR)
- Company email domain verification
- Database containing 10,000 companies
- Remote connection to a dedicated Linux server

## Artificial Intelligence

The type of AI I used for this project is supervised machine learning. I trained binary classification models using datasets containing examples of legitimate and phishing content.

I wanted to train separate models for websites, emails, and text messages because each type of content has different characteristics. I used Python and scikit-learn to train and evaluate these models.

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
- Model evaluation

Although I used generative AI to assist me during development, the application itself does not use ChatGPT or another generative AI API to make predictions. The models run on my own Linux computer.

## AI Model Performance

| Metric | Website | Email | SMS V4 |
|---|---:|---:|---:|
| Accuracy | 89.60% | 98.08% | 99.13% |
| Precision | 98.17% | 98.22% | 93.02% |
| Recall | 76.30% | 97.49% | 98.77% |
| F1 Score | 85.87% | 97.85% | 95.81% |
| ROC-AUC | 97.67% | 99.79% | 99.97% |
| Evaluation Records | 110,204 | 7,830 | 805 |

The website and SMS results are from test datasets, while the email results are from a validation subset. These numbers represent the performance of each individual model, not the overall accuracy of the application.

### SMS Model Improvements

During development, I wanted to improve the SMS model because phishing and scam messages continue to change over time. I added 8,264 modern scam examples to the training data and evaluated the new model against the original.

| Metric | Original SMS | SMS V4 |
|---|---:|---:|
| Accuracy | 98.39% | 99.13% |
| Precision | 86.96% | 93.02% |
| False Positives | 12 | 6 |
| Modern Scam Recall | 93.61% | 98.06% |

The updated model reduced false positives by 50% on the original test dataset. It also reduced the number of missed scam messages from 132 to 40 on a separate modern scam challenge containing 2,067 phishing messages.

The modern scam challenge contained only malicious messages, so it was used to measure recall rather than overall accuracy.

SMS V4 was selected for integration. Its live deployment version still needs to be confirmed.

## System Architecture

I used two computers to develop and run PhishLens. My Windows computer runs Android Studio and is used to develop and test the application. My Linux computer runs the backend, AI models, OCR engine, and company database.

I chose this setup because it allows me to update the AI models without having to rebuild the entire Android application.

```mermaid
flowchart TD
    A[Android Application] --> B[HTTPS Connection]
    B --> C[Tailscale Funnel]
    C --> D[Linux Backend API]
    D --> E[Website AI]
    D --> F[Email AI]
    D --> G[SMS AI]
    D --> H[OCR Service]
    D --> I[Company Database]
    E --> J[Results]
    F --> J
    G --> J
    H --> J
    I --> J
    J --> A
```

### Windows Computer

- Windows operating system
- Android Studio
- Kotlin
- Jetpack Compose
- Gradle
- Android Emulator
- BlueStacks

### Linux Server

- HP laptop
- Ubuntu 24.04 LTS
- Intel Core i5-1135G7
- 8 logical CPU threads
- Approximately 12 GB RAM
- Python
- FastAPI
- SQLite
- Tailscale

## Required APIs and Services

| API or Service | Purpose |
|---|---|
| FastAPI | Communication between the application and backend |
| Uvicorn | Runs the Python API server |
| Tailscale Funnel | Allows the application to connect remotely |
| Wikidata | Collects company reference information |
| Android Camera Interfaces | Allows users to take pictures |
| Android Storage Access Framework | Allows users to upload files |
| Tesseract OCR | Extracts text from images |

### Backend API Endpoints

| Endpoint | Purpose |
|---|---|
| GET /health | Checks if the server and models are available |
| POST /v1/analyze | Analyzes website, email, or SMS content |
| POST /v1/domain | Performs domain analysis |
| POST /v1/extract | Extracts text from uploaded files |
| POST /v1/sender | Verifies company email domains |

## Required Accounts

| Account | Purpose |
|---|---|
| GitHub | Stores project code and documentation |
| Tailscale | Provides remote connectivity to the Linux server |

No paid AI API account is required to run the machine learning models.

## Required Software and Platforms

### Application Development

- Android Studio
- Android SDK
- Kotlin
- Jetpack Compose
- Material Design 3
- Gradle
- Java Development Kit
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

## Training the AI

To train the AI models, I collected datasets containing legitimate and phishing websites, emails, and text messages.

Before training the models, I cleaned the datasets by removing duplicate records, invalid labels, and conflicting information. I then separated the data into training, validation, and testing datasets.

### Training Process

1. Collect the datasets.
2. Inspect the data.
3. Remove duplicate and invalid records.
4. Separate training, validation, and testing data.
5. Check for data leakage.
6. Extract relevant features.
7. Train the AI models.
8. Evaluate their performance.
9. Calibrate the models and select thresholds.
10. Compare different models.
11. Select the best-performing models.
12. Integrate the models into the backend.
13. Test the models through the Android application.

One thing I learned during this process was that adding more data does not always make a model better. Some of the newer website and email models performed worse than the original models, so I decided to keep the original versions.

## Company Verification Database

I created a SQLite database containing 10,000 company reference records. The purpose of this database is to help users determine if an email address appears to belong to the company it claims to represent.

The database uses company and website information collected primarily from Wikidata.

### Verification Process

1. Enter the company name.
2. Enter the email address.
3. Search for the company in the database.
4. Extract the domain from the email address.
5. Compare the domain with the company's reference information.
6. Return the verification result.

### Example Tests

| Company | Email | Expected Result |
|---|---|---|
| Microsoft | account-security-noreply@accountprotection.microsoft.com | Domain Match |
| Microsoft | support@example.org | Domain Mismatch |
| PayPal | security@paypal.com.example.org | Domain Mismatch |
| State Farm | demo@statefarm.com | Domain Match |

A matching domain does not guarantee that an email address exists or that an email is legitimate.

## Optical Character Recognition

I added OCR because I wanted users to be able to scan more than just copied and pasted text. This allows users to upload screenshots, pictures, and documents containing suspicious content.

The application sends the file to the Linux server, where Tesseract and other file-processing tools extract the text. The extracted text can then be analyzed by the appropriate AI model.

### Supported Files

- PNG
- JPEG
- WebP
- PDF
- TXT
- EML
- Camera photographs
- Screenshots

### Current Limitations

- Approximately 5 MiB maximum file size
- PDF processing limited to the first three pages
- English-language OCR
- Text extraction depends on image quality
- Does not scan executable files for malware

## Development Issues and Solutions

Throughout this project, I ran into several problems involving Android development, machine learning, Linux, and networking. Below are some of the major issues I encountered.

| Issue | Solution |
|---|---|
| Setting up a dedicated server | Installed Ubuntu on a separate HP laptop. |
| Connecting both computers | Configured SSH and Tailscale. |
| Changing IP addresses | Used Tailscale to maintain consistent connectivity. |
| Connecting from different Wi-Fi networks | Configured Tailscale Funnel. |
| Starting the server manually | Configured systemd services. |
| JAVA_HOME error | Configured Android Studio's Java runtime. |
| Android application crashing | Corrected inconsistencies in the application package name. |
| Duplicate training data | Removed duplicate records before training. |
| Invalid dataset labels | Cleaned invalid and conflicting labels. |
| Potential data leakage | Added dataset separation checks. |
| Confusing website risk scores | Investigated label orientation and probability calibration. |
| Website V4 performed worse | Retained the stronger original model. |
| Email V4 performed worse | Retained the stronger original model. |
| SMS model missed modern scams | Trained an improved SMS model using newer examples. |
| OCR was not working | Installed Tesseract and supporting dependencies. |
| Application interface was cluttered | Redesigned the application to make it easier to use. |
| Small company database | Expanded the database to 10,000 records. |
| Incorrect sender verification results | Separated sender verification from content classification. |
| GitHub authentication problems | Reconfigured GitHub CLI authentication. |
| Android source permission errors | Identified Linux file permission corrections; upload postponed. |
| Not having an Android phone | Used Android Emulator and BlueStacks for testing. |

### Remote Server Connectivity

One of the biggest problems I had was figuring out how to make the application work when the Linux server and the device running the application were connected to different networks.

I originally worked with local IP addresses, but this would cause problems when switching Wi-Fi networks. I ended up using Tailscale and Tailscale Funnel to allow the application to communicate with the server through a consistent HTTPS address.

### Machine Learning Performance

Another challenge was improving the accuracy of the models without increasing the number of false positives.

I trained newer versions of the website, email, and SMS models. After comparing their results, I found that not all of the newer models performed better. I kept the original website and email models and selected the improved SMS model for integration.

### Android Development

I encountered several errors when developing and building the Android application, including Java configuration errors and application startup problems.

I resolved these problems by correcting the Java environment configuration and reviewing the Android application package settings.

### OCR Implementation

When I first attempted to scan images, the backend was unable to extract the text properly. After troubleshooting the Linux server, I determined that some of the required OCR dependencies were missing.

I installed the required software and tested image text extraction.

## Security and Privacy

Since this is a cybersecurity application, I wanted to make sure that security was considered during development.

### Security Measures

- HTTPS communication
- SSH key-based authentication
- Restricted server network access
- API rate limiting
- File upload size restrictions
- Separate OCR service
- Self-hosted AI models
- Credentials stored separately from public source code

### Privacy Considerations

- Submitted content is processed by the Linux backend.
- Uploaded files are processed temporarily.
- Users do not need to provide access to their email accounts.
- The application does not automatically monitor text messages.
- Private credentials should never be uploaded to GitHub.

The application is an educational project and has not undergone a complete production security audit.

## Installation

### Clone the Repository

```bash
git clone https://github.com/nlighthiser/PhishLens.git
cd PhishLens
```

### Backend Requirements

- Ubuntu Linux
- Python virtual environment
- Python dependencies
- Trained AI model artifacts
- SQLite company database
- Tesseract OCR
- Poppler
- Tailscale

### Check Server Status

The following commands are used on my configured Linux server:

```bash
systemctl is-active phishlens-api
systemctl is-active phishlens-public
systemctl is-active phishlens-ocr
```

### Check Remote Connectivity

```bash
tailscale status
sudo tailscale funnel status
```

### Android Installation

1. Obtain the PhishLens APK.
2. Transfer the APK to an Android device or emulator.
3. Install the application.
4. Make sure the Linux backend is running.
5. Open PhishLens.
6. Enter or upload content for analysis.

An internet connection is required because the AI models run on the Linux server.

Additional configuration and model artifacts are required to set up a new backend. Cloning this repository alone will not install the complete working system.

## Testing

The application was developed and tested using Android Studio and an Android emulator.

### Testing Categories

- Legitimate website analysis
- Phishing website analysis
- Legitimate email analysis
- Phishing email analysis
- Legitimate SMS analysis
- Scam SMS analysis
- Screenshot text extraction
- Document text extraction
- Company domain matching
- Company domain mismatching
- Server connectivity
- AI model availability

### AI Evaluation Methods

- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC
- Confusion matrices
- False positive rates
- False negative rates
- Dataset leakage checks

## Development Status

- [x] Linux server setup
- [x] GitHub repository setup
- [x] Dataset collection
- [x] Dataset cleaning
- [x] Website AI model
- [x] Email AI model
- [x] SMS AI model
- [x] AI model evaluation
- [x] Backend API
- [x] Android application
- [x] Remote server connectivity
- [x] Screenshot scanning
- [x] Document scanning
- [x] OCR implementation
- [x] Company reference database
- [x] Sender verification
- [x] APK compilation
- [x] Android emulator testing
- [ ] Confirm live SMS V4 deployment
- [ ] Upload remaining Android source code
- [ ] Publish final GitHub release
- [ ] Complete production security audit

## Future Improvements

If I continue developing PhishLens, there are several things I would like to add or improve.

- QR code phishing detection
- Improved website detection accuracy
- Larger company database
- Live phishing threat intelligence
- Offline phishing detection
- Combined website and message analysis
- Additional language support
- Analysis history
- User feedback for incorrect classifications
- Improved server security
- Improved server performance
- Google Play Store release

## Lessons Learned

Throughout this project, I learned a lot about machine learning, Android development, Linux administration, APIs, networking, and troubleshooting.

Before starting this project, I had not developed an application that involved this many different technologies working together. One of the biggest things I learned was how important testing is, especially when working with AI. Just because a model has a high accuracy does not mean it will correctly identify every threat.

I also gained experience setting up and managing my own Linux server, training machine learning models, developing an Android application, and getting everything to communicate together.

Overall, this project helped me apply a lot of what I have learned as a cybersecurity major while also learning new skills that I can use in my future career.

## Developer

Nikolas Lighthiser

Illinois State University

Bachelor of Science in Cybersecurity

GitHub: https://github.com/nlighthiser

## Disclaimer

PhishLens is an educational cybersecurity project intended to help users identify potential phishing threats. The application cannot guarantee that content is safe or malicious. Users should always independently verify suspicious messages, websites, and email addresses.
