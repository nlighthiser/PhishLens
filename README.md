# PhishLens

PhishLens is an AI-powered cybersecurity application designed to identify potential phishing attempts in websites, emails, and text messages.

## Project Overview

The application combines machine learning, domain analysis, and security validation to help users identify potentially malicious content before interacting with it.

## Project Objectives

- Detect potentially malicious website URLs.
- Analyze suspicious emails and text messages.
- Provide phishing risk scores.
- Identify suspicious domains.
- Explain potential security risks.
- Develop a trainable machine learning model without relying on generative AI APIs.
- Provide a user-friendly Android application.

## System Architecture

PhishLens uses a two-computer development architecture.

### Frontend

- Windows
- Android Studio
- Kotlin
- Jetpack Compose

### Backend

- Ubuntu Linux
- Python
- FastAPI
- Scikit-learn
- SQLite

### Communication

The Android application will communicate with the Linux backend through a secured REST API.

## Project Structure

| Directory | Description |
|---|---|
| backend | Backend application and API |
| ai | Machine learning development |
| datasets | Training and testing datasets |
| database | Database components |
| config | Application configuration |
| scripts | Development and maintenance scripts |
| logs | Application logging |
| docs | Project documentation |
| backups | Local recovery files |

## Security and Privacy

PhishLens is being developed with security and privacy as primary considerations. Sensitive information, authentication credentials, private datasets, and local server configurations will not be included in the source code repository.

## Development Status

- [x] Linux server installation
- [x] Network configuration
- [x] Secure remote access
- [x] Git repository initialization
- [x] Backend directory structure
- [ ] Python development environment
- [ ] Dataset collection
- [ ] Data preprocessing
- [ ] Machine learning development
- [ ] Model evaluation
- [ ] Backend API development
- [ ] Android application development
- [ ] System integration
- [ ] Security testing
- [ ] Final documentation

## Developer

Nikolas Lighthiser

Cybersecurity — Illinois State University

## Disclaimer

PhishLens is an educational cybersecurity project currently under development. Detection results should not be considered a guarantee that content is safe or malicious.
