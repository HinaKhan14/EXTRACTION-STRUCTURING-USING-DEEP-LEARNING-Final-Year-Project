# EXTRACTION-STRUCTURING-USING-DEEP-LEARNING-Final-Year-Project

**PROJECT OBJECTIVE:** The goal of this project is to design and implement a mobile application, which will take a picture using mobile camera or capture a screenshot of any sort of tabular data in jpg or png format and then detect the table in that picture, extract its information and convert it into an editable excel sheet, where each cell can be edited and used 
for further analysis. 

**Project Background & Evolution (2020–2026)**

This project was originally developed in 2020 as my Final Year Project (FYP) for my Bachelor's degree in Computer Science (BSCS), titled "Table Detection, Information Extraction and Structuring Using Deep Learning."

The original project was developed independently, without the assistance of AI-powered development tools, relying on my academic knowledge, research, programming skills and understanding of machine learning, deep learning and computer vision.

In 2026, I revisited this project with the goal of transforming my original academic work into a more advanced, practical and feature-rich application named TableScan.

Leveraging my enhanced knowledge of software engineering, data science, artificial intelligence and application development, along with the assistance of modern AI-powered development tools, I expanded the project's functionality, improved its architecture and introduced several new features.

## Table Detection, Information Extraction and
## Structuring Using Deep Learning

TableScan is a Python-based application designed to
extract structured information from images containing
tables and convert the extracted information into
editable Excel spreadsheets.

The application combines computer vision, optical
character recognition and deep learning to automate
manual data entry from printed and handwritten tables.

---

## Features

- Image upload from local storage
- Native Android camera and gallery integration
- Automatic table detection
- Row and column identification
- Individual cell extraction
- Printed text recognition using OCR
- Handwritten digit recognition using CNN
- Hybrid printed and handwritten recognition
- Image preprocessing and enhancement
- Perspective correction and deskewing
- Editable extracted tables
- Recognition confidence and manual review
- Excel spreadsheet export
- Local SQLite database
- Scan history management
- Search, rename and delete saved scans
- Reopen previously saved scans
- Application settings
- Loading indicators and error handling

---

## Technologies Used

| Technology | Purpose |
| Python     | Primary programming language |
| Kivy       | Cross-platform application interface |
| KV Language| User interface design |
| OpenCV     | Image processing and table detection |
| NumPy      | Numerical and image array operations |
| Pillow     | Image loading and manipulation |
| Tesseract OCR | Printed text recognition |
| Pytesseract| Desktop OCR integration |
| TensorFlow | Deep learning model training |
| Keras      | CNN architecture and training |
| MNIST      | Handwritten digit training dataset |
| TensorFlow Lite | Mobile model inference |
| SQLite     | Local database and scan history |
| openpyxl   | Excel spreadsheet generation |
| Pyjnius    | Native Android integration |
| Buildozer  | Android APK packaging |
| Python-for-Android | Android Python runtime |
| Android SDK and NDK | Android development |
| Gradle     | Android build management |
| WSL2       | Linux development on Windows |
| Git and GitHub | Version control |

---

## Application Workflow

1. Upload or capture an image containing a table.
2. Preprocess and enhance the selected image.
3. Detect horizontal and vertical table boundaries.
4. Identify rows, columns and individual cells.
5. Extract printed text using Tesseract OCR.
6. Recognize handwritten digits using a CNN.
7. Structure the extracted information.
8. Review and manually correct extracted values.
9. Save the scan to the local database.
10. Export the final table as an Excel spreadsheet.

---

## System Requirements

Recommended desktop environment:

- Windows 10 or Windows 11 with WSL2
- Ubuntu 24.04
- Python 3.12
- Git
- Tesseract OCR
- Internet connection for initial installation

Native Linux is also a possible development environment.

The recommended Windows setup uses WSL2 because the
application was developed and tested in Ubuntu.

---

## Installation on Windows Using WSL2

### Step 1: Install WSL

Open Windows PowerShell as Administrator.

```powershell
wsl --install -d Ubuntu-24.04
```

Restart the computer if required.

Open Ubuntu from the Windows Start menu and complete
the initial username and password setup.

### Step 2: Install system dependencies

Run the following commands in Ubuntu:

```bash
sudo apt update

sudo apt install -y git python3 python3-pip \
python3-venv tesseract-ocr tesseract-ocr-eng \
libgl1 libglib2.0-0t64 libmtdev1t64 \
libegl1 libgles2 xclip xsel
```

### Step 3: Clone the repository

```bash
cd ~

git clone https://github.com/YOUR_USERNAME/TableScan.git

cd TableScan
```

### Step 4: Create a Python virtual environment

```bash
python3 -m venv venv
```

### Step 5: Activate the virtual environment

```bash
source venv/bin/activate
```

### Step 6: Upgrade installation tools

```bash
python -m pip install --upgrade pip setuptools wheel
```

### Step 7: Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 8: Verify Tesseract OCR

```bash
tesseract --version
```

### Step 9: Verify the trained model

The following model should be available:

```text
models/mnist_cnn.keras
```

Check the model directory:

```bash
ls -lh models/
```

The Keras model is required for desktop handwritten
digit recognition.

### Step 10: Run TableScan

```bash
python -u main.py
```

The TableScan application window should open.

WSL graphical application support must be available.

---

## Running the Application Again

After completing the initial installation, open Ubuntu
and run:

```bash
cd ~/TableScan
source venv/bin/activate
python -u main.py
```

There is no need to reinstall dependencies every time.

---

## How to Use TableScan

1. Open the application.
2. Select Start New Scan.
3. Upload an image containing a table.
4. Select the appropriate recognition mode.
5. Enable image preprocessing if required.
6. Select Convert Table.
7. Review the extracted table.
8. Correct any inaccurate values.
9. Export the final table to Excel.
10. Access previous scans through the History screen.

---

## Recognition Modes

### Printed Text

Uses Tesseract OCR to recognize printed table content.

### Handwritten Numbers

Uses a trained convolutional neural network to
recognize handwritten numerical digits.

### Mixed Table

Combines Tesseract OCR and CNN-based recognition.

Users can specify which columns contain handwritten
numbers and how many header rows contain printed text.

---

## Deep Learning Model

The handwritten digit recognition model uses a
Convolutional Neural Network trained on the MNIST
dataset.

The model recognizes digits from 0 to 9.

Model files:

- models/mnist_cnn.keras
- models/mnist_cnn.tflite

The Keras model is used for desktop recognition.

The TensorFlow Lite model is intended for Android
recognition through native mobile inference.

Handwritten words and complex mathematical expressions
are outside the current model's scope.

---

## Project Structure

```text
TableScan/
├── main.py
├── tablescan.kv
├── requirements.txt
├── requirements-lock.txt
├── buildozer.spec
├── README.md
├── services/
├── screens/
├── models/
├── training/
├── assets/
├── android/
├── libs/
└── sample_images/
```

Local databases, temporary images, exported spreadsheets
and user settings are excluded from version control.

---

## Excel Export

Extracted table data can be exported in XLSX format.

The export functionality supports:

- Editable cell values
- Formatted headers
- Cell borders
- Automatic column sizing
- Numeric value conversion
- Preservation of leading zeros
- Excel-compatible worksheets

Desktop exports are stored in the exports directory.

---

## Local Database

TableScan uses SQLite to store scan history.

The database stores extracted table data, recognition
information, review status and export information.

The local database is initialized by the application.

---

## Android Development Status

Android development is currently in progress.

The Android implementation uses Buildozer,
Python-for-Android, Pyjnius, native Tesseract OCR
and TensorFlow Lite.

Android dependency compatibility and physical device
testing are ongoing.

The desktop installation instructions do not require
Android SDK, NDK, Gradle or Buildozer.

The Android version should not yet be considered a
fully validated production release.

---

## Current Limitations

- Recognition accuracy depends on image quality.
- Borderless and merged-cell tables may require
  additional detection improvements.
- Handwritten recognition is limited to digits.
- Extracted information may require manual correction.
- Android dependency integration is ongoing.
- iOS deployment has not yet been validated.

---

## Future Improvements

- Improved handwritten recognition
- Borderless table detection
- Multiple-table extraction
- Enhanced image correction
- Complete Android compatibility
- iOS deployment
- Additional export formats
- Improved recognition accuracy

---

## Project Status

Desktop development and testing

Android development in progress

---

## Author

Hina Abdullah

Software Engineer

TableScan - Table Detection, Information Extraction
and Structuring Using Deep Learning

**USE CASES:** 
• Scanning Documents to Phone: We often capture images of important tables on the phone and save them, but with the table extraction technique, we can capture the images of the tables and store them directly into excel. With this, we need not search for images or copy the table content to any new files, instead, we can directly use the imported tables and start working on the extracted information. 
• Invoice Automation: There are many small-scale and large-scale industries whose invoices are still generated in tabular formats. These do not provide properly secured tax statements. To overcome such hurdles, we can use table extraction to convert all invoices into an editable format and thereby, upgrade them to a newer version.




## Application Screenshots

### Dashboard and Scanner

<p align="center">
  <img src="screenshots/dashboard.png" width="32%" alt="Dashboard" />
  <img src="screenshots/image-upload-1.png" width="32%" alt="Image Upload" />
  <img src="screenshots/image-upload-2.png" width="32%" alt="Image Upload" />
  <img src="screenshots/loading-screen.png" width="32%" alt="Loading Screen" />
  <img src="screenshots/scan-result-screen-1.png" width="32%" alt="Table Detection" />
   <img src="screenshots/scan-result-screen-2.png" width="32%" alt="Table Detection 2" />
    <img src="screenshots/scan-result-screen-3.png" width="32%" alt="Table Detection 3" />
</p>

### Results and Data Management

<p align="center">
  <img src="screenshots/excel-export.png" width="32%" alt="Excel Export" />
  <img src="screenshots/after-export.png" width="32%" alt="Export" />
</p>
