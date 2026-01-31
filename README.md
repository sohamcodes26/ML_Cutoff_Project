# ML Cutoff Analysis Project

This project extracts and analyzes cutoff data and seat matrix information from PDF files for machine learning predictions.

## Project Structure

```
ML CUTOFF/
├── extract_v4.py              # Extract cutoff data from PDFs
├── extract_seats_matrix.py    # Extract seat matrix from PDFs
├── merge_final.py             # Merge cutoff and seat data for ML training
├── cutoff/                    # Folder containing cutoff PDFs (2020-2025)
│   ├── 2020/
│   ├── 2021/
│   ├── 2022/
│   ├── 2023/
│   ├── 2024/
│   └── 2025/
├── seat matrix/               # Folder containing seat matrix PDFs
└── garbage/                   # Old/debug files
```

## Setup Instructions

### 1. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv
```

### 2. Activate Virtual Environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 3. Install Required Libraries

```bash
pip install pdfplumber pandas numpy openpyxl
```

Or create a `requirements.txt` file with:
```
pdfplumber
pandas
numpy
openpyxl
```

Then install:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Extract Cutoff Data
Extracts cutoff information from PDFs in the `cutoff/` folder:
```bash
python extract_v4.py
```
**Output:** `Master_Cutoff_Data.csv`

### Step 2: Extract Seat Matrix
Extracts seat matrix information from PDFs in the `seat matrix/` folder:
```bash
python extract_seats_matrix.py
```
**Output:** `Master_Seat_Matrix.csv`

### Step 3: Merge Data
Merges both datasets and prepares final training data:
```bash
python merge_final.py
```
**Output:** `Final_Model_Training_Data.csv`

## Required Libraries

- **pdfplumber**: PDF text extraction and parsing
- **pandas**: Data manipulation and CSV operations
- **numpy**: Numerical operations
- **openpyxl**: Excel file handling (pandas dependency)

## Data Processing Pipeline

1. **extract_v4.py**: Parses PDF files from yearly folders, extracts cutoff scores by round, branch, and category
2. **extract_seats_matrix.py**: Extracts sanctioned intake (SI) information for each institute and branch
3. **merge_final.py**: Combines cutoff and seat data, adds candidate count context, creates final ML training dataset

## Notes

- Make sure PDF files are properly placed in respective folders before running extraction scripts
- The scripts use regex patterns to extract structured data from PDFs
- Generated CSV files are ignored by git (see `.gitignore`)

## Deactivating Virtual Environment

When done working:
```bash
deactivate
```
