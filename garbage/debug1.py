import pdfplumber

# Make sure this matches your exact filename for 2024
PDF_PATH = "seat matrix/2024SeatMatrix.pdf" 

with pdfplumber.open(PDF_PATH) as pdf:
    first_page = pdf.pages[0] # Checks Page 1
    text = first_page.extract_text()
    print("--- RAW TEXT START ---")
    print(text[:2000]) # Prints first 2000 characters
    print("--- RAW TEXT END ---")