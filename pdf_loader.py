from pypdf import PdfReader

reader = PdfReader("sample_notes/Report.pdf")

text = ""

for page in reader.pages:
    text += page.extract_text()

print(text[:1000])