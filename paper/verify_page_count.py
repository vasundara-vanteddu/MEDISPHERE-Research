import os
import re
import sys

pdf_path = "paper/MedRAG-Trust_IEEE_Paper.pdf"

if not os.path.exists(pdf_path):
    print(f"Error: {pdf_path} does not exist!")
    sys.exit(1)

size_bytes = os.path.getsize(pdf_path)
print(f"PDF File: {pdf_path}")
print(f"File Size: {size_bytes / 1024:.1f} KB")

with open(pdf_path, "rb") as f:
    content = f.read()

# In PDF specifications, page objects are designated by '/Type /Page' (distinguished from '/Type /Pages')
# Or using /Count in Pages dictionary
page_matches = re.findall(rb'/Type\s*/Page\b', content)
page_count = len(page_matches)

print(f"Detected Pages (/Type /Page count): {page_count}")

# Check /Count \d+
counts = re.findall(rb'/Count\s+(\d+)', content)
if counts:
    print(f"Page tree /Count values found: {[int(c) for c in counts]}")

if page_count == 6:
    print("\nSUCCESS: PDF is EXACTLY SIX (6) PAGES!")
else:
    print(f"\nFAILURE: Expected 6 pages, found {page_count} pages.")
    sys.exit(2)
