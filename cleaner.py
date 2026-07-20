import re
import unicodedata

def clean_text(text):
    # Remove extra spaces/tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Replace line breaks with spaces
    text = re.sub(r'\n+', ' ', text)

    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)

    # Remove page numbers like "Page 1", "Page 23"
    text = re.sub(r"Page\s+\d+", "", text, flags=re.IGNORECASE)

    # Remove genuinely non-printable / control characters only —
    # NOT a blanket ASCII-only filter, which was silently deleting
    # legitimate symbols like ×, ÷, –, —, ', " that PDFs commonly use.
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch)[0] != "C"  # "C" = control/format/unassigned chars
    )

    return text.strip()

def clean_documents(docs):
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
    return docs














# import re

# def clean_text(text):
#     # Remove extra spaces/tabs
#     text = re.sub(r"[ \t]+", " ", text)

#     # Replace line breaks with spaces
#     text = re.sub(r'\n+', ' ', text)
    
#     # Remove multiple spaces
#     text = re.sub(r'\s+', ' ', text)

#     # Remove multiple blank lines
#     text = re.sub(r"\n\s*\n+", "\n\n", text)

#     # Remove page numbers like "Page 1", "Page 23"
#     text = re.sub(r"Page\s+\d+", "", text, flags=re.IGNORECASE)

#     # Remove non-printable characters
#     text = re.sub(r"[^\x20-\x7E\n]", "", text)

#     # Strip leading/trailing whitespace
#     return text.strip()

# def clean_documents(docs):
#     for doc in docs:
#         doc.page_content = clean_text(doc.page_content)
#     return docs