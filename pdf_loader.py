# for doc load
import fitz
from pathlib import Path
from langchain_core.documents import Document


def load_pdfs(folder_path = 'data'):
    docs = []
    pdf_folder = Path(folder_path)

    for pdf_file in pdf_folder.glob("*.pdf"):
        pdf = fitz.open(pdf_file)
        for page_num, page in enumerate(pdf):
            docs.append(
                Document(
                    page_content=page.get_text(),
                    metadata={
                        "source": pdf_file.name,
                        "page": page_num + 1
                    }
                )
            )
        pdf.close()

    print(f"Total pages loaded: {len(docs)}")
    return docs