import pymupdf

def load_pdf(pdf_path):
    with pymupdf.open(pdf_path) as doc:
        pages = []
        for i in range(len(doc)):
            #pymupdf object for each page
            page = doc[i]
            text = page.get_text()
            pages.append({"page": i + 1, "text": text})
        return pages

#pages = load_pdf("/Users/tana/Desktop/study/projects/bookrag/data/book/ch9.pdf")

#print("Total pages:", len(pages))
#print("First page:", pages[0]["page"])
#print("Last page:", pages[-1]["page"])