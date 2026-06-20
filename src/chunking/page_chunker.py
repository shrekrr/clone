def create_chunks(pages):
    chunks = []

    for page in pages:
        chunk = {
            "chunk_id": f"page_{page['page']}",
            "page": page["page"],
            "text": page["text"]
        }

        chunks.append(chunk)

    return chunks


if __name__ == "__main__":
    sample_pages = [
        {
            "page": 1,
            "text": "John Doe Income 85000"
        },
        {
            "page": 2,
            "text": "Checking Account Balance 25000"
        }
    ]

    chunks = create_chunks(sample_pages)

    for chunk in chunks:
        print(chunk)