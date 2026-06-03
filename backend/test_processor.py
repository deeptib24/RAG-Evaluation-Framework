from services.document_processor import DocumentProcessor


def main():
	processor = DocumentProcessor()
	pdf_path = "uploads/sample.pdf"

	try:
		result = processor.process_document(pdf_path)
		chunks = result if isinstance(result, list) else result.get("chunks", [])

		print(f"Number of chunks generated: {len(chunks)}")
		for i, chunk in enumerate(chunks[:3], start=1):
			print(f"Chunk {i}: {str(chunk)[:300]}")
	except Exception as e:
		print(f"Error processing document: {e}")


if __name__ == "__main__":
	main()
