from evaluations.synthetic_dataset_generator import SyntheticDatasetGenerator

generator = SyntheticDatasetGenerator()

dataset = generator.generate_dataset(
    pdf_path="uploads/sample.pdf",
    num_questions=5,
)

print(f"Dataset: {dataset.name}")

for i, sample in enumerate(dataset.samples, start=1):
    print("-" * 50)
    print(f"Q{i}: {sample.question}")
    print(f"A{i}: {sample.expected_answer}")