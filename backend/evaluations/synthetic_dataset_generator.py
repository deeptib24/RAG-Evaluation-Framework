"""
Generate synthetic evaluation datasets from PDFs.

Workflow:
PDF -> Extract Text -> Build Context -> Gemini -> Questions/Answers -> EvaluationDataset
"""

from __future__ import annotations

import json
import logging
from typing import Any

from evaluations.evaluation_models import (
    EvaluationDataset,
    EvaluationSample,
)
from services.document_processor import DocumentProcessor
from services.rag_service import GeminiClient


logger = logging.getLogger(__name__)


class SyntheticDatasetGenerator:
    """Generate evaluation datasets automatically using Gemini."""

    def __init__(
        self,
        document_processor: DocumentProcessor | None = None,
        llm_client: GeminiClient | None = None,
    ) -> None:
        self._document_processor = document_processor or DocumentProcessor()
        self._llm_client = llm_client or GeminiClient()

    def generate_dataset(
        self,
        pdf_path: str,
        num_questions: int = 10,
    ) -> EvaluationDataset:
        """
        Generate an evaluation dataset from a PDF.

        Args:
            pdf_path: Path to PDF.
            num_questions: Number of questions to generate.

        Returns:
            EvaluationDataset
        """

        logger.info("Generating synthetic dataset from %s", pdf_path)

        chunks = self._document_processor.process_document(pdf_path)

        if not chunks:
            raise ValueError("No chunks extracted from PDF")

        context = "\n\n".join(chunks[:5])

        prompt = self._build_prompt(
            context=context,
            num_questions=num_questions,
        )

        response = self._llm_client.generate_content(prompt)

        samples = self._parse_response(response)

        dataset_name = (
            pdf_path.split("/")[-1]
            .replace(".pdf", "")
            .replace("\\", "_")
            + "_synthetic_dataset"
        )

        logger.info(
            "Generated %s evaluation samples",
            len(samples),
        )

        return EvaluationDataset(
            name=dataset_name,
            samples=samples,
        )

    def _build_prompt(
        self,
        context: str,
        num_questions: int,
    ) -> str:
        """
        Build Gemini prompt.
        """

        return f"""
You are creating an evaluation dataset for a Retrieval-Augmented Generation (RAG) system.

Using ONLY the provided context:

1. Generate {num_questions} diverse questions.
2. Generate a correct answer for each question.
3. Answers must be fully supported by the context.
4. Avoid duplicate questions.
5. Return ONLY valid JSON.

Required format:

[
    {{
        "question": "...",
        "expected_answer": "..."
    }}
]

Context:

{context}
"""

    def _parse_response(
        self,
        response: str,
    ) -> list[EvaluationSample]:
        """
        Convert Gemini JSON response into EvaluationSample objects.
        """

        try:
            cleaned_response = response.strip()

            if cleaned_response.startswith("```json"):
                cleaned_response = cleaned_response.replace(
                    "```json",
                    "",
                )

            if cleaned_response.endswith("```"):
                cleaned_response = cleaned_response[:-3]

            data: list[dict[str, Any]] = json.loads(
                cleaned_response.strip()
            )

            samples: list[EvaluationSample] = []

            for item in data:
                question = item.get("question", "").strip()
                expected_answer = item.get(
                    "expected_answer",
                    "",
                ).strip()

                if not question or not expected_answer:
                    continue

                samples.append(
                    EvaluationSample(
                        question=question,
                        expected_answer=expected_answer,
                    )
                )

            if not samples:
                raise ValueError(
                    "No valid evaluation samples generated"
                )

            return samples

        except Exception as exc:
            logger.exception(
                "Failed to parse synthetic dataset response"
            )
            raise RuntimeError(
                "Failed to parse generated dataset"
            ) from exc