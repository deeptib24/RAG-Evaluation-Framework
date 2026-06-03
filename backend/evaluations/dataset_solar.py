from evaluations.evaluation_models import (
    EvaluationDataset,
    EvaluationSample,
)

SOLAR_DATASET = EvaluationDataset(
    name="solar_dataset",
    samples=[
        EvaluationSample(
            question="What factors affect solar power generation?",
            expected_answer="Solar irradiance, temperature, cloud cover and weather conditions affect solar power generation."
        ),

        EvaluationSample(
            question="How does cloud cover impact solar output?",
            expected_answer="Cloud cover reduces incoming solar radiation and decreases solar power output."
        ),

        EvaluationSample(
            question="Why is Jaipur used in this study?",
            expected_answer="Jaipur has strong solar potential and varying weather conditions suitable for analysis."
        ),

        # EvaluationSample(
        #     question="How does temperature affect photovoltaic efficiency?",
        #     expected_answer="Higher temperatures generally reduce photovoltaic efficiency and power generation."
        # ),

        # EvaluationSample(
        #     question="What weather parameters were studied?",
        #     expected_answer="Temperature, solar irradiance, cloud cover and meteorological conditions were analyzed."
        # ),

        # EvaluationSample(
        #     question="Why is solar generation variable?",
        #     expected_answer="Solar generation depends on changing environmental and weather conditions."
        # ),

        # EvaluationSample(
        #     question="How does solar variability affect grid stability?",
        #     expected_answer="Variability in solar generation can impact grid stability and energy management."
        # ),

        # EvaluationSample(
        #     question="What was the objective of the research?",
        #     expected_answer="The study analyzed the effect of weather conditions on solar power generation and grid stability."
        # ),
    ],
)