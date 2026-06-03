import json
import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    layout="wide",
)

st.title("📊 RAG Evaluation Dashboard")

results_dir = Path("../backend/results")

json_files = list(results_dir.glob("*.json"))

if not json_files:
    st.error("No experiment files found.")
    st.stop()

selected_file = st.selectbox(
    "Select Experiment File",
    json_files,
)

with open(selected_file, "r", encoding="utf-8") as f:
    data = json.load(f)

summaries = data["summaries"]

df = pd.DataFrame(summaries)

st.subheader("Experiment Summary")

st.dataframe(
    df,
    use_container_width=True,
)

best = max(
    summaries,
    key=lambda x: x.get("overall_score", 0),
)

st.success(
    f"🏆 Best Configuration: {best['experiment_name']}"
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Best Cosine",
        f"{best['average_cosine_similarity']:.3f}"
    )

with col2:
    st.metric(
        "Best Recall",
        f"{best['average_context_recall']:.3f}"
    )

with col3:
    st.metric(
        "Generation Time",
        f"{best['average_generation_time']:.2f}s"
    )

with col4:
    st.metric(
        "Chunk Size",
        best["chunk_size"]
    )
fig = px.bar(
    df,
    x="experiment_name",
    y="average_generation_time",
    title="Generation Time",
)

st.plotly_chart(
    fig,
    use_container_width=True,
)

if "overall_score" in df.columns:

    fig = px.bar(
        df,
        x="experiment_name",
        y="overall_score",
        title="Overall Score",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )
    
st.sidebar.title("Filters")
selected_metric = st.sidebar.selectbox(
    "Ranking Metric",
    [
        "overall_score",
        "average_cosine_similarity",
        "average_context_recall",
        "average_rouge_l",
    ],
)

st.subheader("Question Analysis")

question_rows = []

for experiment in data["experiments"]:

    experiment_name = (
        experiment["config"]["experiment_name"]
    )

    for result in experiment["results"]:

        question_rows.append(
            {
                "experiment": experiment_name,
                "question": result["question"],
                "cosine_similarity": result.get(
                    "cosine_similarity",
                    0,
                ),
                "context_precision": result.get(
                    "context_precision",
                    0,
                ),
                "context_recall": result.get(
                    "context_recall",
                    0,
                ),
            }
        )

question_df = pd.DataFrame(question_rows)

st.dataframe(
    question_df,
    use_container_width=True,
)

fig = px.bar(
    question_df,
    x="question",
    y="cosine_similarity",
    color="experiment",
    title="Question-wise Cosine Similarity",
)

st.plotly_chart(
    fig,
    use_container_width=True,
)

st.write(data["experiments"][0]["results"][0])