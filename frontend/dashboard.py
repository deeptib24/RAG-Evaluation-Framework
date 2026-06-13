import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    layout="wide",
)

st.title("RAG Evaluation Dashboard")

results_dir = Path("../backend/results")
json_files = sorted(
    results_dir.glob("*.json"),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)

if not json_files:
    st.error("No experiment files found.")
    st.stop()

selected_file = st.selectbox(
    "Select Experiment File",
    json_files,
    format_func=lambda path: (
        f"{path.name} "
        f"({pd.Timestamp(path.stat().st_mtime, unit='s').strftime('%Y-%m-%d %H:%M')})"
    ),
)

with selected_file.open("r", encoding="utf-8") as handle:
    data = json.load(handle)

has_retrieval_metrics = any(
    "average_recall_at_k" in summary
    for summary in data.get("summaries", [])
)
if not has_retrieval_metrics:
    st.warning(
        "This is a legacy result file. Run the experiments again or select a "
        "newer file to view strategy comparisons and retrieval metrics."
    )

summaries = data.get("summaries", [])
if not summaries:
    st.error("The selected file contains no experiment summaries.")
    st.stop()

df = pd.DataFrame(summaries)
if "chunking_strategy" not in df.columns:
    df["chunking_strategy"] = "recursive"

st.sidebar.title("Filters")
available_strategies = sorted(df["chunking_strategy"].dropna().unique())
selected_strategies = st.sidebar.multiselect(
    "Chunking Strategy",
    available_strategies,
    default=available_strategies,
)
available_chunk_sizes = sorted(df["chunk_size"].dropna().unique())
selected_chunk_sizes = st.sidebar.multiselect(
    "Chunk Size",
    available_chunk_sizes,
    default=available_chunk_sizes,
)
selected_metric = st.sidebar.selectbox(
    "Ranking Metric",
    [
        "overall_score",
        "average_cosine_similarity",
        "average_context_recall",
        "average_rouge_l",
        "average_recall_at_k",
        "average_precision_at_k",
        "mean_reciprocal_rank",
    ],
    format_func=lambda metric: metric.replace("_", " ").title(),
)

filtered_df = df[
    df["chunking_strategy"].isin(selected_strategies)
    & df["chunk_size"].isin(selected_chunk_sizes)
]
if filtered_df.empty:
    st.warning("No experiments match the selected filters.")
    st.stop()

st.subheader("Experiment Summary")
st.dataframe(filtered_df, use_container_width=True)

ranking_metric = (
    selected_metric
    if selected_metric in filtered_df.columns
    else next(
        (
            metric
            for metric in [
                "overall_score",
                "average_recall_at_k",
                "average_precision_at_k",
                "mean_reciprocal_rank",
            ]
            if metric in filtered_df.columns
        ),
        "average_generation_time",
    )
)
best = max(
    filtered_df.to_dict("records"),
    key=lambda row: row.get(ranking_metric, 0),
)

st.success(f"Best Configuration: {best['experiment_name']}")

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Best Cosine", f"{best.get('average_cosine_similarity', 0):.3f}")
with col2:
    st.metric("Best Recall", f"{best.get('average_context_recall', 0):.3f}")
with col3:
    st.metric("Generation Time", f"{best.get('average_generation_time', 0):.2f}s")
with col4:
    st.metric("Chunk Size", best.get("chunk_size", ""))
with col5:
    st.metric("Strategy", best.get("chunking_strategy", "recursive"))

retrieval_col1, retrieval_col2, retrieval_col3 = st.columns(3)
with retrieval_col1:
    st.metric("Recall@K", f"{best.get('average_recall_at_k', 0):.3f}")
with retrieval_col2:
    st.metric("Precision@K", f"{best.get('average_precision_at_k', 0):.3f}")
with retrieval_col3:
    st.metric("MRR", f"{best.get('mean_reciprocal_rank', 0):.3f}")

st.subheader("Chunking Strategy Comparison")
comparison_metrics = [
    column
    for column in dict.fromkeys([
        "average_recall_at_k",
        "average_precision_at_k",
        "mean_reciprocal_rank",
        "overall_score",
        "average_generation_time",
        ranking_metric,
    ])
    if column in filtered_df.columns
]
strategy_comparison = (
    filtered_df.groupby("chunking_strategy", as_index=False)[comparison_metrics]
    .mean(numeric_only=True)
    .sort_values(ranking_metric, ascending=False)
)
st.dataframe(strategy_comparison, use_container_width=True)

best_strategy = strategy_comparison.iloc[0]
st.subheader("Best Strategy")
best_col1, best_col2, best_col3, best_col4 = st.columns(4)
with best_col1:
    st.metric("Strategy", best_strategy["chunking_strategy"])
with best_col2:
    st.metric(
        "Recall@K",
        f"{best_strategy.get('average_recall_at_k', 0):.3f}",
    )
with best_col3:
    st.metric(
        "Precision@K",
        f"{best_strategy.get('average_precision_at_k', 0):.3f}",
    )
with best_col4:
    st.metric(
        "MRR",
        f"{best_strategy.get('mean_reciprocal_rank', 0):.3f}",
    )
st.caption(f"Ranked by {ranking_metric.replace('_', ' ').title()}.")

st.subheader("Selected Ranking Metric")
ranking_title = ranking_metric.replace("_", " ").title()
ranking_figure = px.bar(
    filtered_df.sort_values(ranking_metric, ascending=False),
    x="experiment_name",
    y=ranking_metric,
    color="chunking_strategy",
    barmode="group",
    hover_data=["chunk_size"],
    title=f"{ranking_title} by Chunking Strategy",
)
st.plotly_chart(ranking_figure, use_container_width=True)

generation_figure = px.bar(
    filtered_df,
    x="experiment_name",
    y="average_generation_time",
    color="chunking_strategy",
    title="Generation Time by Chunking Strategy",
)
st.plotly_chart(generation_figure, use_container_width=True)

st.subheader("Question Analysis")
question_rows = []

for experiment in data.get("experiments", []):
    config = experiment.get("config", {})
    experiment_name = config.get("experiment_name", "")
    strategy = config.get("chunking_strategy", "recursive")
    chunk_size = config.get("chunk_size")
    if strategy not in selected_strategies:
        continue
    if chunk_size not in selected_chunk_sizes:
        continue

    for result in experiment.get("results", []):
        question_rows.append(
            {
                "experiment": experiment_name,
                "chunking_strategy": strategy,
                "chunk_size": chunk_size,
                "question": result.get("question", ""),
                "cosine_similarity": result.get("cosine_similarity", 0),
                "context_precision": result.get("context_precision", 0),
                "context_recall": result.get("context_recall", 0),
                "recall_at_k": result.get("recall_at_k", 0),
                "precision_at_k": result.get("precision_at_k", 0),
                "mrr": result.get("mrr", 0),
            }
        )

question_df = pd.DataFrame(question_rows)
st.dataframe(question_df, use_container_width=True)

if not question_df.empty:
    question_figure = px.bar(
        question_df,
        x="question",
        y="cosine_similarity",
        color="experiment",
        hover_data=["chunking_strategy"],
        title="Question-wise Cosine Similarity",
    )
    st.plotly_chart(question_figure, use_container_width=True)

    retrieval_figure = px.bar(
        question_df,
        x="question",
        y=["recall_at_k", "precision_at_k", "mrr"],
        facet_col="experiment",
        barmode="group",
        title="Question-wise Retrieval Metrics",
    )
    st.plotly_chart(retrieval_figure, use_container_width=True)
