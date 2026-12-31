import streamlit as st
import pandas as pd
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Deep Learning Classification",
    page_icon="🧠",
    layout="wide"
)

# =========================================================
# PATHS
# =========================================================

APP_DIR = Path(__file__).resolve().parents[1]

FIGURES_DIR = APP_DIR / "Figures"
RESULTS_DIR = APP_DIR / "results"

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def display_image(filename, caption=None):

    path = FIGURES_DIR / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )

    else:

        st.info(
            f"Figure not available: {filename}"
        )


def load_results(filename):

    path = RESULTS_DIR / filename

    if path.exists():

        return pd.read_csv(path)

    return None


def display_metrics(results):

    if results is None or results.empty:

        st.warning(
            "Classification results are not available."
        )

        return

    row = results.iloc[0]

    columns = st.columns(5)

    metrics = [
        ("Accuracy", "Accuracy"),
        ("Precision", "Precision"),
        ("Recall", "Recall"),
        ("F1-score", "F1-score"),
        ("ROC-AUC", "ROC-AUC")
    ]

    for col, (label, key) in zip(columns, metrics):

        if key in results.columns:

            value = row[key]

            if pd.notna(value):

                col.metric(
                    label,
                    f"{value:.3f}"
                )

            else:

                col.metric(
                    label,
                    "N/A"
                )

        else:

            col.metric(
                label,
                "N/A"
            )


def display_model_figures(prefix):

    st.markdown("#### Model Evaluation")

    col1, col2 = st.columns(2)

    with col1:

        display_image(
            f"{prefix}_Confusion_Matrix.png",
            "Confusion matrix"
        )

    with col2:

        display_image(
            f"{prefix}_ROC_Curve.png",
            "ROC curve"
        )

    st.markdown("#### Training History")

    display_image(
        f"{prefix}_Training_History.png"
    )

# =========================================================
# TITLE AND INTRODUCTION
# =========================================================

st.title("Deep Learning Classification")

st.markdown("""
### Research Question 2: Deep Learning Classification

#### Can deep learning models outperform traditional machine learning models in classifying LSD and placebo conditions?

To investigate whether deep learning approaches can improve
the classification of LSD and placebo conditions, three
architectures were evaluated: Long Short-Term Memory (LSTM),
Convolutional Neural Networks (CNN), and Graph Neural Networks
(GNN). Deep learning models can learn hierarchical representations
of complex data, including temporal sequences and spatially
structured inputs (LeCun et al., 2015). These architectures were selected because they capture
complementary characteristics of fMRI-derived data.

- **LSTM:** Examines temporal patterns in regional brain activity (Hochreiter & Schmidhuber, 1997).
- **CNN:** Identifies patterns within functional connectivity matrices (LeCun et al., 2015).
- **GNN:** Models interactions between brain networks using graph-based representations (Kipf & Welling, 2017).
""")


# =========================================================
# MODEL COMPARISON
# =========================================================

st.header("1. Overview of Deep Learning Models")

model_overview = pd.DataFrame({

    "Model": [
        "Sequential LSTM",
        "CNN",
        "GNN"
    ],

    "Input data": [
        "fMRI time series",
        "Functional connectivity matrices",
        "Functional connectivity graphs"
    ],

    "Resolution": [
        "400 ROI",
        "400 ROI",
        "7 Yeo networks"
    ],

    "Main objective": [
        "Learn temporal dependencies",
        "Identify connectivity patterns",
        "Learn network representations"
    ]

})

st.dataframe(
    model_overview,
    hide_index=True,
    use_container_width=True
)

st.caption(
    "The three models use different representations of "
    "fMRI-derived data. Performance differences may therefore "
    "reflect both architecture and input representation."
)

st.divider()


# =========================================================
# MODEL SELECTION
# =========================================================

st.header("2. Model-Specific Results")

tab_lstm, tab_cnn, tab_gnn = st.tabs([
    "Sequential LSTM",
    "Convolutional Neural Network",
    "Graph Neural Network"
])


# =========================================================
# LSTM TAB
# =========================================================

with tab_lstm:

    st.header("Sequential LSTM")

    st.markdown("""
### Model Description

The Long Short-Term Memory (LSTM) model was trained
on regional BOLD time series to identify temporal
characteristics associated with LSD and placebo
conditions. LSTM networks are recurrent neural networks designed
to learn dependencies across sequential observations
(Hochreiter & Schmidhuber, 1997). The architecture consists of:

- An LSTM layer with 64 units.
- A fully connected layer with 32 units.
- A sigmoid output layer for binary classification.

### Validation Strategy

Leave-One-Subject-Out Cross-Validation (LOSO-CV)
was implemented to evaluate classification performance
on participants excluded from model training. At each iteration, one participant was held out
for testing while the remaining participants were
used for training.

This approach ensures that observations from the
same participant do not appear in both training
and test sets, reducing the risk of information
leakage associated with repeated measurements
(Varoquaux et al., 2017).
""")

    st.subheader("Classification Performance")

    lstm_results = load_results(
        "lstm_loso_metrics.csv"
    )

    display_metrics(
        lstm_results
    )

    if lstm_results is not None:

        st.dataframe(
            lstm_results,
            hide_index=True,
            use_container_width=True
        )

    display_model_figures(
        "LSTM_LOSO"
    )


    


# =========================================================
# CNN TAB
# =========================================================

with tab_cnn:

    st.header("Convolutional Neural Network")

    st.markdown("""
### Model Description

The Convolutional Neural Network (CNN) was trained
using functional connectivity matrices derived
from the Schaefer 400-ROI parcellation (Schaefer et al., 2018).CNNs use convolutional filters to learn patterns
from structured input representations (LeCun et al., 2015).

The architecture includes:

- Three convolutional layers.
- Batch normalization.
- Max-pooling layers.
- Global average pooling.
- A fully connected classification layer.

The model attempts to identify discriminative
patterns within functional connectivity matrices.

### Validation Strategy

A participant-level train-validation split
was used to prevent acquisitions from the same
participant from appearing in both datasets.
""")

    st.markdown("""
Saliency maps provide an exploratory measure of
which input features influence model predictions.
Gradient-based approaches estimate sensitivity
of model outputs to changes in input features
(Simonyan et al., 2014).

These visualizations should not be interpreted
as direct evidence of statistically significant
or causal effects on brain connectivity.
""")

    st.subheader("Classification Performance")

    cnn_results = load_results(
        "cnn_metrics.csv"
    )

    display_metrics(
        cnn_results
    )

    if cnn_results is not None:

        st.dataframe(
            cnn_results,
            hide_index=True,
            use_container_width=True
        )

    display_model_figures(
        "CNN"
    )

    st.markdown("#### Saliency Map")

    display_image(
        "CNN_Saliency_Map.png"
    )

# =========================================================
# GNN TAB
# =========================================================

with tab_gnn:

    st.header("Graph Neural Network")

    st.markdown("""
### Model Description

The Graph Neural Network (GNN) represents
functional brain connectivity as a graph. Graph convolutional networks learn representations
by combining information from connected nodes
(Kipf & Welling, 2017).

In this implementation, nodes represent the seven Yeo networks, edges represent functional connections
    between networks, and node features describe connectivity profiles.

The architecture consists of:

- Two graph convolution layers.
- Global average pooling.
- A fully connected layer.
- Dropout regularization.
- A softmax classification layer.

### Validation Strategy

A participant-level train-validation split
was used to evaluate classification performance
on previously unseen participants.
""")

    st.subheader("Classification Performance")

    gnn_results = load_results(
        "gnn_metrics.csv"
    )

    display_metrics(
        gnn_results
    )

    if gnn_results is not None:

        st.dataframe(
            gnn_results,
            hide_index=True,
            use_container_width=True
        )

    display_model_figures(
        "GNN"
    )

    st.markdown("#### Network Saliency")

    display_image(
        "GNN_Saliency_Map.png"
    )


# =========================================================
# COMPARATIVE PERFORMANCE
# =========================================================

st.divider()

st.header("3. Comparison of Deep Learning Models")

all_results = []

for filename in [
    "lstm_loso_metrics.csv",
    "cnn_metrics.csv",
    "gnn_metrics.csv"
]:

    df = load_results(filename)

    if df is not None:

        all_results.append(df)

if all_results:

    comparison_df = pd.concat(
        all_results,
        ignore_index=True
    )

    columns_to_show = [
        "Model",
        "Input data",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC"
    ]

    available_columns = [
        col for col in columns_to_show
        if col in comparison_df.columns
    ]

    st.dataframe(
        comparison_df[available_columns],
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        label="Download comparison table",
        data=comparison_df.to_csv(index=False),
        file_name="deep_learning_comparison.csv",
        mime="text/csv"
    )

else:

    st.info(
        "No deep learning classification results available."
    )

