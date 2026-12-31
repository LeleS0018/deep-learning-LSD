import streamlit as st
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score
# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Machine Learning Classification",
    page_icon="🧠",
    layout="wide"
)

# =========================================================
# PATHS
# =========================================================

APP_DIR = Path(__file__).resolve().parents[1]

FIGURES_DIR = APP_DIR / "Figures"

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def display_figure(filename, caption=None):

    path = FIGURES_DIR / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )

    else:

        st.warning(
            f"Figure not found: {filename}"
        )


def display_representation(
    title,
    description,
    table,
    roc,
    connectivity=None,
    interpretation=None
):

    st.subheader(title)

    st.markdown(description)

    st.divider()

    if connectivity:

        col1, col2 = st.columns(
            [1, 1],
            gap="large"
        )

        with col1:

            st.markdown(
                "#### Classification Performance"
            )

            display_figure(
                table,
                "Model evaluation metrics"
            )

            st.markdown(
                "#### ROC Curves"
            )

            display_figure(
                roc,
                "Receiver operating characteristic curves"
            )

        with col2:

            st.markdown(
                "#### Functional Connectivity"
            )

            display_figure(
                connectivity,
                "Group-level functional connectivity"
            )

    else:

        col1, col2 = st.columns(
            [1, 1],
            gap="large"
        )

        with col1:

            st.markdown(
                "#### Classification Performance"
            )

            display_figure(table)

            st.markdown(
                "#### ROC Curves"
            )

            display_figure(roc)

        with col2:

            st.markdown(
                "#### BOLD Time Series"
            )

            display_figure(
                "time_series_comparison.png",
                "Comparison of regional BOLD time series"
            )

    if interpretation:

        with st.expander(
            "Discussion and Interpretation",
            expanded=True
        ):

            st.markdown(interpretation)


# =========================================================
# HEADER
# =========================================================

st.title("Machine Learning Classification")

st.markdown("""
### 1.Research Question 1 : 
#### Which fMRI-derived representation is most informative for classifying LSD and placebo conditions: regional BOLD time series, seven-network functional connectivity, or connectivity matrices derived from 100- and 400-region parcellations?
"""


)

st.markdown("""
This analysis investigates whether conventional machine
learning models can distinguish LSD from placebo conditions
using three representations of resting-state fMRI data (BOLD time series, 100-region parcellation, 400-region parcellation). The primary objective is to examine how the choice of
input representation and spatial resolution influences
classification performance.
""")

st.divider()

st.markdown("""
Two complementary types of fMRI-derived information
were investigated.

**1. Regional BOLD time series** preserve temporal
fluctuations in brain activity and may contain
condition-related temporal characteristics.

**2. Functional connectivity matrices** summarize
statistical associations between regional BOLD
signals, providing a representation of the
functional organization of brain networks.

Connectivity was examined at three spatial
resolutions to explore whether classification
performance varies with the granularity of
brain parcellation.
""")

# =========================================================
# REPRESENTATION OVERVIEW
# =========================================================

representations = pd.DataFrame({

    "Representation": [
        "BOLD time series",
        "Yeo 7 networks",
        "Schaefer 100 ROI",
        "Schaefer 400 ROI"
    ],

    "Input characteristics": [
        "Temporal BOLD fluctuations",
        "Large-scale network connectivity",
        "Regional functional connectivity",
        "Fine-grained functional connectivity"
    ],

    "Main analytical focus": [
        "Temporal information",
        "Between-network interactions",
        "Regional connectivity patterns",
        "Detailed connectivity patterns"
    ]

})

st.dataframe(
    representations,
    hide_index=True,
    use_container_width=True
)

st.divider()


# =========================================================
# SECTION 2: CLASSIFICATION RESULTS
# =========================================================

st.header("2. Classification Results")

st.markdown("""
The following sections present classification results
for each fMRI-derived representation. Model performance is illustrated using evaluation
metrics and receiver operating characteristic (ROC)
curves. Functional connectivity matrices are
included to provide a descriptive overview of
the corresponding brain network representation.
""")

with st.expander("Understanding Classification Metrics"):

    st.markdown("""
    Classification performance is evaluated using the
    following metrics (Sokolova & Lapalme, 2009;
    Fawcett, 2006):

    - **Accuracy:** Proportion of all observations
      correctly classified.

    - **Balanced accuracy:** Average of sensitivity
      and specificity, accounting for differences
      in class sizes.

    - **Precision:** Proportion of observations
      predicted as LSD that are actually LSD.

    - **Recall (Sensitivity):** Proportion of actual
      LSD observations correctly identified.

    - **Specificity:** Proportion of placebo
      observations correctly identified.

    - **F1-score:** Harmonic mean of precision
      and recall, balancing both metrics.

    - **ROC curve:** Illustrates the relationship
      between sensitivity (true positive rate)
      and the false positive rate (1 − specificity)
      across classification thresholds.

    - **ROC-AUC:** Area under the ROC curve,
      summarizing the model's ability to
      discriminate between LSD and placebo.
      Values range from 0 to 1, with 0.5
      indicating chance-level discrimination.
    """)

tab1, tab2, tab3, tab4 = st.tabs([

    "BOLD Time Series",
    "7 Yeo Networks",
    "100 ROI",
    "400 ROI"

])


# =========================================================
# TAB 1: TIME SERIES
# =========================================================

with tab1:

    display_representation(

        title="Regional BOLD Time Series",

        description="""
        Regional BOLD time series represent fluctuations
        in the blood-oxygen-level-dependent signal
        throughout the fMRI acquisition (Friston et al., 1994). Unlike static functional connectivity matrices,
        time series preserve temporal information. Their classification performance may therefore
        reflect temporal characteristics that are not
        fully captured by summary connectivity measures.
        """,

        table="Table1_Timeseries.png",

        roc="ROC_timeseries.png",

        interpretation="""
        **Interpretation**

        Classification using BOLD time series evaluates
        whether temporal features of regional activity
        contain information that distinguishes LSD
        from placebo conditions. The results should not be interpreted as
        evidence of specific temporal mechanisms
        without additional analyses.

        **Important limitation:** Averaging
        time series across participants can obscure
        individual differences and may be difficult
        to interpret when acquisitions are not
        temporally aligned.
        """
    )


# =========================================================
# TAB 2: YEO NETWORKS
# =========================================================

with tab2:

    display_representation(

        title="Seven-Network Functional Connectivity",

        description="""
        The seven-network representation summarizes
        functional connectivity at the level of
        large-scale cortical networks (Yeo et al., 2011). This approach reduces the dimensionality
        of the connectivity representation and
        emphasizes interactions between major
        functional systems. 
        """,

        table="Table2_7 Yeo Networks.png",

        roc="ROC_7Network.png",

        connectivity="group_average_matrix_7.png",

        interpretation="""

        Classification using seven-network connectivity
        examines whether large-scale patterns of
        functional integration and segregation
        distinguish LSD from placebo. A potential advantage is the reduced number
        of features relative to finer parcellations (7 network vs 100 or 400 regions of interest).However, averaging connectivity within
        networks may obscure localized differences
        between individual brain regions.
        """
    )

    st.caption("""
    Network abbreviations:
    Visual = Visual;
    SomMot = Somatomotor;
    DorsAttn = Dorsal Attention;
    SalVentAttn = Salience/Ventral Attention;
    Limbic = Limbic;
    Cont = Control;
    Default = Default Mode.
    """)


# =========================================================
# TAB 3: SCHAEFER 100 ROI
# =========================================================

with tab3:

    display_representation(

        title="Schaefer 100-ROI Parcellation",

        description="""
        The Schaefer 100-region parcellation provides
        a more detailed representation of functional
        connectivity than the seven-network approach (Schaefer et al., 2018). Each connectivity matrix summarizes
        pairwise associations between 100 cortical
        regions. This representation allows the classification
        models to examine regional connectivity
        patterns while maintaining a moderate
        feature dimensionality.
        """,

        table="Table3_100_ROI.png",

        roc="ROC_100Schaefer.png",

        connectivity="group_average_matrix_100.png",

        interpretation="""


        The 100-ROI representation provides an
        intermediate level of spatial granularity. It may preserve regional connectivity
        information that is lost when averaging
        across large-scale networks. However, the increased number of features
        may also increase the risk of overfitting,
        particularly with a limited number
        of participants (n = 15).
        """
    )


# =========================================================
# TAB 4: SCHAEFER 400 ROI
# =========================================================

with tab4:

    display_representation(

        title="Schaefer 400-ROI Parcellation",

        description="""
        The Schaefer 400-region parcellation provides
        a fine-grained representation of cortical
        functional connectivity (Schaefer et al., 2018). Each matrix contains connectivity estimates
        between 400 regions, potentially capturing
        more localized patterns of functional
        organization. This increased spatial resolution also
        substantially increases the dimensionality
        of the classification problem.
        """,

        table="Table4_400_ROI.png",

        roc="ROC_400Schaefer.png",

        connectivity="group_average_matrix_400.png",

        interpretation="""
        **Interpretation**

        The 400-ROI representation provides a
        more detailed description of regional
        functional connectivity. However, increased spatial granularity
        does not necessarily improve classification. With a small sample, the larger feature
        space may increase model complexity
        and sensitivity to noise. 
        """
    )


# =========================================================
# SECTION 3: MODEL COMPARISON
# =========================================================

# ============================================================
# INTERACTIVE MODEL COMPARISON
# ============================================================

st.divider()

st.header("3. Interactive Model Comparison")

RESULTS_DIR = APP_DIR / "results"

metrics_path = RESULTS_DIR / "ml_loso_metrics.csv"
predictions_path = RESULTS_DIR / "ml_loso_predictions.csv"
folds_path = RESULTS_DIR / "ml_loso_folds.csv"

if (
    metrics_path.exists()
    and predictions_path.exists()
    and folds_path.exists()
):

    metrics = pd.read_csv(metrics_path)
    predictions = pd.read_csv(predictions_path)
    folds = pd.read_csv(folds_path)

    st.markdown("""
    Classification performance was evaluated using
    Leave-One-Subject-Out Cross-Validation (LOSO-CV).

    Each participant was excluded from model training
    in turn, and predictions were generated for
    both experimental conditions.
    """)

    # ========================================================
    # FILTERS
    # ========================================================

    col1, col2 = st.columns(2)

    with col1:

        selected_modalities = st.multiselect(
            "Select input representations",
            options=metrics["Modality"].unique(),
            default=list(metrics["Modality"].unique())
        )

    with col2:

        selected_models = st.multiselect(
            "Select models",
            options=metrics["Model"].unique(),
            default=list(metrics["Model"].unique())
        )

    filtered = metrics[
        metrics["Modality"].isin(selected_modalities)
        & metrics["Model"].isin(selected_models)
    ].copy()

    if filtered.empty:

        st.warning("No models selected.")

    else:

        # ====================================================
        # PERFORMANCE TABLE
        # ====================================================

        st.subheader("Classification Performance")

        display_columns = [
            "Modality",
            "Model",
            "Accuracy",
            "Balanced Accuracy",
            "Precision",
            "Recall",
            "Specificity",
            "F1-score",
            "ROC-AUC",
            "N subjects"
        ]

        st.dataframe(
            filtered[display_columns].style.format({
                "Accuracy": "{:.3f}",
                "Balanced Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "Specificity": "{:.3f}",
                "F1-score": "{:.3f}",
                "ROC-AUC": "{:.3f}"
            }),
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Download filtered results",
            data=filtered.to_csv(index=False),
            file_name="filtered_ml_results.csv",
            mime="text/csv"
        )

        # ====================================================
        # INTERACTIVE PERFORMANCE CHART
        # ====================================================

        st.subheader("Performance Across Models")

        selected_metric = st.selectbox(
            "Select evaluation metric",
            [
                "Accuracy",
                "Balanced Accuracy",
                "Precision",
                "Recall",
                "Specificity",
                "F1-score",
                "ROC-AUC"
            ]
        )

        fig = px.bar(
            filtered,
            x="Model",
            y=selected_metric,
            color="Modality",
            barmode="group",
            hover_data=["N subjects"],
            title=f"{selected_metric} Across Models and Representations"
        )

        fig.update_yaxes(
            range=[0, 1]
        )

        fig.update_layout(
            height=500,
            legend_title="Input representation"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ====================================================
        # ROC CURVES
        # ====================================================

        st.subheader("Receiver Operating Characteristic Curves")

        selected_modality = st.selectbox(
            "Representation for ROC curves",
            selected_modalities
        )

        fig_roc = go.Figure()

        for model_name in selected_models:

            subset = predictions[
                (predictions["Modality"] == selected_modality)
                & (predictions["Model"] == model_name)
            ]

            if subset.empty:
                continue

            y_true = subset["True label"].to_numpy()
            y_prob = subset["LSD probability"].to_numpy()

            if len(np.unique(y_true)) < 2:
                continue

            fpr, tpr, _ = roc_curve(
                y_true,
                y_prob
            )

            auc_value = roc_auc_score(
                y_true,
                y_prob
            )

            fig_roc.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{model_name} (AUC={auc_value:.3f})"
                )
            )

        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Chance",
                line=dict(
                    color="gray",
                    dash="dash"
                )
            )
        )

        fig_roc.update_layout(
            title=f"LOSO ROC Curves: {selected_modality}",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=500
        )

        st.plotly_chart(
            fig_roc,
            use_container_width=True
        )

        # ====================================================
        # PARTICIPANT-LEVEL PERFORMANCE
        # ====================================================

        st.subheader("Participant-Level Performance")

        selected_model = st.selectbox(
            "Select model for participant-level analysis",
            selected_models
        )

        participant_results = folds[
            (folds["Modality"] == selected_modality)
            & (folds["Model"] == selected_model)
        ]

        fig_subjects = px.bar(
            participant_results,
            x="Subject",
            y="Accuracy",
            title=(
                f"LOSO Accuracy by Participant: "
                f"{selected_model}"
            )
        )

        fig_subjects.update_yaxes(
            range=[0, 1]
        )

        st.plotly_chart(
            fig_subjects,
            use_container_width=True
        )

        st.caption("""
        Participant-level accuracy is calculated using
        the held-out acquisitions from each participant.
        With one LSD and one placebo acquisition,
        possible accuracy values are 0, 0.5, and 1.
        """)

else:

    st.warning(
        "ML LOSO results are not available. "
        "Run train_ml_loso.py to generate the CSV files."
    )



# =========================================================
# SECTION 5: NEXT ANALYSIS
# =========================================================

st.header("5. Deep Learning Extensions")

st.markdown("""
The next stage investigates whether deep learning
architectures can identify additional discriminative
information from fMRI-derived data.

Three complementary architectures are examined:

- **LSTM:** Temporal dependencies in regional BOLD signals.
- **CNN:** Patterns within functional connectivity matrices.
- **GNN:** Graph-based interactions between brain networks.

Results are presented separately in the
**Deep Learning Classification** page.
""")

st.info("""
Navigate to the Deep Learning Classification page
to explore the LSTM, CNN, and GNN results.
""")

