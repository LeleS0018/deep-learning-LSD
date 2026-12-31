from altair import Data
import streamlit as st
from pathlib import Path

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Overview | LSD fMRI Project",
    page_icon="🧠",
    layout="wide"
)

# ============================================================
# HEADER
# ============================================================

st.title("Overview")

st.markdown(
    "### An exploratory fMRI analysis using machine learning, deep learning and functional connectivity approaches"
)

st.markdown("""
The aim of this project project is to investigates differences in brain activity and
functional connectivity between LSD and placebo conditions
using publicly available functional magnetic resonance imaging
(fMRI) data. 

1. **Machine Learning:** Evaluating whether conventional
   classification models can distinguish LSD from placebo
   using different fMRI-derived representations.

2. **Deep Learning:** Investigating whether neural network
   architectures can identify discriminative patterns
   in temporal brain activity and functional connectivity.

3. **Functional Connectivity Analysis:** Exploring
   differences in regional and large-scale brain
   connectivity between LSD and placebo conditions.
""")

st.info(
    "Note that this is an independent research project "
    "developed to learn computational tools and apply them to a scientific "
    "investigation. All the presented analyses have not undergone peer review."
)



# ============================================================
# 2. DATASET
# ============================================================

st.divider()

st.header("1. Dataset")

st.markdown("""
The analyses use publicly available neuroimaging data from the OpenNeuro Dataset ds003059 
: “Neural correlates of the LSD experience revealed by multimodal neuroimaging” (Carhart-Harris et al., 2020). 
The analyses focus on regional BOLD time series and functional connectivity matrices derived from these data.

The analytical dataset contains observations from
participants scanned under LSD and placebo conditions.
""")

st.markdown(
    "[Access the OpenNeuro dataset]"
    "(https://openneuro.org/datasets/ds003059)"
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Participants",
    "15"
)

col2.metric(
    "Connectivity matrices",
    "30"
)

col3.metric(
    "Experimental conditions",
    "2"
)

st.caption("""
These figures correspond to the 400-ROI connectivity
matrices successfully loaded during the current analyses.
""")




# ============================================================
# 3. DATA REPRESENTATIONS
# ============================================================

st.divider()

st.header("2. fMRI Data Representations")

st.markdown("""
Different representations of fMRI-derived data are
 used to examine whether LSD-related brain
 activity patterns can be distinguished from 
 placebo conditions. Three complementary representations
are investigated to examine how temporal information
and spatial resolution influence classification
performance.
""")

tab1, tab2, tab3 = st.tabs([
    "BOLD Time Series",
    "Functional Connectivity",
    "Brain Networks"
])


with tab1:

    st.subheader("Regional BOLD Time Series")

    st.markdown("""
    BOLD time series represent fluctuations in the
    blood-oxygen-level-dependent signal over time.  
      They preserve temporal information that may
    be relevant for distinguishing LSD and
    placebo conditions. These data are particularly relevant for
    recurrent neural network architectures,
    including Long Short-Term Memory (LSTM) models.
    """)


with tab2:

    st.subheader("Functional Connectivity Matrices")

    st.markdown("""
    Functional connectivity matrices summarize statistical associations
      between regional BOLD time series. In this project, functional 
      connectivity is estimated using pairwise correlations between
        brain regions, providing a representation of the brain's 
        functional organization (Smith et al., 2013).

    Two spatial resolutions are examined using the Schaefer cortical parcellation (schaefer et al., 2018):

    - **Schaefer 100 ROI:** A lower-dimensional representation comprising 100 cortical regions.
    - **Schaefer 400 ROI:** A higher-resolution representation comprising 400 cortical region.

    These representations are used for conventional
    machine learning and convolutional neural
    network classification.
    """)


with tab3:

    st.subheader("Large-Scale Brain Networks")

    st.markdown("""
    Functional connectivity is also examined at the level of the 
    seven large-scale cortical networks identified by Yeo et al. (2011):

    1. Visual
    2. Somatomotor
    3. Dorsal Attention
    4. Salience/Ventral Attention
    5. Limbic
    6. Control
    7. Default Mode Network

    Network-level representations provide a
    lower-dimensional description of functional
    brain organization. They are particularly relevant for examining
    large-scale connectivity patterns and
    graph-based neural network models.
    """)



# ============================================================
# RESEARCH QUESTIONS
# ============================================================

st.divider()

st.header("3. Research Questions")

st.markdown("""
The project addresses three principal research questions,
each corresponding to a dedicated analytical section.
""")

st.markdown("""
### Research Question 1: Machine Learning Classification

#### Which fMRI-derived representations are most informativ for distinguishing LSD from placebo conditions using conventional machine learning models?

This analysis examines whether classification performance
varies according to the representation of brain activity
and functional connectivity.

Four representations are investigated:

- Regional BOLD time series.
- Seven-network functional connectivity.
- Schaefer 100-region functional connectivity.
- Schaefer 400-region functional connectivity.

Conventional machine learning models are evaluated
to determine how input representation and spatial
resolution influence classification performance.

""")

st.divider()

st.markdown("""
### Research Question 2: Deep Learning Classification

#### Can deep learning architectures improve the classification of LSD and placebo conditions compared with conventional machine learning models?

This analysis investigates three neural network
architectures designed to process different
representations of fMRI-derived data:

- **Long Short-Term Memory (LSTM):**
  Examines temporal dependencies in regional
  BOLD time series.

- **Convolutional Neural Network (CNN):**
  Identifies discriminative patterns within
  functional connectivity matrices.

- **Graph Neural Network (GNN):**
  Examines interactions between large-scale
  brain networks using graph-based representations.

The analysis explores whether these architectures
can identify patterns that may not be captured
by conventional machine learning approaches.
""")

st.divider()

st.markdown("""
### Research Question 3: Functional Connectivity Analysis

#### How does functional brain connectivity differ between LSD and placebo conditions at regional and large-scale network levels?**

This analysis explores differences in functional
connectivity independently of classification
performance.

Five complementary analytical dimensions are examined:
**3.1. Individual Functional Connectivity** 

**3.2. Regional Functional Connectivity**

**3.3. Large-Scale Network Connectivity** 

**3.4. Statistical Analysis of Connectivity Differences** 

**3.5. Brain Network Visualization** 
""")


# ============================================================
# 5. ANALYTICAL APPROACH
# ============================================================

st.divider()

st.header("4. Analytical Approach")

st.markdown("""
The project combines three complementary
analytical approaches.
""")

col1, col2, col3 = st.columns(3)

with col1:

    st.subheader("Machine Learning")

    st.markdown("""
    Conventional classification models:

    - Logistic Regression
    - Support Vector Machine
    - Random Forest
    - K-Nearest Neighbors

    These models provide baseline approaches
    for evaluating the predictive information
    contained in different fMRI representations.
    """)


with col2:

    st.subheader("Deep Learning")

    st.markdown("""
    Three neural network architectures:

    - Long Short-Term Memory (LSTM)
    - Convolutional Neural Network (CNN)
    - Graph Neural Network (GNN)

    These architectures examine temporal,
    matrix-based, and graph-structured
    representations of brain activity.
    """)


with col3:

    st.subheader("Connectivity Analysis")

    st.markdown("""
    Exploratory analyses include:

    - Regional connectivity matrices
    - LSD versus placebo differences
    - Within-network connectivity
    - Between-network connectivity
    - Brain network visualizations

    These analyses complement the
    predictive classification results.
    """)


st.divider()

st.caption(
    "Independent exploratory research project | "
    "OpenNeuro ds003059 | "
    "LSD and functional brain connectivity"
)