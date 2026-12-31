import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from nilearn import datasets, plotting
from nilearn.image import load_img, new_img_like
from pathlib import Path

from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests



# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Functional Connectivity Analysis",
    page_icon="🧠",
    layout="wide"
)

st.title("Functional Connectivity Analysis")

st.markdown("""
### Research Question 3: Functional Connectivity Analysis

#### How does functional brain connectivity differ between LSD and placebo conditions at individual, regional, and large-scale network levels?

This analysis investigates differences in functional
connectivity between LSD and placebo conditions. Functional connectivity describes statistical
relationships between activity signals recorded
from different brain regions (Smith et al., 2013). Connectivity is examined using the Schaefer
400-region cortical parcellation (Schaefer et al., 2018)
and the seven large-scale cortical networks
identified by Yeo et al. (2011). The analyses use paired observations and
Fisher z-transformed connectivity estimates.

Three complementary levels are investigated:

1. **Individual connectivity:** Differences between
   LSD and placebo within individual participants.

2. **Regional connectivity:** Differences across
   400 cortical regions of interest.

3. **Network connectivity:** Within-network and
   between-network differences across the seven
   Yeo cortical networks.

Statistical comparisons and interactive brain
visualizations complement these analyses.
""")

with st.expander("Statistical Methods", expanded=False):

    st.markdown("""
    ### 1. Connectivity Estimation

    Functional connectivity was represented using
    pairwise correlations between regional BOLD
    time series (Smith et al., 2013).

    Correlation coefficients were transformed using
    Fisher's z-transformation before statistical
    analysis (Fisher, 1921).

    ### 2. Paired Comparisons

    Within-participant differences were calculated
    by subtracting placebo connectivity estimates
    from LSD connectivity estimates.

    These differences were evaluated using
    one-sample t-tests against zero.

    ### 3. Multiple Comparisons

    False discovery rate (FDR) correction was
    applied using the Benjamini-Hochberg procedure
    (Benjamini & Hochberg, 1995).

    Edge-level and network-level analyses were
    treated as separate families of statistical
    comparisons.
    """)
st.divider()


# ============================================================
# 2. PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\Leandre Sabourin\Music\Desktop"
    r"\Projet VSCode\deep-learning-LSD"
)

TS_DIR = (
    PROJECT_DIR
    / "data"
    / "time_series_ds003059"
)

FC_DIR = (
    PROJECT_DIR
    / "data"
    / "connectivity_matrices_ds003059"
)


# ============================================================
# 3. ATLAS
# ============================================================

@st.cache_resource
def load_atlas():

    atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=400,
        yeo_networks=7,
        resolution_mm=2
    )

    labels = [
        label.decode("utf-8")
        if isinstance(label, bytes)
        else str(label)
        for label in atlas.labels
    ]

    # Some atlas versions include a background label.
    if len(labels) == 401:
        labels = labels[1:]

    if len(labels) != 400:
        raise ValueError(
            f"Expected 400 ROI labels, found {len(labels)}."
        )

    networks = []

    for label in labels:

        parts = label.split("_")

        if len(parts) < 3:
            raise ValueError(
                f"Unexpected atlas label: {label}"
            )

        networks.append(parts[2])

    return atlas, labels, np.array(networks)


try:
    atlas, roi_labels, network_labels = load_atlas()

except Exception as error:

    st.error(f"Unable to load Schaefer atlas: {error}")
    st.stop()


NETWORK_ORDER = [
    "Vis",
    "SomMot",
    "DorsAttn",
    "SalVentAttn",
    "Limbic",
    "Cont",
    "Default"
]

NETWORK_NAMES = {
    "Vis": "Visual",
    "SomMot": "Somatomotor",
    "DorsAttn": "Dorsal Attention",
    "SalVentAttn": "Salience/Ventral Attention",
    "Limbic": "Limbic",
    "Cont": "Control",
    "Default": "Default Mode"
}

NETWORK_ORDER = [
    network
    for network in NETWORK_ORDER
    if network in set(network_labels)
]

if len(NETWORK_ORDER) != 7:
    st.error(
        "The atlas does not contain the expected "
        "seven Yeo networks."
    )
    st.stop()

DISPLAY_NAMES = [
    NETWORK_NAMES[network]
    for network in NETWORK_ORDER
]


# ============================================================
# 4. LOAD PAIRED CONNECTIVITY DATA
# ============================================================

@st.cache_data
def load_connectivity_data(root):

    data = {}

    for subject_dir in sorted(root.glob("sub-*")):

        if not subject_dir.is_dir():
            continue

        subject = subject_dir.name
        matrices = {}

        for condition in ["LSD", "PLCB"]:

            filename = (
                f"{subject}_{condition}_"
                "average_connectivitymatrix400.npy"
            )

            path = (
                subject_dir
                / condition
                / filename
            )

            if not path.exists():
                continue

            matrix = np.load(path).astype(np.float64)

            if matrix.shape != (400, 400):
                continue

            if not np.isfinite(matrix).all():
                continue

            # Enforce symmetry
            matrix = (matrix + matrix.T) / 2

            matrices[condition] = matrix

        # Retain only paired participants
        if "LSD" in matrices and "PLCB" in matrices:

            data[subject] = matrices

    return data


fc_data = load_connectivity_data(FC_DIR)

subjects = sorted(fc_data.keys())

if not subjects:

    st.error(
        "No paired 400-ROI connectivity matrices found."
    )
    st.stop()


# ============================================================
# 5. FISHER Z TRANSFORMATION
# ============================================================

def fisher_z(matrix):

    matrix = np.clip(
        matrix,
        -0.999999,
        0.999999
    )

    z = np.arctanh(matrix)

    # Self-correlations are excluded
    np.fill_diagonal(z, np.nan)

    return z


# ============================================================
# 6. PREPARE PAIRED DATA
# ============================================================

@st.cache_data
def prepare_paired_data(data):

    lsd = []
    placebo = []

    for subject in sorted(data):

        lsd.append(
            fisher_z(data[subject]["LSD"])
        )

        placebo.append(
            fisher_z(data[subject]["PLCB"])
        )

    lsd = np.stack(lsd)
    placebo = np.stack(placebo)

    differences = lsd - placebo

    return lsd, placebo, differences


z_lsd, z_placebo, delta_fc = prepare_paired_data(
    fc_data
)

n_subjects = len(subjects)

mean_lsd = np.nanmean(z_lsd, axis=0)
mean_placebo = np.nanmean(z_placebo, axis=0)

mean_delta = np.nanmean(delta_fc, axis=0)


# ============================================================
# 7. NETWORK AGGREGATION
# ============================================================

def aggregate_networks(matrix, labels):

    result = np.zeros((7, 7))

    for i, network_i in enumerate(NETWORK_ORDER):

        idx_i = np.where(
            labels == network_i
        )[0]

        for j, network_j in enumerate(NETWORK_ORDER):

            idx_j = np.where(
                labels == network_j
            )[0]

            values = matrix[
                np.ix_(idx_i, idx_j)
            ]

            # Remove diagonal for within-network FC
            if i == j:

                mask = ~np.eye(
                    len(idx_i),
                    dtype=bool
                )

                values = values[mask]

            result[i, j] = np.nanmean(values)

    return result


network_lsd = np.stack([
    aggregate_networks(matrix, network_labels)
    for matrix in z_lsd
])

network_placebo = np.stack([
    aggregate_networks(matrix, network_labels)
    for matrix in z_placebo
])

network_delta = network_lsd - network_placebo

mean_network_lsd = network_lsd.mean(axis=0)
mean_network_placebo = network_placebo.mean(axis=0)
mean_network_delta = network_delta.mean(axis=0)


# ============================================================
# 8. STATISTICAL TESTS
# ============================================================

def statistical_tests(differences):

    """
    One-sample paired-difference tests against zero.

    Differences have shape:
    (subjects, regions, regions)
    """

    n_subjects, n_regions, _ = differences.shape

    upper = np.triu_indices(
        n_regions,
        k=1
    )

    edge_data = differences[
        :,
        upper[0],
        upper[1]
    ]

    t_values, p_values = ttest_1samp(
        edge_data,
        popmean=0,
        axis=0,
        nan_policy="omit"
    )

    p_adjusted = np.full(
        p_values.shape,
        np.nan
    )

    significant = np.zeros(
        p_values.shape,
        dtype=bool
    )

    valid = np.isfinite(p_values)

    if valid.any():

        reject, corrected, _, _ = multipletests(
            p_values[valid],
            alpha=0.05,
            method="fdr_bh"
        )

        p_adjusted[valid] = corrected
        significant[valid] = reject

    results = pd.DataFrame({

        "ROI 1": upper[0] + 1,
        "ROI 2": upper[1] + 1,

        "Mean difference": np.nanmean(
            edge_data,
            axis=0
        ),

        "t statistic": t_values,

        "p value": p_values,

        "FDR p value": p_adjusted,

        "Significant FDR": significant

    })

    return results


@st.cache_data
def compute_edge_statistics(differences):

    return statistical_tests(differences)


edge_results = compute_edge_statistics(delta_fc)

# ============================================================
# NETWORK COORDINATES
# ============================================================

@st.cache_resource
def get_network_coordinates():

    roi_coords = plotting.find_parcellation_cut_coords(
        labels_img=atlas.maps
    )

    coordinates = []

    for network in NETWORK_ORDER:

        indices = np.where(
            network_labels == network
        )[0]

        network_center = roi_coords[indices].mean(
            axis=0
        )

        coordinates.append(network_center)

    return np.array(coordinates)


# ============================================================
# CREATE REGIONAL CONNECTIVITY MAP
# ============================================================

@st.cache_data
def create_connectivity_map(mean_difference):

    # Average connectivity differences for each ROI
    regional_changes = np.nanmean(
        mean_difference,
        axis=1
    )

    # Load Schaefer atlas
    atlas_img = load_img(atlas.maps)

    atlas_data = atlas_img.get_fdata()

    # Create empty brain volume
    brain_data = np.zeros_like(
        atlas_data,
        dtype=np.float32
    )

    # Assign connectivity difference to each ROI
    for roi_index in range(400):

        atlas_label = roi_index + 1

        brain_data[
            atlas_data == atlas_label
        ] = regional_changes[roi_index]

    # Create NIfTI image
    connectivity_img = new_img_like(
        atlas_img,
        brain_data
    )

    return connectivity_img

# ============================================================
# GLASS BRAIN VISUALIZATION
# ============================================================

def display_glass_brain(connectivity_img, color_limit):

    fig = plt.figure(figsize=(12, 5))

    plotting.plot_glass_brain(
        connectivity_img,
        display_mode="lyrz",
        plot_abs=False,
        cmap="RdBu_r",
        vmin=-color_limit,
        vmax=color_limit,
        colorbar=True,
        title="Regional Functional Connectivity Differences",
        figure=fig
    )

    st.pyplot(fig)

    plt.close(fig)


    # ============================================================
# ANATOMICAL CONNECTIVITY MAP
# ============================================================

def display_stat_map(connectivity_img, color_limit):

    fig = plt.figure(figsize=(12, 5))

    plotting.plot_stat_map(
        connectivity_img,
        display_mode="ortho",
        cmap="RdBu_r",
        symmetric_cbar=True,
        vmin=-color_limit,
        vmax=color_limit,
        threshold=0.01,
        colorbar=True,
        title="Regional Connectivity Differences: LSD - Placebo",
        figure=fig
    )

    st.pyplot(fig)

    plt.close(fig)
# ============================================================
# 9. NETWORK STATISTICS
# ============================================================

def compute_network_statistics(network_differences):

    rows = []

    for i in range(7):

        for j in range(i, 7):

            values = network_differences[
                :,
                i,
                j
            ]

            t_stat, p_value = ttest_1samp(
                values,
                popmean=0
            )

            rows.append({

                "Network 1": DISPLAY_NAMES[i],
                "Network 2": DISPLAY_NAMES[j],

                "Connection type": (
                    "Within-network"
                    if i == j
                    else "Between-network"
                ),

                "Mean difference": values.mean(),

                "SD difference": values.std(ddof=1),

                "t statistic": t_stat,

                "p value": p_value

            })

    results = pd.DataFrame(rows)

    valid = results["p value"].notna()

    results["FDR p value"] = np.nan
    results["Significant FDR"] = False

    if valid.any():

        reject, corrected, _, _ = multipletests(
            results.loc[valid, "p value"],
            alpha=0.05,
            method="fdr_bh"
        )

        results.loc[valid, "FDR p value"] = corrected
        results.loc[valid, "Significant FDR"] = reject

    return results


network_results = compute_network_statistics(
    network_delta
)
def plot_network_graph(matrix, title, threshold=0.05):

    import networkx as nx

    G = nx.Graph()

    for i, name in enumerate(DISPLAY_NAMES):
        G.add_node(i, label=name)

    for i in range(7):
        for j in range(i + 1, 7):

            weight = matrix[i, j]

            if np.isfinite(weight) and abs(weight) >= threshold:
                G.add_edge(i, j, weight=weight)

    pos = nx.circular_layout(G)

    fig = go.Figure()

    for u, v, data in G.edges(data=True):

        weight = data["weight"]

        x0, y0 = pos[u]
        x1, y1 = pos[v]

        color = (
            "red" if weight > 0
            else "blue"
        )

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    width=min(12, max(1, abs(weight) * 20)),
                    color=color
                ),
                hoverinfo="text",
                text=f"{DISPLAY_NAMES[u]} ↔ {DISPLAY_NAMES[v]}: {weight:.3f}",
                showlegend=False
            )
        )

    node_x = []
    node_y = []
    node_labels = []

    for node in G.nodes():

        x, y = pos[node]

        node_x.append(x)
        node_y.append(y)
        node_labels.append(DISPLAY_NAMES[node])

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_labels,
            textposition="top center",
            marker=dict(
                size=25,
                color="#8ecae6",
                line=dict(
                    width=2,
                    color="white"
                )
            ),
            hoverinfo="text",
            showlegend=False
        )
    )

    fig.update_layout(
        title=title,
        height=600,
        xaxis=dict(visible=False),
        yaxis=dict(
            visible=False,
            scaleanchor="x",
            scaleratio=1
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=30, t=60, b=30)
    )

    return fig


def plot_heatmap(
    matrix,
    title,
    labels=None,
    color_limit=None
):

    values = np.asarray(matrix)

    if color_limit is None:

        finite = values[np.isfinite(values)]

        color_limit = (
            np.max(np.abs(finite))
            if len(finite)
            else 1
        )

    fig = go.Figure(

        data=go.Heatmap(

            z=values,

            x=labels,
            y=labels,

            colorscale="RdBu_r",

            zmin=-color_limit,
            zmax=color_limit,

            colorbar=dict(
                title="Fisher z"
            )
        )
    )

    fig.update_layout(

        title=title,

        height=550,

        xaxis_title="Region / Network",
        yaxis_title="Region / Network"
    )

    return fig


# ============================================================
# 11. SIDEBAR
# ============================================================


st.sidebar.header("Analysis Controls")

selected_subject = st.sidebar.selectbox(
    "Select participant",
    subjects
)

analysis_resolution = st.sidebar.radio(
    "Connectivity resolution",
    [
        "Seven Yeo networks",
        "400 cortical ROIs"
    ]
)

selected_roi = None
selected_network = None

if analysis_resolution == "400 cortical ROIs":

    selected_roi = st.sidebar.selectbox(
        "Select cortical region",
        range(400),
        format_func=lambda i: roi_labels[i]
    )

else:

    selected_network = st.sidebar.selectbox(
        "Select brain network",
        NETWORK_ORDER,
        format_func=lambda x: NETWORK_NAMES[x]
    )

st.sidebar.markdown("---")

st.sidebar.caption(
    "All group comparisons use paired LSD "
    "and placebo observations."
)

# ============================================================
# 12. SUMMARY
# ============================================================

st.header("1. Dataset and Analysis Summary")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Paired participants",
    n_subjects
)

col2.metric(
    "Cortical ROIs",
    400
)

col3.metric(
    "Unique connections",
    79800
)

st.markdown("""
Functional connectivity differences are calculated
within participants after Fisher z transformation. Positive values indicate greater functional
connectivity under LSD relative to placebo. Negative values indicate lower connectivity
under LSD relative to placebo.
""")

st.divider()


# ============================================================
# 13. ANALYSIS TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "1. Individual Exploration",
    "2. Regional Connectivity",
    "3. Network Connectivity",
    "4. Statistical Results",
    "5. Brain Visualizations"

])

# ============================================================
# TAB 1: INDIVIDUAL EXPLORATION
# ============================================================

with tab1:

    st.header("Individual Functional Connectivity")

    st.markdown(
        f"Selected participant: **{selected_subject}**"
    )

    subject_data = fc_data[selected_subject]

    individual_lsd = fisher_z(
        subject_data["LSD"]
    )

    individual_placebo = fisher_z(
        subject_data["PLCB"]
    )

    individual_delta = (
        individual_lsd - individual_placebo
    )

    # Select representation
    if analysis_resolution == "Seven Yeo networks":

        display_lsd = aggregate_networks(
            individual_lsd,
            network_labels
        )

        display_placebo = aggregate_networks(
            individual_placebo,
            network_labels
        )

        display_delta = display_lsd - display_placebo

        labels = DISPLAY_NAMES

    else:

        display_lsd = individual_lsd
        display_placebo = individual_placebo
        display_delta = individual_delta

        labels = None

    # Connectivity matrices
    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            plot_heatmap(
                display_lsd,
                "LSD Connectivity",
                labels
            ),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            plot_heatmap(
                display_placebo,
                "Placebo Connectivity",
                labels
            ),
            use_container_width=True
        )

    st.plotly_chart(
        plot_heatmap(
            display_delta,
            "Individual LSD - Placebo Difference",
            labels
        ),
        use_container_width=True
    )

    # Connectivity profile
    st.markdown("### Connectivity Profile")

    if analysis_resolution == "400 cortical ROIs":

        profile = pd.DataFrame({
            "Region": roi_labels,
            "LSD": individual_lsd[selected_roi],
            "Placebo": individual_placebo[selected_roi],
            "Difference": individual_delta[selected_roi]
        })

    else:

        network_index = NETWORK_ORDER.index(
            selected_network
        )

        profile = pd.DataFrame({
            "Network": DISPLAY_NAMES,
            "LSD": display_lsd[network_index],
            "Placebo": display_placebo[network_index],
            "Difference": display_delta[network_index]
        })

    profile = profile.dropna()

    st.dataframe(
        profile,
        hide_index=True,
        use_container_width=True
    )


# ============================================================
# TAB 2: REGIONAL CONNECTIVITY
# ============================================================

with tab2:

    st.header("Regional Functional Connectivity")

    st.markdown("""
    The following matrices represent group-level
    connectivity estimates calculated from paired
    participants.The difference matrix displays the mean
    within-participant difference between
    LSD and placebo.
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            plot_heatmap(
                mean_lsd,
                "Mean LSD Connectivity"
            ),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            plot_heatmap(
                mean_placebo,
                "Mean Placebo Connectivity"
            ),
            use_container_width=True
        )

    st.plotly_chart(
        plot_heatmap(
            mean_delta,
            "Mean LSD − Placebo Difference"
        ),
        use_container_width=True
    )

    st.markdown("### Regional Mean Connectivity Changes")

    regional_changes = np.nanmean(
        mean_delta,
        axis=1
    )

    regional_df = pd.DataFrame({

        "ROI": roi_labels,

        "Mean difference": regional_changes

    })

    regional_df["Absolute difference"] = (
        regional_df["Mean difference"].abs()
    )

    regional_df = regional_df.sort_values(
        "Absolute difference",
        ascending=False
    )

    st.dataframe(
        regional_df,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download regional results",
        regional_df.to_csv(index=False),
        "regional_connectivity_results.csv",
        "text/csv"
    )


# ============================================================
# TAB 3: NETWORK CONNECTIVITY
# ============================================================

with tab3:

    st.header("Large-Scale Network Connectivity")

    st.markdown("""
    Functional connectivity was aggregated
    across the seven Yeo cortical networks. Within-network connectivity represents
    connections between different ROIs
    belonging to the same network. Between-network connectivity represents
    connections linking ROIs from
    different networks.
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            plot_heatmap(
                mean_network_lsd,
                "LSD Network Connectivity",
                DISPLAY_NAMES
            ),
            use_container_width=True
        )

    with col2:

        st.plotly_chart(
            plot_heatmap(
                mean_network_placebo,
                "Placebo Network Connectivity",
                DISPLAY_NAMES
            ),
            use_container_width=True
        )

    st.plotly_chart(
        plot_heatmap(
            mean_network_delta,
            "LSD − Placebo Network Differences",
            DISPLAY_NAMES
        ),
        use_container_width=True
    )

    st.markdown("### Within- and Between-Network Results")

    st.dataframe(
        network_results,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download network results",
        network_results.to_csv(index=False),
        "network_connectivity_results.csv",
        "text/csv"
    )


# ============================================================
# TAB 4: STATISTICAL RESULTS
# ============================================================

with tab4:

    st.header("Statistical Analysis")

    st.markdown("""
    Paired connectivity differences were
    evaluated using one-sample t-tests
    against zero. False discovery rate correction was
    applied using the Benjamini-Hochberg
    procedure. Edge-level and network-level analyses
    were treated as separate families
    of statistical comparisons.
    """)

    n_significant_edges = int(
        edge_results["Significant FDR"].sum()
    )

    n_significant_networks = int(
        network_results["Significant FDR"].sum()
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "FDR-significant edges",
        n_significant_edges
    )

    col2.metric(
        "FDR-significant network comparisons",
        n_significant_networks
    )

    st.subheader("Edge-Level Statistics")

    show_significant_only = st.checkbox(
        "Show only FDR-significant edges",
        value=False
    )

    displayed_edges = edge_results.copy()

    if show_significant_only:

        displayed_edges = displayed_edges[
            displayed_edges["Significant FDR"]
        ]

    st.dataframe(
        displayed_edges,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download edge-level statistics",
        edge_results.to_csv(index=False),
        "edge_statistics.csv",
        "text/csv"
    )

    st.subheader("Network-Level Statistics")

    st.dataframe(
        network_results,
        hide_index=True,
        use_container_width=True
    )

    st.warning("""
    With a relatively small sample and 79,800
    edge-level comparisons, statistical power
    is limited.

    The absence of FDR-significant connections
    should not be interpreted as evidence
    that no connectivity differences exist.
    """)

# ============================================================
# TAB 5: BRAIN CONNECTIVITY MAPS
# ============================================================

with tab5:

    st.header("Brain Connectivity Visualization")

    st.markdown("""
    These visualizations illustrate regional differences
    in functional connectivity between LSD and placebo
    conditions.

    For each cortical region, connectivity differences
    are averaged across its connections with the
    remaining regions.

    Positive values indicate greater mean functional
    connectivity under LSD, whereas negative values
    indicate lower connectivity relative to placebo.

    These maps are descriptive and should not be
    interpreted as statistical significance maps.
    """)

    connectivity_img = create_connectivity_map(
        mean_delta
    )

    color_limit = st.slider(
        "Color scale limit (Fisher z)",
        min_value=0.01,
        max_value=0.50,
        value=0.10,
        step=0.01
    )

    tab_glass, tab_stat = st.tabs([
        "Glass Brain",
        "Anatomical Map"
    ])

    with tab_glass:

        st.subheader("Glass Brain")

        display_glass_brain(
            connectivity_img,
            color_limit
        )

        st.caption("""
        Glass-brain projection of regional mean
        functional connectivity differences.
        """)

    with tab_stat:

        st.subheader("Anatomical Connectivity Map")

        display_stat_map(
            connectivity_img,
            color_limit
        )

        st.caption("""
        Anatomical visualization of regional
        connectivity differences over MRI slices.
        """)