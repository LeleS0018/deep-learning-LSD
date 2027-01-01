import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from pathlib import Path

from nilearn import datasets, surface, plotting
from nilearn.image import new_img_like


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Interactive Brain Visualization",
    page_icon="🧠",
    layout="wide"
)

st.title("Hello! Welcome to the interactive brain visualization page.")

st.markdown("""
### This is my independent research project exploring the effects of lysergic acid diethylamide (LSD) on functional brain organization.

To navigate throughout the project, I recommand you to start with the overview page,  which provides a summary of the project and the main research questions. In the meantime, this page provides an interactive visualization offunctional connectivity differences between LSD and placebo conditions! Connectivity changes are examined using the Schaefer 100-region cortical parcellation. The analysis focuses on regional differences in functional connectivity rather than  changes in regional BOLD activity.
""")

st.divider()


# ============================================================
# 2. PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

FC_DIR = PROJECT_DIR / "data" / "connectivity_matrices_ds003059"

FC_DIR = (
    PROJECT_DIR
    / "data"
    / "connectivity_matrices_ds003059"
)

# ============================================================
# CONNECTIVITY FILE DIAGNOSTICS
# ============================================================

with st.expander("Connectivity File Diagnostics", expanded=True):

    for subject_dir in sorted(FC_DIR.glob("sub-*"))[:3]:

        subject = subject_dir.name

        st.write(f"### {subject}")

        for condition in ["LSD", "PLCB"]:

            filename = (
                f"{subject}_{condition}_"
                "average_connectivitymatrix100.npy"
            )

            path = subject_dir / condition / filename

            st.write(
                f"{condition} file exists:",
                path.exists()
            )

            if path.exists():

                try:
                    matrix = np.load(path)

                    st.write(
                        "Shape:",
                        matrix.shape
                    )

                    st.write(
                        "All finite:",
                        np.isfinite(matrix).all()
                    )

                except Exception as error:

                    st.error(
                        f"Unable to load {filename}: {error}"
                    )


                    
# ============================================================
# 3. LOAD ATLAS AND SURFACES
# ============================================================

@st.cache_resource
def load_brain_resources():

    atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=100,
        yeo_networks=7,
        resolution_mm=2
    )

    fsaverage = datasets.fetch_surf_fsaverage(
        mesh="fsaverage5"
    )

    return atlas, fsaverage


atlas, fsaverage = load_brain_resources()


# ============================================================
# 4. LOAD CONNECTIVITY MATRICES
# ============================================================

@st.cache_data
def load_connectivity_data():

    matrices = {}

    for subject_dir in sorted(
        FC_DIR.glob("sub-*")
    ):

        subject = subject_dir.name

        subject_data = {}

        for condition in ["PLCB", "LSD"]:

            filename = (
                f"{subject}_{condition}_"
                "average_connectivitymatrix100.npy"
            )

            path = (
                subject_dir
                / condition
                / filename
            )

            if not path.exists():
                continue

            matrix = np.load(
                path
            ).astype(np.float64)

            if matrix.shape != (100, 100):
                continue

            if not np.isfinite(matrix).all():
                continue

            matrix = (
                matrix + matrix.T
            ) / 2

            subject_data[condition] = matrix

        # Retain paired observations
        if all(
            condition in subject_data
            for condition in ["PLCB", "LSD"]
        ):

            matrices[subject] = subject_data

    return matrices


connectivity_data = load_connectivity_data()

subjects = sorted(
    connectivity_data.keys()
)

if not subjects:

    st.error(
        "No paired 100-ROI connectivity matrices found."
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

    # Exclude self-connections
    np.fill_diagonal(z, 0)

    return z


# ============================================================
# 6. SIDEBAR CONTROLS
# ============================================================

st.sidebar.header("Visualization Controls")

analysis_level = st.sidebar.radio(
    "Analysis level",
    [
        "Group average",
        "Individual participant"
    ]
)

selected_subject = None

if analysis_level == "Individual participant":

    selected_subject = st.sidebar.selectbox(
        "Select participant",
        subjects
    )

hemisphere = st.sidebar.selectbox(
    "Hemisphere",
    [
        "Both hemispheres",
        "Left hemisphere",
        "Right hemisphere"
    ]
)

color_limit = st.sidebar.slider(
    "Color scale limit (Fisher z)",
    min_value=0.05,
    max_value=1.00,
    value=0.30,
    step=0.05
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Positive values indicate higher connectivity "
    "under LSD relative to placebo."
)


# ============================================================
# 7. COMPUTE CONNECTIVITY DIFFERENCES
# ============================================================

def compute_connectivity_difference():

    if analysis_level == "Individual participant":

        data = connectivity_data[selected_subject]

        z_lsd = fisher_z(
            data["LSD"]
        )

        z_plcb = fisher_z(
            data["PLCB"]
        )

        return z_lsd - z_plcb

    differences = []

    for subject in subjects:

        data = connectivity_data[subject]

        z_lsd = fisher_z(
            data["LSD"]
        )

        z_plcb = fisher_z(
            data["PLCB"]
        )

        differences.append(
            z_lsd - z_plcb
        )

    return np.mean(
        differences,
        axis=0
    )


delta_fc = compute_connectivity_difference()


# ============================================================
# 8. ROI-LEVEL CONNECTIVITY CHANGE
# ============================================================

def compute_roi_changes(matrix):

    matrix = matrix.copy()

    np.fill_diagonal(
        matrix,
        np.nan
    )

    return np.nanmean(
        matrix,
        axis=1
    )


roi_changes = compute_roi_changes(
    delta_fc
)


# ============================================================
# 9. CREATE NIFTI IMAGE
# ============================================================

@st.cache_data
def get_atlas_data():

    atlas_img = atlas.maps

    from nilearn.image import load_img

    img = load_img(
        atlas_img
    )

    return img


atlas_img = get_atlas_data()

atlas_data = atlas_img.get_fdata()

new_data = np.zeros_like(
    atlas_data,
    dtype=np.float32
)

# Atlas labels are indexed from 1 to 100
for roi_index in range(100):

    atlas_label = roi_index + 1

    new_data[
        atlas_data == atlas_label
    ] = roi_changes[roi_index]


roi_img = new_img_like(
    atlas_img,
    new_data
)


# ============================================================
# 10. PROJECT DATA ONTO CORTICAL SURFACE
# ============================================================

@st.cache_data
def get_surface_geometry():

    left_coords, left_faces = surface.load_surf_mesh(
        fsaverage.infl_left
    )

    right_coords, right_faces = surface.load_surf_mesh(
        fsaverage.infl_right
    )

    return (
        left_coords,
        left_faces,
        right_coords,
        right_faces
    )


(
    coords_left,
    faces_left,
    coords_right,
    faces_right
) = get_surface_geometry()


texture_left = surface.vol_to_surf(
    roi_img,
    fsaverage.pial_left
)

texture_right = surface.vol_to_surf(
    roi_img,
    fsaverage.pial_right
)


# ============================================================
# 11. INTERACTIVE 3D SURFACE
# ============================================================

def plot_surface(
    coords,
    faces,
    texture,
    title,
    color_limit
):

    x, y, z = coords.T

    i, j, k = faces.T

    fig = go.Figure()

    fig.add_trace(
        go.Mesh3d(

            x=x,
            y=y,
            z=z,

            i=i,
            j=j,
            k=k,

            intensity=texture,

            colorscale="RdBu_r",

            cmin=-color_limit,
            cmax=color_limit,

            showscale=True,

            colorbar=dict(
                title="Δ FC (z)"
            ),

            opacity=1.0,

            hovertemplate=(
                "Connectivity difference: "
                "%{intensity:.3f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title=title,

        scene=dict(

            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),

            aspectmode="data"
        ),

        height=550,

        margin=dict(
            l=0,
            r=0,
            t=50,
            b=0
        )
    )

    return fig


st.markdown("""
The cortical maps display the mean change in
functional connectivity associated with each
region. For each ROI, connectivity differences are
averaged across its connections with the
remaining cortical regions. Positive values indicate higher mean connectivity
under LSD, whereas negative values indicate
lower mean connectivity relative to placebo.
""")

if hemisphere == "Both hemispheres":

    col1, col2 = st.columns(2)

    with col1:

        fig_left = plot_surface(
            coords_left,
            faces_left,
            texture_left,
            "Left Hemisphere",
            color_limit
        )

        st.plotly_chart(
            fig_left,
            use_container_width=True
        )

    with col2:

        fig_right = plot_surface(
            coords_right,
            faces_right,
            texture_right,
            "Right Hemisphere",
            color_limit
        )

        st.plotly_chart(
            fig_right,
            use_container_width=True
        )

elif hemisphere == "Left hemisphere":

    fig_left = plot_surface(
        coords_left,
        faces_left,
        texture_left,
        "Left Hemisphere",
        color_limit
    )

    st.plotly_chart(
        fig_left,
        use_container_width=True
    )

else:

    fig_right = plot_surface(
        coords_right,
        faces_right,
        texture_right,
        "Right Hemisphere",
        color_limit
    )

    st.plotly_chart(
        fig_right,
        use_container_width=True
    )




st.info("""
**Interpretation note**

The current visualization represents changes
in mean regional functional connectivity,
not changes in regional neural activity
or direct evidence of causal effects.
""")