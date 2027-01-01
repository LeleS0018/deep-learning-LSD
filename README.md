## An Exploratory fMRI Analysis Using Machine Learning and Deep Learning ##
<img width="1681" height="1137" alt="image" src="https://github.com/user-attachments/assets/70728e9a-0880-4dd3-aab3-3c3f944fdf19" />


This is my independent research project exploring the effects of lysergic acid diethylamide (LSD) on functional brain organization.

Link to the Streamlit Application : https://deep-learning-lsd-9kvo4rsaketrmnsrbueq9e.streamlit.app/

To navigate throughout the project, I recommand you to start with the overview page, which provides a summary of the project and the main research questions. In the meantime, this page provides an interactive visualization offunctional connectivity differences between LSD and placebo conditions! Connectivity changes are examined using the Schaefer 100-region cortical parcellation. The analysis focuses on regional differences in functional connectivity rather than changes in regional BOLD activity.

## Research Questions ##
These research questions are meant to be exploratory and the main goal is to explore analytical tools (machine and deep learning) applied to fMRI data.

- **Question 1** : Which fMRI-derived representation is most informative for classifying LSD and placebo conditions: regional BOLD time series, seven-network functional connectivity, or connectivity matrices derived from 100- and 400-region parcellations?
- **Question 2**: Can deep learning models outperform traditional machine learning models in classifying LSD and placebo conditions
- **Question 3** : How does functional brain connectivity differ between LSD and placebo conditions at individual, regional, and large-scale network levels?

## Dataset and Methods ##
The analyses use publicly available neuroimaging data from OpenNeuro ds003059, associated with Carhart-Harris et al. (2016), including 15 participants with separate LSD and placebo fMRI scans. Three complementary approaches are implemented:
- **Machine Learning**: Logistic Regression, Support Vector Machine, Random Forest, and K-Nearest Neighbors applied to regional BOLD time series and functional connectivity representations.
- **Deep Learning**: Long Short-Term Memory (LSTM), Convolutional Neural Networks (CNN), and Graph Neural Networks (GNN).
- **Functional Connectivity**: Regional and network-level comparisons using the Schaefer cortical parcellation and seven Yeo networks, including exploratory statistical analyses and brain visualizations.

#### Reference for the dataset ####
Robin Carhart-Harris et al. (2020). Neural correlates of the LSD experience revealed by multimodal neuroimaging. OpenNeuro. [Dataset] doi: 10.18112/openneuro.ds003059.v1.0.0

## Streamlit Application ##

You can visualize the project through a streamlit dashboard presenting six pages
- **App** : A simple visualization tool presenting the left and right hemisphere of participants (grouped or individually) using Plotly
- **Overview**: A rapid overview of the research questions, dataset and tools used
- **Question 1** 
- **Question 2**
- **Question 3**
- **References**

## Limitations ##

This is an independent exploratory project developed to learn and apply computational neuroimaging methods. The interpretation of the findings is quite limited, due to the relatively small sample size used, the high-dimensional connectivity features and different methods used (i.e : validation strategy) used between the trained models. Furthermore, the analyses have not undergone peer review and should not be interpreted as evidence of causal neural mechanisms!
