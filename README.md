
# AnimalCLEF26 - Multi-Species Animal Re-Identification

Semester project for the **MPV course**.

## Task

The goal of the AnimalCLEF26 challenge is to identify individual animals across different photographs, including individuals that were not present in the training data.

The project focuses on four datasets:
- **LynxID2025** - 946 test images
- **SalamanderID2025** - 689 test images
- **SeaTurtleID2022** - 500 test images
- **TexasHornedLizards** - 274 test images

In total, the system predicts identities for **2,409 test images**.

## Approach

The solution combines pretrained image representations, local feature matching, learned pairwise similarity, and species-specific clustering strategies.

### Global Features

Two pretrained models are used to extract image embeddings:
- **MegaDescriptor-L-384**
- **MIEW-ID MSv3**

Cosine similarity is used to compare the embeddings.

### Local Feature Matching

Local image features are extracted using:
- **ALIKED**
- **DISK**

The extracted keypoints are matched using **LightGlue**.

Local matching is performed on selected candidate pairs to reduce computational cost. For horned lizards, all image pairs are compared.

### Learned Similarity

Logistic regression is trained on labeled image pairs to combine different similarity scores.

**WCCN (Within-Class Covariance Normalization)** is used to transform selected embeddings based on within-individual variation.

### Species-Specific Strategies

Different approaches are used for each dataset:

- **Lynx:** Two-stage matching. Known individuals are assigned first, and the remaining images are clustered to discover new identities.

- **Salamanders:** Two-stage matching with WCCN-transformed MIEW-ID features combined with the original global similarities.

- **Sea Turtles:** Joint clustering of training and test images using WCCN-transformed MegaDescriptor and MIEW-ID similarities, combined with weights of 0.3 and 0.7.

- **Horned Lizards:** Cross-species transfer. A similarity model trained on labeled lynx and salamander pairs is applied to horned lizard images.

Agglomerative hierarchical clustering with average linkage is used to form identity groups.

## Results

The final solution achieved a **Public Adjusted Rand Index (ARI) of 0.67981** on Kaggle.

The course target was **0.40**.

The final submission contains predicted cluster labels for all 2,409 test images.

## Repository Contents

- `mpv-final.ipynb` — Complete implementation of the solution.
- `submission.csv` — Final predicted identity clusters.
- `README.md` — Project description and instructions.

## How to Run

The notebook is designed to run in a **Kaggle Notebook environment with GPU acceleration**.

1. Upload `mpv-final.ipynb` to Kaggle.
2. Attach the AnimalCLEF26 competition dataset.
3. Enable GPU acceleration and internet access if pretrained models need to be downloaded.
4. Run notebook sections **1–8** in order.
5. The final submission will be saved as `/kaggle/working/submission.csv`.

The notebook installs the required wildlife-related libraries and uses pretrained models downloaded from external sources.

### Optional Appendices

The notebook also includes two optional sections:

- **Appendix A - Experimental Validation:** Additional experiments comparing similarity methods and clustering thresholds using labeled training data.

- **Appendix B - Visualizations:** t-SNE visualizations and examples of predicted clusters.


## Notes

No separate trained model checkpoint is included in this repository. The solution uses publicly available pretrained models, which are loaded directly in the notebook. Additional components, such as WCCN transformations and logistic regression classifiers, are fitted during execution. Therefore, the complete solution is provided in `mpv-final.ipynb`, which contains all the code needed to reproduce the pipeline and generate `submission.csv`.

