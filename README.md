# InfiniView

**Beyond the pixel grid: continuous image exploration**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-red)

InfiniView was developed for the RSNA 2026 Vibe Coding Hackathon
by a father–daughter team combining clinical radiology expertise
with machine learning research. 

## Overview

Medical images are conventionally represented as discrete grids of pixels.
When clinicians and researchers magnify a region of interest, conventional
viewers estimate intermediate pixel intensities using interpolation.

InfiniView explores an alternative approach by representing a medical image as a continuous coordinate-based neural function rather
than as a fixed pixel grid.

InfiniView is an interactive research prototype that fits implicit neural
representations (INRs) to medical images and enables continuous-coordinate
rendering at user-selected sampling densities without retraining the AI models.

The application compares conventional interpolation against two deep learning
representations, including a recently developed architecture with
learnable product-structured activations (LRNN).

![InfiniView application overview](figures/demo.png)

*InfiniView interactive interface demonstrating a controlled 4×
spatial subsampling benchmark on an abdominal CT slice.
Conventional interpolation and neural representations are compared
using quantitative metrics and side-by-side image visualization.*

## Motivation

Radiologists routinely magnify medical images to examine anatomical
boundaries, tissue structures, and regions of interest. Conventional
interpolation provides a computationally efficient solution, but its
behavior is determined by fixed interpolation kernels.

Coordinate-based neural representations offer an alternative in which
image intensities are modeled by a learned continuous function.

InfiniView investigates the potential benefits and limitations of this
approach through an interactive reference-based comparison framework.

The intended users are medical imaging researchers, imaging informatics
developers, radiologists interested in emerging visualization technologies,
and educators exploring neural image representations.

## Features

- Interactive medical image exploration through a Streamlit app interface.
- Image-specific fitting without requiring a pretrained model or a large
  external training dataset.
- Continuous-coordinate rendering at multiple sampling densities.
- Interactive region-of-interest selection and magnification without
  retraining the neural representation.
- Side-by-side comparison of bicubic interpolation, Lanczos interpolation,
  LRNN, and SIREN.
- Controlled pixel-withholding experiments to evaluate interpolation
  accuracy against known reference intensities.
- Quantitative evaluation using peak signal-to-noise ratio (PSNR), structural similarity (SSIM), mean squared error (MSE), and mean absolute error (MAE).
- Separate evaluation on withheld pixels.
- Comparison of model parameter counts, parameter storage, fitting time,
  and rendering time.
- Configurable neural network and optimization hyperparameters.
- Visualization of optimization convergence.
- CPU and CUDA support through PyTorch.
- Export of experimental configurations, quantitative metrics,
  predictions, optimization histories and trained model weights
  for reproducibility.

## Methodology

### Continuous image representation

An implicit neural representation models an image as a function

$$
f_\theta : [-1,1]^2 \rightarrow \mathbb{R},
$$

where the input is a normalized spatial coordinate $(x,y)$ and the output
is the predicted image intensity at that coordinate.

The model parameters are optimized using observed image intensities:

$$
\theta^* =
\arg\min_\theta
\frac{1}{|\Omega|}
\sum_{(x_i,y_i)\in\Omega}
\left|f_\theta(x_i,y_i)-I(x_i,y_i)\right|^2,
$$

where $\Omega$ denotes the set of observed pixel coordinates.

Once fitted, the neural representation can be evaluated at new spatial
coordinates without further optimization.

### Compared methods

| Method | Representation |
| --- | --- |
| Bicubic | Conventional cubic interpolation |
| Lanczos | Windowed sinc interpolation |
| SIREN | Neural representation with sinusoidal activations |
| LRNN | Neural representation with learnable product-structured activations |

LRNN introduces learnable activation functions constructed from products
of trainable univariate functions, providing an alternative to conventional
fixed-activation neural networks.

The LRNN implementation is based on the architecture introduced by
Saanjali Maharaj and Prasanth B. Nair in
[Deep Learning with Learnable Product-Structured Activations](https://openreview.net/pdf?id=EB2Qgp5Vb0)
(ICLR 2026).

InfiniView applies this architecture to continuous medical image representation and interactive visualization.

### Controlled pixel-withholding benchmark

To evaluate interpolation accuracy, InfiniView optionally withholds
pixels from a reference image using regular spatial subsampling.

For a spatial subsampling factor of $s$, every $s$-th pixel
along each spatial dimension is retained.

| Spatial subsampling factor | Approximate observed pixels |
| --- | ---: |
| 1× (Explore mode) | 100% |
| 2× | 25% |
| 3× | 11.11% |
| 4× | 6.25% |

The compared methods receive the same observed image samples.
Neural representations are optimized using observed pixels, and
predictions are evaluated against the original reference image.

Withheld-pixel metrics specifically measure prediction accuracy at
coordinates excluded from optimization.

This is a controlled image-domain interpolation benchmark, not a
simulation of CT acquisition, reduced radiation dose, or scanner
spatial resolution.

### Interactive rendering

After optimization, users can select a region of interest and adjust
the rendering refinement factor.

The neural models are evaluated directly at the requested coordinates,
rather than repeatedly resizing a previously rendered neural image.

Rendering refinement increases the density of sampled coordinates,
not the amount of measured anatomical information.

In Benchmark mode, the original image serves as the reference,
while the observed image contains only the retained samples.

When the rendering refinement factor equals the spatial
subsampling factor, the rendered coordinates align with the
original reference grid. Finer rendering grids contain additional
coordinates for which independently measured reference intensities
are unavailable.

The current interface displays the reference crop only when
the rendering and reference grids match exactly.

## Getting Started

### Prerequisites

- Python 3.10 or 3.11 recommended
- pip
- CUDA-compatible GPU optional

A GPU is recommended for faster neural fitting, but is not required.

### Installation

Clone this repository and navigate to its root directory.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Or on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA acceleration, install the appropriate PyTorch build for your
system following the official instructions at
https://pytorch.org/get-started/locally/.

### Launch the application

```bash
streamlit run infiniview.py
```

The application will open in your browser.

## Using InfiniView

1. Upload a suitable grayscale image.
2. Choose an operating mode:
   - **Explore:** Fit neural representations to the full input image.
   - **Benchmark:** Retain a subset of reference pixels using regular
     spatial subsampling to evaluate interpolation accuracy.
3. Select the neural representations to evaluate.
4. Configure optimization and network settings.
5. Fit the selected neural representations.
6. Compare rendered images and quantitative evaluation metrics,
   where applicable.
7. Select a region of interest using the interactive crop controls.
8. Adjust rendering refinement to explore the fitted representations
   at different sampling densities without retraining.
9. Export experimental configurations, predictions, metrics,
   optimization histories, and model weights.

## Demo Video
https://github.com/user-attachments/assets/e65063a3-69e7-4c9c-aec0-fa24e5fd58f6

## Experimental Evaluation

InfiniView was evaluated on three example CT slices spanning the
chest, brain, and abdomen. Each image was evaluated under 2× and 4×
regular spatial subsampling, yielding six controlled experiments.

### Experimental configuration

| Setting | Value |
| --- | --- |
| Spatial subsampling | 2× and 4× |
| Optimizer | Adam |
| Optimization iterations | 1,000 |
| Initial learning rate | 0.001 |
| Early stopping | Disabled |
| Random seed | 42 |
| LRNN first/hidden omega | 20 / 20 |
| SIREN first/hidden omega | 20 / 20 |
| LRNN parameters | 123,411 |
| SIREN parameters | 123,827 |
| Learning-rate schedule | Original per-model |
| Hardware | NVIDIA GeForce RTX 4090 |

The neural models were approximately parameter-matched, with a
parameter count difference of less than 0.4%. Each architecture
retained its original learning-rate scheduling strategy.

### Quantitative results

The primary evaluation metric is PSNR computed exclusively at
withheld pixel coordinates, which were not used during fitting.

**Withheld-pixel PSNR (dB; higher is better)**

| Anatomy | Factor | Bicubic | Lanczos | LRNN | SIREN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chest | 2× | 30.50 | 30.20 | 31.92 | **32.22** |
| Chest | 4× | 26.29 | 25.97 | **26.67** | 26.26 |
| Brain | 2× | 29.43 | 29.24 | 30.81 | **31.63** |
| Brain | 4× | 24.68 | 24.40 | **26.46** | 26.24 |
| Abdomen | 2× | 28.66 | 28.55 | 30.23 | **31.09** |
| Abdomen | 4× | 22.69 | 22.36 | 23.78 | **24.41** |

![Quantitative results](figures/quantitative_results.png)

*Withheld-pixel PSNR across six controlled interpolation benchmarks.*

### Key findings

- LRNN outperformed bicubic interpolation in withheld-pixel PSNR
  across all six experiments, with a mean improvement of 1.27 dB.
- SIREN outperformed bicubic interpolation in five of six
  experiments, with a mean improvement of 1.60 dB.
- SIREN achieved the highest withheld-pixel PSNR in all three
  2× subsampling experiments.
- LRNN achieved the highest withheld-pixel PSNR in two of the
  three 4× subsampling experiments.
- Bicubic interpolation achieved the highest full-image SSIM
  in all six experiments.
- SIREN was substantially faster to optimize than LRNN under
  the evaluated implementations and hardware.

These findings demonstrate trade-offs between pixel-level
fidelity, structural similarity, and computational cost rather
than universal superiority of any individual method.

### Qualitative comparison

![Qualitative results](figures/qualitative_results.png)

*Comparison of conventional interpolation and neural representations
under 4× spatial subsampling across three anatomical regions.*

Neural representations exhibit different interpolation behavior
from conventional methods. In selected regions, LRNN produces
less pronounced oscillatory textures than SIREN. However, both
AI methods can introduce artificial image structures.

### Continuous-coordinate exploration

![Continuous rendering](figures/continuous_rendering.png)

*Identical regions rendered at 4× and 8× refinement without
retraining the neural representations. The 4× rendering grid
corresponds to the reference sampling grid, whereas 8× refinement
queries coordinates at a finer sampling density.*

This demonstrates the ability to evaluate a fitted neural image
representation at different coordinate sampling densities.

No independently measured reference is available for the additional coordinates introduced by 8× refinement. Consequently, visually sharper or smoother structures must **not**
be interpreted as recovered anatomical information.

### Computational trade-offs

| Model | Parameters | Parameter storage | Fitting time range |
| --- | ---: | ---: | ---: |
| LRNN | 123,411 | 493,644 bytes | 27.5–199.5 s |
| SIREN | 123,827 | 495,308 bytes | 3.3–5.3 s |

Parameter storage refers to uncompressed model parameters only,
not a complete compressed image representation.

### Reproducibility

Complete experiment configurations, quantitative metrics, model
weights, optimization histories, and rendered predictions are
contained in the exported experiment archives in `results/`.

Consolidated quantitative metrics are available in
[`benchmark_results.csv`](results/benchmark_results.csv).

These experiments are exploratory, use only three CT slices
and a single random seed, and do not establish clinical
superiority, diagnostic accuracy or improved physical
spatial resolution.

## Repository Structure

```text
InfiniView/
├── data/
│   └── Example images
├── figures/
│   ├── demo.png
│   ├── quantitative_results.png
│   ├── qualitative_results.png
│   └── continuous_rendering.png
├── modules/
│   ├── lrnn/               # LRNN architecture and utilities
│   ├── __init__.py
│   ├── siren.py            # SIREN implementation
│   ├── utils.py
│   └── WIRE_LICENSE.txt
├── preprocessing/          # DICOM-to-PNG conversion scripts
│   ├── get_ab_ct.py
│   └── get_head_ct.py
├── results/
│   ├── refined_views/      # ROI rendering examples
│   ├── benchmark_results.csv
│   └── ZIP files           # Experimental outputs
├── .gitignore
├── infiniview.py           # Streamlit application
├── README.md
└── requirements.txt
```

## Data and Preprocessing

InfiniView was evaluated using publicly available, de-identified CT
images spanning three anatomical regions.

### Data sources

| Image | Source | License |
| --- | --- | --- |
| Brain CT | [CPAISD: Core-Penumbra Acute Ischemic Stroke Dataset](https://zenodo.org/records/10892316), test split | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Abdominal CT | [C4KC-KiTS](https://doi.org/10.7937/TCIA.2019.IX49E8NX), obtained from the [Saga IT DICOM Sample Catalog](https://saga-it.com/dicom/samples?modality=CT) as a single DICOM instance | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Chest CT | [LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), obtained in preprocessed form as `chest.png` from the [WIRE example data](https://github.com/vishwa91/wire) accompanying Saragadam et al. (CVPR 2023) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) (original dataset) |

The original LIDC-IDRI dataset is licensed under CC BY 3.0.
The chest image was obtained in preprocessed form from the
publicly distributed WIRE example data. Although the WIRE
software is licensed under MIT, no separate license is
explicitly specified for its preprocessed example images.

### Data preparation

The brain and abdominal CT images were converted from DICOM to
windowed, 8-bit grayscale PNG images.

DICOM rescale slope and intercept were applied before intensity
windowing.

| Image | Window level (HU) | Window width (HU) |
| --- | ---: | ---: |
| Brain CT | 40 | 80 |
| Abdominal CT | 40 | 400 |

The `preprocessing/` directory contains scripts documenting these
conversions. Original DICOM files are not distributed with this
repository and must be obtained separately from their respective
providers to reproduce preprocessing.

Preprocessing is not required to launch InfiniView.

The chest CT image was obtained in preprocessed form from the
WIRE project. As documented in Section 2.5 and Figure 8 of the
[WIRE supplementary material](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Saragadam_WIRE_Wavelet_Implicit_CVPR_2023_supplemental.pdf),
the original CT image was sourced from LIDC-IDRI
and denoised using BM3D (σ = 0.1).

InfiniView uses the preprocessed chest image as the reference
for controlled spatial subsampling and interpolation benchmarks.

### Data attribution

- Umerenkov, D., Kudin, S., Peksheva, M., and Pavlov, D. (2024).
  CPAISD: Core-Penumbra Acute Ischemic Stroke Dataset [Dataset].
  Zenodo. https://doi.org/10.5281/zenodo.10892316.

- Heller, N., et al. (2019).
  Data from C4KC-KiTS [Dataset].
  The Cancer Imaging Archive (TCIA).
  https://doi.org/10.7937/TCIA.2019.IX49E8NX.
  Accessed through the Saga IT DICOM Sample Catalog.

- Armato III, S. G., et al. (2015).
  Data From LIDC-IDRI [Dataset].
  The Cancer Imaging Archive (TCIA).
  https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX.
  Accessed in preprocessed form through the WIRE project.

- Saragadam, V., et al. (2023).
  WIRE: Wavelet Implicit Neural Representations.
  IEEE/CVF Conference on Computer Vision and Pattern Recognition
  (CVPR).
  The preprocessed chest image was obtained from the
  accompanying example data.

The brain and abdominal PNG images have been modified from
their original DICOM representations through intensity
windowing and grayscale conversion. The chest image was
previously preprocessed by the WIRE authors.

All three reference images are further processed by InfiniView
through intensity normalization, spatial subsampling, and
interpolation or neural representation fitting.

Third-party datasets and derived images remain subject to
their respective licenses and usage conditions.

## Potential Clinical Integration

InfiniView is designed as a standalone proof of concept for investigating
continuous neural image representations in medical imaging.

A future implementation could integrate with existing medical image
viewers or PACS environments as an optional visualization layer.

Potential applications include:

- Interactive exploration of regions of interest.
- Comparative assessment of medical image interpolation techniques.
- Research into continuous representations of medical images.
- Medical imaging education and visualization.

A clinically integrated implementation would retain the original
medical image as the authoritative reference and clearly distinguish
measured image information from model-estimated intensities.

The current prototype does not implement PACS integration or
clinical DICOM viewing functionality.

## Responsible Use and Known Limitations

**InfiniView is a research prototype and is not intended for clinical
diagnosis or treatment decisions.**

- Neural representations may introduce artificial textures, smoothing,
  oscillations, or misleading structural details.
- Finer coordinate sampling does not establish improved physical
  spatial resolution or recovery of previously unmeasured anatomy.
- Regular pixel withholding does not reproduce the physics of medical
  image acquisition.
- Image similarity metrics do not establish diagnostic accuracy.
- Current experiments use a limited number of two-dimensional images.
- Neural representations require image-specific optimization.
- Grayscale PNG conversion does not preserve the full quantitative
  intensity information or metadata available in DICOM images.
- The application has not undergone clinical validation.

Users should not upload identifiable patient information to a public
deployment of the application.

## Development Journey

InfiniView was developed through an iterative, AI-assisted hackathon
workflow.

The initial investigation focused on sparse-view CT reconstruction.
Preliminary experiments demonstrated the difficulty of consistently
outperforming established iterative reconstruction methods, including total variation-based reconstruction, within the hackathon's time constraints.

The project subsequently shifted toward continuous image representation
and interactive visualization, enabling a more focused investigation
with controlled reference-based evaluation.

AI-assisted development supported application prototyping, debugging,
experiment design, interface development and documentation.

The LRNN architecture originates from prior academic research rather
than being developed from scratch during the hackathon.

Development was informed by complementary expertise in clinical
radiology and machine learning. Clinical consultation helped
contextualize the medical imaging applications, while technical
development and experimental evaluation were led by the machine
learning researcher. 

## Future Work

- Native DICOM support with preservation of quantitative intensities,
  metadata, and windowing controls.
- Extension from two-dimensional images to volumetric CT and MRI.
- Faster fitting and memory-efficient neural representations.
- Larger-scale evaluation across anatomical regions and imaging modalities.
- Investigation of physically realistic image degradation models.
- Spatial uncertainty estimation and visualization.
- Reader studies with radiologists to assess visualization fidelity
  and potential clinical utility.
- Integration with existing medical imaging viewers.

## Acknowledgements

The authors acknowledge the National Cancer Institute and the
Foundation for the National Institutes of Health, and their
critical role in the creation of the free publicly available
LIDC/IDRI Database used in this study.

The authors also acknowledge the WIRE developers for making the code implementations and example data publicly accessible.

## References

1. Maharaj, S., & Nair, P. B. (2026).
   [Deep Learning with Learnable Product-Structured Activations](https://openreview.net/pdf?id=EB2Qgp5Vb0).
   International Conference on Learning Representations (ICLR).

2. Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B.,
   & Wetzstein, G. (2020).
   [Implicit Neural Representations with Periodic Activation Functions](https://arxiv.org/abs/2006.09661).
   Advances in Neural Information Processing Systems (NeurIPS).

3. Umerenkov, D., Kudin, S., Peksheva, M., & Pavlov, D. (2024).
   [CPAISD: Core-Penumbra Acute Ischemic Stroke Dataset](https://doi.org/10.5281/zenodo.10892316) [Dataset].
   Zenodo.

4. Heller, N., Sathianathen, N., Kalapara, A., Walczak, E.,
   Moore, K., Kaluzniak, H., Rosenberg, J., Blake, P., Rengel, Z.,
   Oestreich, M., Dean, J., Tradewell, M., Shah, A., Tejpaul, R.,
   Edgerton, Z., Peterson, M., Raza, S., Regmi, S.,
   Papanikolopoulos, N., & Weight, C. (2019).
   [Data from C4KC-KiTS](https://doi.org/10.7937/TCIA.2019.IX49E8NX) [Dataset].
   The Cancer Imaging Archive (TCIA).
   Accessed through the [Saga IT DICOM Sample Catalog](https://saga-it.com/dicom/samples?modality=CT).

5. Saragadam, V., LeJeune, D., Tan, J., Balakrishnan, G.,
   Veeraraghavan, A., & Baraniuk, R. G. (2023).
   [WIRE: Wavelet Implicit Neural Representations](https://openaccess.thecvf.com/content/CVPR2023/html/Saragadam_WIRE_Wavelet_Implicit_Neural_Representations_CVPR_2023_paper.html).
   IEEE/CVF Conference on Computer Vision and Pattern Recognition
   (CVPR), pp. 18507–18516.
   [Supplementary material](https://openaccess.thecvf.com/content/CVPR2023/supplemental/Saragadam_WIRE_Wavelet_Implicit_CVPR_2023_supplemental.pdf).
   [Code repository](https://github.com/vishwa91/wire) (MIT License).

6. Armato III, S. G., McLennan, G., Bidaut, L., McNitt-Gray, M. F.,
   Meyer, C. R., Reeves, A. P., Zhao, B., Aberle, D. R.,
   Henschke, C. I., Hoffman, E. A., Kazerooni, E. A., MacMahon, H.,
   Van Beek, E. J. R., Yankelevitz, D., Biancardi, A. M.,
   Bland, P. H., Brown, M. S., Engelmann, R. M., Laderach, G. E.,
   Max, D., Pais, R. C., Qing, D. P. Y., Roberts, R. Y.,
   Smith, A. R., Starkey, A., Batra, P., Caligiuri, P.,
   Farooqi, A., Gladish, G. W., Jude, C. M., Munden, R. F.,
   Petkovska, I., Quint, L. E., Schwartz, L. H., Sundaram, B.,
   Dodd, L. E., Fenimore, C., Gur, D., Petrick, N., Freymann, J.,
   Kirby, J., Hughes, B., Casteele, A. V., Gupte, S., Sallam, M.,
   Heath, M. D., Kuhn, M. H., Dharaiya, E., Burns, R., Fryd, D. S.,
   Salganicoff, M., Anand, V., Shreter, U., Vastagh, S.,
   Croft, B. Y., & Clarke, L. P. (2015).
   [Data From LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX) [Dataset].
   The Cancer Imaging Archive (TCIA).
   Accessed in preprocessed form through the WIRE example data.

7. Armato III, S. G., et al. (2011).
   [The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans](https://doi.org/10.1118/1.3528204).
   Medical Physics, 38(2), 915–931.

8. Clark, K., Vendt, B., Smith, K., Freymann, J., Kirby, J.,
   Koppel, P., Moore, S., Phillips, S., Maffitt, D., Pringle, M.,
   Tarbox, L., & Prior, F. (2013).
   [The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository](https://doi.org/10.1007/s10278-013-9622-7).
   Journal of Digital Imaging, 26(6), 1045–1057.

## Citation

If you use the LRNN architecture in your research, please cite:

```bibtex
@inproceedings{lrnn_2026,
  title     = {Deep Learning with Learnable Product-Structured Activations},
  author    = {Maharaj, Saanjali and Nair, Prasanth B.},
  booktitle = {International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=EB2Qgp5Vb0}
}
```

## Intellectual Property and Third-Party Software

InfiniView was developed for the RSNA 2026 Vibe Coding Hackathon.

The LRNN implementation builds upon previously published
research by Saanjali Maharaj and Prasanth B. Nair (ICLR 2026).

The SIREN implementation (`modules/siren.py`) and supporting
utilities (`modules/utils.py`) are derived from the
[WIRE repository](https://github.com/vishwa91/wire)
accompanying Saragadam et al. (CVPR 2023). These components are licensed under the MIT License, Copyright (c) 2022 Vishwanath Saragadam. The original copyright and license notice is retained in [`modules/WIRE_LICENSE.txt`](modules/WIRE_LICENSE.txt). The MIT license applicable to these components does not constitute a project-wide license for InfiniView.

Third-party software, datasets, and medical images remain
subject to their respective licenses and usage conditions.

## Team

InfiniView is a father–daughter collaboration developed for the
RSNA 2026 Vibe Coding Hackathon.

**Saanjali Maharaj**
- PhD Candidate, University of Toronto, Canada
- Machine Learning Research
- Technical development, neural architectures, experimental
  design, and evaluation

**Dr. Paramanand Maharaj**
- Medical Chief of Staff, Eric Williams Medical Sciences Complex, Trinidad and Tobago
- Lead Radiologist, Image Inn Ltd., Trinidad and Tobago
- Clinical consultation and medical imaging perspectives
