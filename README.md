# Healthy and Diseased Plant Leaves Classification

A deep learning project focused on plant disease classification, visual error analysis, and the investigation of systematic weaknesses in image-based diagnosis models.

## Overview

This project investigates how image classification models recognize plant diseases and whether visual error analysis can reveal limitations in their predictions.

Using the **PlantVillage dataset**, the project explores different approaches to plant disease classification, comparing model architectures and examining misclassified images to identify recurring patterns and potential inconsistencies in the dataset labels.

A particular focus is placed on distinguishing between two visually similar diseases:

- **Gray Leaf Spot (GLS)** — *Cercospora zeae-maydis*
- **Northern Leaf Blight (NLB)** — *Exserohilum turcicum*

The investigation explores whether some apparent classification errors could be explained by overlapping visual symptoms or possible co-infections that are not represented by the dataset's single-label annotations.

## Objectives

- Develop and evaluate deep learning models for plant disease classification.
- Compare a custom Convolutional Neural Network (CNN) with a pretrained ResNet50 architecture.
- Investigate classification errors through visual analysis.
- Apply explainability techniques to understand which image regions influence model predictions.
- Examine potential dataset labeling inconsistencies, particularly in visually similar diseases.
- Evaluate whether targeted classification experiments can provide additional evidence about the identified weaknesses.

## Dataset

The project uses the [PlantVillage dataset](https://huggingface.co/datasets/mohanty/PlantVillage), containing images of healthy and diseased plant leaves.

The dataset includes 21 classification categories, covering multiple plant species and diseases.

Images are processed as RGB inputs with a resolution of 256 × 256 pixels.

## Methodology

### 1. Image Classification

Two deep learning architectures are investigated:

- **Custom CNN:** A convolutional neural network developed specifically for the classification task.
- **ResNet50:** A pretrained architecture using ImageNet weights, adapted for the plant disease classification problem.

Both models are evaluated on the multi-class classification task.

### 2. Visual Error Analysis

Misclassified images are examined to identify recurring patterns and understand the limitations of the models.

The analysis includes:

- Confusion matrices and prediction comparisons.
- Examination of particularly difficult disease categories.
- **Grad-CAM:** Visualization of image regions that contribute to model predictions.
- **SHAP:** Feature attribution to investigate the influence of different image regions.

### 3. GLS vs. NLB Investigation

A more focused binary classification experiment examines the confusion between Gray Leaf Spot and Northern Leaf Blight.

This investigation explores whether the observed classification errors are caused by visual similarities between the diseases or potentially by images exhibiting symptoms of multiple infections.

The binary experiment also includes an external AI-based classification comparison.

## Results and Findings

The binary classification experiment produced the following results:

| Model | Accuracy |
|---|---:|
| Custom CNN | 90.21% |
| ResNet50 | 89.30% |
| Claude Opus 5.5 | 94.19% |

The visual analysis revealed recurring confusion between GLS and NLB, with both architectures struggling to consistently distinguish certain images.

These observations motivate further investigation into possible co-infections and single-label dataset annotations. However, classification errors and visual explanations alone are not sufficient to establish the presence of multiple infections; expert validation would be necessary to confirm this hypothesis.

## Repository Structure

```text
Project-Healthy-and-Diseased-Plant-Leaves/
│
├── saved_models/              # Trained model checkpoints
│
├── utils/                     # Auxiliary functions and utilities
│
├── Project.ipynb              # Main project notebook
│
├── Claude's GLS vs. NLB
│   (short).pdf                 # Focused GLS vs. NLB analysis
│
├── Claude's test results.png  # External model evaluation
├── Claude's test results
│   - binary.png               # Binary classification results
│
├── requirements.txt           # Python dependencies
├── script.sh                  # Execution script
└── Questions.txt              # Initial project questions
```

## Technologies

- **Python 3.11**
- **TensorFlow / Keras** — Deep learning model development.
- **NumPy / Pandas** — Data manipulation.
- **Matplotlib** — Data visualization.
- **Scikit-learn** — Model evaluation and classification metrics.
- **SHAP** — Model explainability.
- **Jupyter Notebook** — Experimentation and analysis.
- **CUDA / cuDNN** — GPU acceleration through WSL2.

## Setup and Execution

### Requirements

- Windows 10/11 with WSL2 enabled.
- Ubuntu (or another supported Linux distribution) running under WSL2.
- NVIDIA GPU with compatible Windows drivers supporting CUDA through WSL2.
- Python 3.11.
- CUDA-compatible TensorFlow environment.

**Important:** GPU acceleration is configured through WSL2. Running the project directly under native Windows is not the intended setup.

### 1. Configure WSL2

Install WSL2 and an Ubuntu distribution if they are not already available.

Install the appropriate NVIDIA Windows driver with WSL2 CUDA support. A separate Linux NVIDIA display driver should not be installed inside WSL2.

### 2. Clone the Repository

Open your WSL2 terminal and clone the repository:

```bash
git clone https://github.com/DS-AI-Project/Project-Healthy-and-Diseased-Plant-Leaves.git
cd Project-Healthy-and-Diseased-Plant-Leaves
```

### 3. Create a Virtual Environment

Create and activate a Python virtual environment:

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

Upgrade pip and install the project dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Make sure the installed TensorFlow, CUDA, and cuDNN versions are compatible with one another.

### 5. Verify GPU Availability

Check whether TensorFlow can access your GPU:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

If the GPU is correctly configured, it should appear in the output.

### 6. Run the Notebook

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `Project.ipynb` to explore the experiments and analysis.

### Additional Notes

- WSL2 is required for the intended GPU-accelerated setup, but the Python code can also run on CPU.
- GPU acceleration requires compatible NVIDIA drivers and CUDA/cuDNN libraries.
- Deep learning experiments can be computationally intensive, so a compatible NVIDIA GPU is recommended.
