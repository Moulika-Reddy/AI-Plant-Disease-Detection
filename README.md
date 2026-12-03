# AI-Based Plant Disease Detection Using Deep Learning

**Course:** CS 5720 – Neural Networks and Deep Learning

**University:** University of Central Missouri

## 1. Project Overview

This project investigates the application of deep learning techniques for the automatic detection and classification of plant leaf diseases. The system focuses on three agricultural crops: tomato, potato, and bell pepper, covering 15 healthy and diseased plant categories.

Two deep learning approaches are developed and compared:

- A Custom Convolutional Neural Network (CNN) trained from scratch.
- A MobileNetV2 model using ImageNet-pretrained weights, transfer learning, and fine-tuning.

The project extends beyond conventional image classification by investigating dataset quality, potential data leakage, model explainability, computational efficiency, prediction confidence, and generalization to external images.

## 2. Problem Statement and Motivation

Plant diseases can significantly affect agricultural productivity and crop quality. Traditional disease identification often requires manual inspection and agricultural expertise.

Deep learning provides an opportunity to automate plant disease recognition. However, models trained on controlled laboratory images may not perform equally well on unfamiliar images containing complex backgrounds, varying lighting conditions, and different leaf orientations.

This project investigates both classification performance and the limitations of applying trained models to unfamiliar images.

## 3. Research Objectives

- Develop a Custom CNN for plant disease classification.
- Implement MobileNetV2 using transfer learning and fine-tuning.
- Investigate exact and near-duplicate images to reduce potential data leakage.
- Address class imbalance using class weights.
- Compare models using classification performance and computational efficiency.
- Apply Grad-CAM to visualize regions influencing model predictions.
- Evaluate model generalization using external images.
- Investigate the effect of image cropping on prediction performance.
- Analyze prediction confidence and high-confidence classification errors.

## 4. Dataset

**Source:** [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)

The dataset contains images belonging to three plant species and 15 classification categories.

### Dataset Summary

| Description | Value |
|---|---:|
| Original images | 20,638 |
| Exact duplicates removed | 14 |
| Cleaned images | 20,624 |
| Corrupted images detected | 0 |
| Original image dimensions | 256 × 256 |
| Plant species | 3 |
| Classification categories | 15 |

### Classification Categories

| Plant | Category |
|---|---|
| Bell pepper | Bacterial spot |
| Bell pepper | Healthy |
| Potato | Early blight |
| Potato | Late blight |
| Potato | Healthy |
| Tomato | Bacterial spot |
| Tomato | Early blight |
| Tomato | Late blight |
| Tomato | Leaf mold |
| Tomato | Septoria leaf spot |
| Tomato | Two-spotted spider mite |
| Tomato | Target spot |
| Tomato | Yellow leaf curl virus |
| Tomato | Mosaic virus |
| Tomato | Healthy |

### Class Distribution

![Class Distribution](results/class_distribution.png)

The dataset exhibits class imbalance, with some disease categories containing substantially more images than others. Class weights are used during model training to address this imbalance.

![Class Weights](results/class_weights.png)

## 5. Dataset Cleaning and Data Leakage Prevention

Dataset quality is important for reliable model evaluation. Exact or visually similar images appearing across training, validation, and testing subsets may result in overly optimistic performance estimates.

The dataset preparation process includes:

1. Dataset exploration and class distribution analysis.
2. Image integrity verification.
3. Exact duplicate identification using image hashing.
4. Removal of 14 exact duplicate images.
5. Creation of provisional stratified dataset splits.
6. Perceptual hashing for near-duplicate screening.
7. Visual investigation of potentially similar image pairs.
8. Finalization and verification of dataset splits.

These procedures were implemented to reduce potential data leakage. They do not guarantee the absence of every possible visually similar image.

## 6. Final Dataset Splitting

The cleaned dataset contains 20,624 images divided into training, validation, and testing subsets.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 14,447 | 70.05% |
| Validation | 3,089 | 14.98% |
| Testing | 3,088 | 14.97% |
| Total | 20,624 | 100% |

![Final Dataset Distribution](results/final_split_distribution.png)

The training dataset is used for learning model parameters, the validation dataset supports model selection, and the held-out test dataset is used for final performance evaluation.

The final image assignments are recorded in `data/final_splits.csv`.

## 7. Image Preprocessing and Data Augmentation

Images are resized to 128 × 128 pixels before being supplied to the models.

The preprocessing pipeline includes:

- Image loading and resizing.
- Model-specific input preprocessing.
- Batch preparation.
- Training image augmentation.
- Class weight calculation.

Data augmentation introduces variations into the training images to improve model robustness and reduce overfitting.

![Data Augmentation](results/data_augmentation.png)

The preprocessing and data loading implementations are available in `src/preprocessing.py` and `src/data_pipeline.py`.

## 8. Custom Convolutional Neural Network

A Custom CNN is developed as the baseline classification model.

The model learns spatial features from plant leaf images and uses the learned representations to classify images into one of the 15 categories.

### Training Configuration

| Configuration | Value |
|---|---:|
| Input dimensions | 128 × 128 |
| Batch size | 32 |
| Output classes | 15 |
| Total parameters | 111,695 |
| Epochs completed | 15 |
| Best epoch | 10 |
| Training time | 9.28 minutes |
| Validation accuracy | 77.08% |
| Validation loss | 0.7525 |

The complete architecture is available in `results/cnn_model_summary.txt`.

### Training Accuracy

![Custom CNN Accuracy](results/cnn_accuracy.png)

### Training Loss

![Custom CNN Loss](results/cnn_loss.png)

The selected trained model is saved as `models/best_cnn.keras`.

## 9. MobileNetV2 Transfer Learning

MobileNetV2 is implemented using pretrained ImageNet weights. Transfer learning enables the model to reuse previously learned visual representations rather than learning all features from scratch.

Training is conducted in two phases.

### Phase 1: Feature Extraction

The pretrained feature extractor is used while training the classification components for the plant disease dataset.

### Phase 2: Fine-Tuning

Selected pretrained layers are made trainable to adapt the learned representations to the plant disease classification task.

### Training Configuration

| Configuration | Value |
|---|---:|
| Pretrained weights | ImageNet |
| Input dimensions | 128 × 128 |
| Batch size | 32 |
| Output classes | 15 |
| Feature extraction epochs | 10 |
| Fine-tuning epochs | 10 |
| Total epochs | 20 |
| Best epoch | 20 |
| Total parameters | 2,423,887 |
| Feature extraction trainable parameters | 165,903 |
| Fine-tuning trainable parameters | 1,676,623 |
| Total training time | 15.88 minutes |
| Feature extraction validation accuracy | 87.25% |
| Fine-tuning validation accuracy | 91.32% |
| Final validation loss | 0.3016 |

Fine-tuning improved validation accuracy by approximately 4.08 percentage points.

### Training Accuracy

![MobileNetV2 Accuracy](results/mobilenet_accuracy.png)

### Training Loss

![MobileNetV2 Loss](results/mobilenet_loss.png)

The selected trained model is saved as `models/best_mobilenet.keras`.

## 10. Model Evaluation and Performance Comparison

Both models are evaluated using the same held-out test dataset containing 3,088 images.

The evaluation includes accuracy, precision, recall, F1-score, confusion matrices, model size, and inference time.

| Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Test images | 3,088 | 3,088 |
| Test accuracy | 75.49% | 90.48% |
| Test loss | 0.8535 | 0.3728 |
| Macro precision | 73.87% | 89.89% |
| Macro recall | 76.55% | 91.06% |
| Macro F1-score | 74.27% | 90.03% |
| Weighted precision | 78.02% | 91.18% |
| Weighted recall | 75.49% | 90.48% |
| Weighted F1-score | 75.92% | 90.45% |
| Correct predictions | 2,331 | 2,794 |
| Incorrect predictions | 757 | 294 |
| Total parameters | 111,695 | 2,423,887 |
| Training time | 9.28 min | 15.88 min |
| Measured inference time | 0.399 ms | 1.970 ms |
| Model size | 1.34 MB | 22.63 MB |

![Model Performance Comparison](results/model_performance_comparison.png)

MobileNetV2 achieved approximately 15 percentage points higher test accuracy and correctly classified 463 additional test images compared with the Custom CNN.

However, the Custom CNN contains fewer parameters, requires less storage, and demonstrates lower measured inference time.

The results illustrate the trade-off between classification performance and computational efficiency. Training and inference times are specific to the experimental environment.

## 11. Confusion Matrix and Class-Wise Evaluation

Confusion matrices are used to investigate correct classifications and misclassifications across the 15 categories.

### Custom CNN

![Custom CNN Confusion Matrix](results/cnn_confusion_matrix.png)

### MobileNetV2

![MobileNetV2 Confusion Matrix](results/mobilenet_confusion_matrix.png)

### Per-Class F1-Score Comparison

![Per-Class F1 Comparison](results/per_class_f1_comparison.png)

Detailed classification reports, normalized confusion matrices, and individual test predictions are available in the `results/` directory.

Macro-averaged metrics are particularly useful because they give equal importance to each classification category despite differences in class distribution.

## 12. Explainable AI Using Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) is applied to investigate the image regions influencing model predictions.

The generated heatmaps support qualitative analysis of whether the models focus on relevant leaf regions, visible disease symptoms, or other image features.

Grad-CAM comparisons include:

- Healthy potato leaves.
- Healthy tomato leaves.
- Bell pepper bacterial spot.
- Tomato early blight.
- Tomato late blight.
- Tomato spider mite damage.
- Misclassified examples.

The implementation is available in `src/gradcam.py`, and generated visualizations are stored locally in `results/gradcam/`.

Grad-CAM provides qualitative explanations of model behavior but does not independently prove that a model has learned biologically meaningful disease characteristics.

## 13. External Image Evaluation

To investigate generalization beyond the PlantVillage dataset, both models are evaluated using six unique external images under two conditions:

- Original images.
- Cropped images.

The experiment contains six unique images, two image conditions, and two models, producing 24 model-image evaluations.

### External Evaluation Results

| Metric | CNN Original | CNN Cropped | MobileNetV2 Original | MobileNetV2 Cropped |
|---|---:|---:|---:|---:|
| Top-1 accuracy | 16.67% | 16.67% | 16.67% | 33.33% |
| Top-2 accuracy | 33.33% | 16.67% | 66.67% | 66.67% |
| Top-3 accuracy | 50.00% | 33.33% | 66.67% | 66.67% |
| Plant species accuracy | 50.00% | 50.00% | 50.00% | 50.00% |
| Health status accuracy | 33.33% | 16.67% | 66.67% | 83.33% |

![External Image Accuracy Comparison](results/external_evaluation/external_accuracy_comparison.png)

The external evaluation demonstrates substantially lower exact-class classification performance than the held-out PlantVillage evaluation.

This observation is consistent with a potential domain shift between controlled dataset images and unfamiliar external images.

The external results are preliminary because the expected labels require verification against the original image sources.

## 14. Effect of Image Cropping

Image cropping is investigated as a preprocessing technique for reducing irrelevant background information.

| Metric | Custom CNN Change | MobileNetV2 Change |
|---|---:|---:|
| Top-1 accuracy | 0.00 pp | +16.67 pp |
| Top-2 accuracy | -16.67 pp | 0.00 pp |
| Top-3 accuracy | -16.67 pp | 0.00 pp |
| Plant species accuracy | 0.00 pp | 0.00 pp |
| Health status accuracy | -16.67 pp | +16.67 pp |

*pp = percentage points.*

Cropping improved MobileNetV2's Top-1 and health status accuracy in this experiment. However, the same preprocessing approach did not improve the Custom CNN and reduced several of its evaluation metrics.

These findings suggest that the effect of cropping may depend on the model architecture and image characteristics.

Because the experiment contains only six unique images, a change of one correct prediction corresponds to approximately 16.67 percentage points. Therefore, these results should not be generalized without additional evaluation.

## 15. Prediction Confidence Analysis

Prediction confidence is analyzed to investigate whether models produce highly confident predictions even when their classifications are incorrect.

| Model and Condition | Mean Confidence | Mean Incorrect Confidence | High-Confidence Errors |
|---|---:|---:|---:|
| Custom CNN – Original | 86.75% | 84.75% | 4 |
| Custom CNN – Cropped | 86.79% | 84.19% | 4 |
| MobileNetV2 – Original | 70.05% | 64.07% | 2 |
| MobileNetV2 – Cropped | 74.70% | 74.39% | 2 |

![External Confidence Comparison](results/external_evaluation/external_confidence_comparison.png)

The Custom CNN produced relatively high prediction confidence despite low external classification accuracy.

MobileNetV2 produced fewer high-confidence errors in this small experiment, although incorrect predictions remained highly confident in some cases.

These observations highlight that prediction confidence should not be interpreted as a guarantee of correctness. A larger evaluation dataset and formal confidence calibration analysis would be required to establish model reliability.

## 16. Technologies Used

- Python 3.12.14
- TensorFlow 2.18.1
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow
- ImageHash
- SciPy
- h5py
- TensorFlow Metal for Apple Silicon GPU acceleration

The primary Python dependencies and their versions are recorded in `requirements.txt`.

## 17. Repository Structure

| File or Directory | Description |
|---|---|
| `src/` | Python source code |
| `data/` | Dataset metadata and split information |
| `models/` | Selected trained models |
| `results/` | Experimental results and visualizations |
| `results/external_evaluation/` | External image evaluation results |
| `results/predictions_original/` | Original image prediction records |
| `results/predictions_cropped/` | Cropped image prediction records |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Repository exclusion rules |
| `README.md` | Project documentation |

### Source Code Organization

| Script | Purpose |
|---|---|
| `explore_dataset.py` | Dataset exploration |
| `visualize_dataset.py` | Dataset visualization |
| `check_dataset.py` | Image integrity and duplicate checks |
| `clean_dataset.py` | Dataset cleaning |
| `split_dataset.py` | Provisional dataset splitting |
| `check_near_duplicates.py` | Near-duplicate screening |
| `find_similar_images.py` | Similar-image identification |
| `visualize_similar_images.py` | Similar-image visualization |
| `finalize_splits.py` | Final dataset splitting |
| `verify_final_splits.py` | Dataset split verification |
| `verify_near_duplicates.py` | Near-duplicate verification |
| `preprocessing.py` | Image preprocessing and augmentation |
| `data_pipeline.py` | Dataset loading and preparation |
| `benchmark_gpu.py` | GPU performance investigation |
| `train_cnn.py` | Custom CNN training |
| `train_mobilenet.py` | Transfer learning and fine-tuning |
| `evaluate_models.py` | Held-out test evaluation |
| `inspect_models.py` | Model inspection |
| `gradcam.py` | Explainable AI visualization |
| `predict.py` | Image prediction |
| `evaluate_external.py` | External image evaluation |

## 18. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Moulika-Reddy/AI-Plant-Disease-Detection.git
cd AI-Plant-Disease-Detection
```

### Step 2: Create a Python Environment

```bash
conda create -n plant_disease python=3.12 -y
conda activate plant_disease
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

For compatible Apple Silicon environments, TensorFlow Metal can optionally be installed for GPU acceleration.

```bash
python -m pip install tensorflow-metal==1.2.0
```

GPU acceleration is hardware and software dependent.

### Step 4: Download the Dataset

Download the PlantVillage dataset from:

https://www.kaggle.com/datasets/emmarex/plantdisease

Extract the dataset into:

`data/raw/PlantVillage/`

The original and cleaned image datasets are excluded from GitHub because of their size.

### Step 5: Dataset Exploration and Cleaning

```bash
python src/explore_dataset.py
python src/visualize_dataset.py
python src/check_dataset.py
python src/clean_dataset.py
```

### Step 6: Dataset Splitting and Verification

The repository includes the final split manifest used in the experiments.

The dataset splitting and duplicate investigation scripts are provided for reproducing the preparation methodology.

```bash
python src/split_dataset.py
python src/check_near_duplicates.py
python src/find_similar_images.py
python src/visualize_similar_images.py
python src/finalize_splits.py
python src/verify_final_splits.py
python src/verify_near_duplicates.py
```

### Step 7: Model Training

```bash
python src/train_cnn.py
python src/train_mobilenet.py
```

The selected trained models are stored in the `models/` directory.

### Step 8: Model Evaluation

```bash
python src/evaluate_models.py
```

### Step 9: Explainability

```bash
python src/gradcam.py
```

### Step 10: Image Prediction

View the available prediction arguments:

```bash
python src/predict.py --help
```

### Step 11: External Evaluation

The external evaluation uses prediction records generated for original and cropped images.

```bash
python src/evaluate_external.py
```

External source images and image-containing prediction visualizations are excluded from the repository pending source and redistribution permission verification.

## 19. Research Contributions

The main contributions of this project include:

- A comparative study of a lightweight Custom CNN and a pretrained MobileNetV2 model.
- Dataset cleaning and near-duplicate investigation to reduce potential data leakage.
- Class imbalance handling using class weights.
- Comparison of predictive performance and computational efficiency.
- Grad-CAM-based qualitative model interpretation.
- Preliminary external image generalization analysis.
- Investigation of original versus cropped image performance.
- Analysis of prediction confidence and high-confidence classification errors.

## 20. Limitations

- PlantVillage images may not represent the full variability of agricultural field conditions.
- The dataset contains imbalanced classification categories.
- Near-duplicate screening cannot guarantee the elimination of all potential visual similarities.
- The external evaluation contains only six unique images.
- External expected labels require verification against original image sources.
- Prediction confidence is not necessarily a calibrated estimate of correctness.
- Grad-CAM provides qualitative rather than definitive biological explanations.
- The system has not been validated for production-level agricultural diagnosis.

## 21. Future Work

Future improvements may include:

- Collecting a larger, independently verified external image dataset.
- Training with images captured under diverse agricultural conditions.
- Investigating automated leaf segmentation and background removal.
- Applying domain adaptation techniques.
- Performing formal model confidence calibration.
- Investigating additional pretrained architectures.
- Developing a lightweight mobile application for plant disease screening.
- Conducting further validation with agricultural experts.

## 22. Conclusion

This project demonstrates the application of deep learning to plant disease classification through a comparative evaluation of a Custom CNN and MobileNetV2.

MobileNetV2 achieved a test accuracy of 90.48%, outperforming the Custom CNN, which achieved 75.49%. The Custom CNN demonstrated advantages in model size and computational efficiency.

The preliminary external image evaluation revealed important generalization limitations, while the confidence analysis demonstrated that models can produce highly confident incorrect predictions.

These findings emphasize the importance of evaluating deep learning systems beyond conventional test accuracy, including dataset quality, explainability, computational efficiency, and performance on unfamiliar images.

## 23. References and Acknowledgments

1. PlantVillage Dataset. [Kaggle Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease).
2. Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science.
3. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L. C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR.
4. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV.
5. [TensorFlow Documentation](https://www.tensorflow.org/).
6. [Keras Documentation](https://keras.io/).

This project was developed for CS 5720 – Neural Networks and Deep Learning at the University of Central Missouri for academic and research purposes.

# Image visualizations pending redistribution permission review
results/gradcam/*.png
results/similar_images/*.png