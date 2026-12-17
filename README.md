# 🩺 NIH Chest X-ray Disease Classification with Explainable AI & RAG

An end-to-end AI-powered medical image analysis application that performs **multi-label classification of 14 thoracic diseases** from chest X-ray images using Deep Learning. The system integrates Explainable AI (Grad-CAM) to visualize regions influencing model predictions and a Retrieval-Augmented Generation (RAG) pipeline with a Large Language Model (LLM) to generate knowledge-grounded interpretations.

The application is built using PyTorch and Streamlit, with Groq Cloud powering the AI interpretation layer.

---

## 📌 Project Overview

This project aims to develop an AI-assisted chest X-ray analysis system using the **NIH ChestX-ray14 dataset**.

A ResNet18-based Convolutional Neural Network (CNN), using transfer learning, predicts the presence of multiple thoracic diseases from a single chest X-ray image.

To improve model interpretability, Grad-CAM generates visual heatmaps highlighting image regions that influence the model's predictions.

Additionally, a Retrieval-Augmented Generation (RAG) pipeline retrieves relevant disease-related information from a medical knowledge base using Sentence Transformers and FAISS. The retrieved information is provided to a Groq-hosted Qwen LLM to generate contextual explanations.

A Streamlit web application brings these components together into an interactive interface.

## 🎯 Objectives

- Develop a deep learning model for multi-label thoracic disease classification.
- Apply transfer learning using ResNet18.
- Implement Explainable AI using Grad-CAM.
- Build a RAG pipeline for retrieving relevant medical knowledge.
- Integrate an LLM to generate grounded, informative interpretations.
- Develop an interactive Streamlit application for image analysis.

## 🏥 Diseases Detected

The system predicts the following 14 thoracic disease labels:

1. Atelectasis
2. Cardiomegaly
3. Effusion
4. Infiltration
5. Mass
6. Nodule
7. Pneumonia
8. Pneumothorax
9. Consolidation
10. Edema
11. Emphysema
12. Fibrosis
13. Pleural Thickening
14. Hernia

**Note:** The model uses multi-label classification, meaning multiple disease labels can be predicted for one image. "No Finding" is represented by the absence of all 14 positive disease labels.

## 🚀 Key Features

- ✅ Multi-label Chest X-ray Classification
- ✅ ResNet18-Based Deep Learning Model
- ✅ Transfer Learning with ImageNet Pretrained Weights
- ✅ Explainable AI Using Grad-CAM
- ✅ Medical Knowledge Retrieval Using RAG
- ✅ Semantic Embeddings Using Sentence Transformers
- ✅ Vector Search Using FAISS
- ✅ Groq Cloud LLM Integration (Qwen)
- ✅ AI-Generated Knowledge-Grounded Interpretations
- ✅ Interactive Streamlit Dashboard
- ✅ Upload Custom Chest X-ray Images
- ✅ Disease Prediction Scores
- ✅ PDF Report Generation

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | ResNet18 |
| Computer Vision | Torchvision, Pillow |
| Explainable AI | Grad-CAM |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Retrieval-Augmented Generation | RAG |
| Large Language Model | Qwen via Groq Cloud |
| Web Application | Streamlit |
| Data Processing | NumPy |
| Report Generation | ReportLab |
| Development Environment | Google Colab |

## 🧠 System Architecture

The project consists of three major components:

### 1. Deep Learning-Based Disease Classification

- Load the trained ResNet18 model.
- Preprocess the uploaded chest X-ray image.
- Generate predictions for all 14 disease labels.
- Apply sigmoid activation to obtain individual label scores.
- Rank the predicted findings.

### 2. Explainable AI – Grad-CAM

- Identify the relevant convolutional layer in ResNet18.
- Generate class-specific Grad-CAM heatmaps.
- Overlay the heatmap on the original chest X-ray.
- Visualize image regions influencing the selected prediction.

### 3. Retrieval-Augmented Generation (RAG)

- Maintain a medical knowledge base containing disease-related information.
- Divide the knowledge base into text chunks.
- Generate semantic embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Store embeddings in a FAISS vector index.
- Retrieve the most relevant information for a predicted finding.
- Pass retrieved context to the Qwen LLM through Groq Cloud.
- Generate a grounded, informative interpretation.

## 📂 Project Structure

```text
NIH-ChestXray14-AI-Visual-Reading-Assistant/
│
├── app.py
│   └── Streamlit Application
│
├── resnet18_chestxray.pth
│   └── Trained ResNet18 Model Weights
│
├── disease_notes.txt
│   └── Medical Knowledge Base for RAG
│
├── NIH_Chest_X_rays.ipynb
│   └── Model Training, Evaluation, Grad-CAM and RAG
│
├── Project_Documentation.pdf
│   └── Project Documentation
│
├── requirements.txt
│   └── Python Dependencies
│
├── .gitignore
│   └── Files Excluded from Git Tracking
│
└── README.md
```

**Note:** Model weights and large datasets should be stored separately when necessary rather than committed directly to GitHub.

## 📊 Model Information

| Parameter | Description |
|---|---|
| Dataset | NIH ChestX-ray14 |
| Model | ResNet18 |
| Learning Approach | Multi-label Classification |
| Transfer Learning | ImageNet Pretrained Weights |
| Number of Output Labels | 14 |
| Loss Function | BCEWithLogitsLoss |
| Optimizer | Adam |
| Explainability | Grad-CAM |
| Evaluation | AUROC and other classification metrics |

## 🖥️ Streamlit Application

The Streamlit application provides an interactive interface for chest X-ray analysis.

Users can:

- Upload a chest X-ray image.
- Generate predictions for 14 thoracic disease labels.
- View ranked disease prediction scores.
- Visualize Grad-CAM heatmaps.
- Retrieve relevant medical knowledge.
- Generate AI-assisted interpretations.
- Download a PDF report.

## 📷 Application Preview

### Home Page
_Add Streamlit application screenshot here._

### Disease Prediction Results
_Add prediction results screenshot here._

### Grad-CAM Visualization
_Add Grad-CAM heatmap screenshot here._

### RAG-Based AI Interpretation
_Add AI-generated interpretation screenshot here._

## 📈 Project Workflow

```text
Chest X-ray Image Upload
          |
          v
Image Preprocessing
          |
          v
ResNet18 Deep Learning Model
          |
          v
Multi-label Disease Prediction
          |
          v
Prediction Scores
          |
          v
Grad-CAM Visualization
          |
          v
RAG Pipeline
          |
          v
Sentence Transformer Embeddings
          |
          v
FAISS Similarity Search
          |
          v
Relevant Medical Knowledge Retrieval
          |
          v
Groq Cloud - Qwen LLM
          |
          v
Grounded AI Interpretation
          |
          v
Streamlit Dashboard and PDF Report
```

## 🔮 Future Improvements

- Improve model performance through fine-tuning and hyperparameter optimization.
- Experiment with DenseNet121 and other CNN architectures.
- Implement model calibration and threshold optimization for multi-label predictions.
- Expand the medical knowledge base.
- Improve RAG retrieval quality and evaluation.
- Add support for DICOM medical images.
- Deploy the application on a cloud platform.
- Containerize the application using Docker.
- Explore integration with medical imaging systems.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. The model predictions and AI-generated interpretations are not medical diagnoses and should not be used as a substitute for professional medical evaluation. Model prediction scores are not clinically calibrated confidence values.

---

## 👨‍💻 Author

**NAME:** BALAKUMARAN MUTHUKUMARAN

**ex Research Intern – IIT Hyderabad**

**Project:** NIH Chest X-ray Disease Classification with Explainable AI & RAG
