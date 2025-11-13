# 🧠 PyTorch Credit Card Fraud Detection

A deep learning project using **PyTorch** to detect fraudulent credit card transactions on the real-world **Kaggle Credit Card Fraud Dataset**.  
This model demonstrates end-to-end machine learning from data preprocessing and visualization to model training, evaluation, and prediction on real transaction samples.

---

## 📊 Dataset

**Source:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)  
- Total records: 284,807  
- Fraudulent transactions: 492 (~0.17%)  
- Each record includes 28 PCA-transformed features (`V1–V28`), `Amount`, and `Class` (0 = normal, 1 = fraud).

---

## ⚙️ Project Structure

The notebook follows a structured machine learning pipeline:

| Step | Description |
|------|--------------|
| **1. Load Dataset** | Load and explore the real Kaggle dataset. |
| **2. Data Visualization** | Explore distributions by class, amount, and time, and visualize feature correlations. |
| **3. Data Preparation** | Create a balanced subset (492 fraud + 984 normal), scale features, and split data into training and test sets. |
| **4. Build Model** | Implement a multi-layer feedforward neural network in PyTorch. |
| **5. Train Model** | Train using Binary Cross Entropy loss and Adam optimizer for 20 epochs. |
| **6. Evaluate Model** | Assess accuracy, ROC-AUC, confusion matrix, and classification metrics. |
| **7. Test with Real Transactions** | Predict and compare model results on real samples from the dataset. |
| **8. Save Model** | Save the trained model and define a reusable prediction function. |

---

## 🧩 Model Architecture

**FraudDetector Neural Network**
```
Input Layer: 29 features (V1–V28 + Amount)
Hidden Layer 1: 64 neurons + ReLU + Dropout(0.3)
Hidden Layer 2: 32 neurons + ReLU + Dropout(0.3)
Hidden Layer 3: 16 neurons + ReLU + Dropout(0.2)
Output Layer: 1 neuron + Sigmoid (fraud probability)
```

**Loss Function:** Binary Cross Entropy  
**Optimizer:** Adam (learning rate = 0.001)  
**Total Parameters:** 4,545  

---

## 📈 Results

| Metric | Score |
|--------|--------|
| **Accuracy** | 95.27% |
| **ROC-AUC** | 0.9783 |
| **Precision (Fraud)** | 0.9775 |
| **Recall (Fraud)** | 0.8788 |
| **F1-Score (Fraud)** | 0.9255 |

**Highlights:**
- Balanced dataset created with a 2:1 ratio of normal to fraud transactions.  
- Model generalizes well on unseen data, maintaining high precision and recall.

---

## 🔍 Visualizations
- Class distribution (highly imbalanced original dataset).  
- Amount distribution comparison between fraud and normal transactions.  
- Time-of-day transaction patterns.  
- Feature correlations with fraud likelihood.  
- Confusion matrix and ROC curve for final model performance.

---

## 💾 Saved Model
The trained model is stored as `fraud_detector_model.pth`, including:
- Model state dictionary  
- Optimizer state  
- Scaler object  
- Feature column list  

**Example Prediction Function:**
```python
is_fraud, prob, conf = predict_fraud(transaction)
print(f"Prediction: {'FRAUD' if is_fraud else 'NORMAL'} ({conf*100:.2f}% confidence)")
```

---

## 🧠 Key Learnings
- Handling **imbalanced datasets** using undersampling.  
- Standardizing numeric features for stable training.  
- Building and training **neural networks** with PyTorch.  
- Evaluating models using **ROC-AUC** and confusion matrices.  
- Creating a **reusable fraud prediction pipeline** for deployment.

---

## 🛠️ Technologies Used
- **Python 3.10+**  
- **PyTorch** for neural network modeling  
- **Pandas, NumPy, Matplotlib, Seaborn** for analysis and visualization  
- **Scikit-learn** for data preprocessing and evaluation  

---

## 📦 How to Run

1. Clone the repository  
   ```bash
   git clone https://github.com/<your-username>/pytorch-creditcard-fraud-detection.git
   cd pytorch-creditcard-fraud-detection
   ```

2. Install dependencies  
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset from Kaggle and place `creditcard.csv` in the project folder.

4. Run the notebook  
   ```bash
   jupyter notebook "Pytorch Credit Card Fraud Detection.ipynb"
   ```

---

## ✨ Future Improvements
- Implement **SMOTE (Synthetic Minority Oversampling)** for data balancing.  
- Use **XGBoost** or **Random Forest** for comparison.  
- Deploy as an **API or web app** using Flask or FastAPI.  
- Integrate with **CrewAI agents** for automated fraud investigation reports.

---
