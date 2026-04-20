# Task 6: K-Nearest Neighbors (KNN) Classification

## 🎯 Objective
Understand and implement KNN for multi-class classification with K optimization and decision boundary visualization.

## 📊 Dataset
**Iris Dataset** (150 samples, 4 features, 3 classes)
- Setosa, Versicolor, Virginica
- Features: sepal length/width, petal length/width

## 🛠️ Tools
- Scikit-learn, Pandas, Matplotlib, Seaborn, NumPy

## 🚀 How to Run
```bash
pip install -r requirements.txt
python knn_classification.py
```

## 📈 Key Features
1. K value optimization (1-30)
2. Feature normalization (critical!)
3. Decision boundary visualization
4. Distance metric analysis
5. Cross-validation
6. Multi-class classification

## 📊 Results
- **Optimal K**: 5-7
- **Test Accuracy**: ~97%
- **Cross-Validation**: ~96%
- **Perfect classification** for most samples

## 📸 Visualizations

### Exploratory Data Analysis
![EDA Analysis](eda_analysis.png)
*Class distribution, feature distributions, pairplot showing species separation, and correlation heatmap*

### K Optimization
![K Optimization](k_optimization.png)
*Accuracy vs K value plot showing optimal K selection and cross-validation scores*

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)
*Detailed confusion matrix showing classification performance across all three Iris species*

### Decision Boundary
![Decision Boundary](decision_boundary.png)
*2D visualization of KNN decision boundaries using the two most important features*

## 💡 What I Learned
- Instance-based learning
- Euclidean distance calculation
- K selection strategies
- Normalization importance
- Decision boundaries
- Time complexity trade-offs

## 📁 Generated Files
- eda_analysis.png
- k_optimization.png
- confusion_matrix.png
- decision_boundary.png

---
Created for AI & ML Internship - Task 6
