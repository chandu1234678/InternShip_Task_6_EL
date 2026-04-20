"""
Task 6: K-Nearest Neighbors (KNN) Classification
AI & ML Internship - National Level Quality

Comprehensive KNN implementation with K optimization, distance metrics,
and decision boundary visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class KNNAnalysis:
    """Comprehensive KNN Classification Analysis"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.best_k = 5
        
    def load_data(self):
        """Load Iris dataset"""
        print(" Loading Iris Dataset...")
        
        iris = load_iris()
        self.df = pd.DataFrame(iris.data, columns=iris.feature_names)
        self.df['target'] = iris.target
        self.target_names = iris.target_names
        self.feature_names = iris.feature_names
        
        print(f" Dataset loaded!")
        print(f"   Shape: {self.df.shape}")
        print(f"   Classes: {list(self.target_names)}")
        print(f"   Features: {list(self.feature_names)}")
        
        return self.df
    
    def explore_data(self):
        """EDA"""
        print("\n" + "="*60)
        print(" EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        print("\n1. Class Distribution:")
        for i, name in enumerate(self.target_names):
            count = (self.df['target'] == i).sum()
            print(f"   {name}: {count}")
        
        print("\n2. Feature Statistics:")
        print(self.df.describe())
        
        self._plot_eda()
        
    def _plot_eda(self):
        """EDA plots"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Class distribution
        class_counts = self.df['target'].value_counts().sort_index()
        axes[0, 0].bar(self.target_names, class_counts.values, 
                       color=['#e74c3c', '#3498db', '#2ecc71'], alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Class Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Count')
        
        # Pairplot for 2 features
        for i, target in enumerate([0, 1, 2]):
            data = self.df[self.df['target']==target]
            axes[0, 1].scatter(data[self.feature_names[0]], data[self.feature_names[1]], 
                              label=self.target_names[target], alpha=0.6, s=50)
        axes[0, 1].set_xlabel(self.feature_names[0])
        axes[0, 1].set_ylabel(self.feature_names[1])
        axes[0, 1].set_title('Feature Scatter Plot', fontsize=14, fontweight='bold')
        axes[0, 1].legend()
        
        # Correlation heatmap
        corr = self.df.corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1, 0])
        axes[1, 0].set_title('Correlation Heatmap', fontsize=14, fontweight='bold')
        
        # Box plot
        self.df.boxplot(column=self.feature_names[0], by='target', ax=axes[1, 1])
        axes[1, 1].set_title(f'{self.feature_names[0]} by Class', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Class')
        
        plt.tight_layout()
        plt.savefig('eda_analysis.png', dpi=300, bbox_inches='tight')
        print("\n EDA plots saved")
        plt.close()
    
    def prepare_data(self):
        """Prepare and normalize data"""
        print("\n" + "="*60)
        print(" DATA PREPARATION & NORMALIZATION")
        print("="*60)
        
        X = self.df.drop('target', axis=1)
        y = self.df['target']
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Normalize (CRITICAL for KNN!)
        self.X_train = self.scaler.fit_transform(X_train)
        self.X_test = self.scaler.transform(X_test)
        self.y_train = y_train
        self.y_test = y_test
        
        print(f"\n Data prepared:")
        print(f"   Training: {len(self.X_train)} samples")
        print(f"   Testing: {len(self.X_test)} samples")
        print(f"     Normalization applied (essential for KNN!)")
        
    def find_optimal_k(self):
        """Find optimal K value"""
        print("\n" + "="*60)
        print(" FINDING OPTIMAL K")
        print("="*60)
        
        k_values = range(1, 31)
        train_scores = []
        test_scores = []
        
        for k in k_values:
            knn = KNeighborsClassifier(n_neighbors=k)
            knn.fit(self.X_train, self.y_train)
            train_scores.append(knn.score(self.X_train, self.y_train))
            test_scores.append(knn.score(self.X_test, self.y_test))
        
        self.best_k = k_values[np.argmax(test_scores)]
        print(f"\n Optimal K: {self.best_k}")
        print(f"   Best Test Accuracy: {max(test_scores):.4f}")
        
        # Plot
        plt.figure(figsize=(12, 6))
        plt.plot(k_values, train_scores, 'o-', label='Training Accuracy', linewidth=2)
        plt.plot(k_values, test_scores, 's-', label='Testing Accuracy', linewidth=2)
        plt.axvline(x=self.best_k, color='r', linestyle='--', 
                   label=f'Optimal K = {self.best_k}')
        plt.xlabel('K (Number of Neighbors)', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('KNN: K Value vs Accuracy', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('k_optimization.png', dpi=300, bbox_inches='tight')
        print(" K optimization plot saved")
        plt.close()
        
    def train_model(self):
        """Train KNN model"""
        print("\n" + "="*60)
        print(" MODEL TRAINING")
        print("="*60)
        
        self.model = KNeighborsClassifier(n_neighbors=self.best_k)
        self.model.fit(self.X_train, self.y_train)
        
        print(f"\n KNN Model trained!")
        print(f"   K: {self.best_k}")
        print(f"   Distance Metric: Euclidean")
        print(f"   Algorithm: Auto")
        
    def evaluate_model(self):
        """Evaluate model"""
        print("\n" + "="*60)
        print(" MODEL EVALUATION")
        print("="*60)
        
        y_pred = self.model.predict(self.X_test)
        
        print(f"\n Test Set Performance:")
        print(f"   Accuracy:  {accuracy_score(self.y_test, y_pred):.4f}")
        print(f"   Precision: {precision_score(self.y_test, y_pred, average='weighted'):.4f}")
        print(f"   Recall:    {recall_score(self.y_test, y_pred, average='weighted'):.4f}")
        print(f"   F1-Score:  {f1_score(self.y_test, y_pred, average='weighted'):.4f}")
        
        print("\n Classification Report:")
        print(classification_report(self.y_test, y_pred, target_names=self.target_names))
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, self.X_train, self.y_train, cv=5)
        print(f"\n Cross-Validation Scores: {cv_scores}")
        print(f"   Mean: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        self.y_pred = y_pred
        
    def plot_confusion_matrix(self):
        """Plot confusion matrix"""
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.target_names,
                    yticklabels=self.target_names)
        plt.title('KNN: Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("\n Confusion matrix saved")
        plt.close()
        
    def visualize_decision_boundary(self):
        """Visualize decision boundaries (2D)"""
        print("\n Creating Decision Boundary Visualization...")
        
        # Use first 2 features for visualization
        X_train_2d = self.X_train[:, :2]
        X_test_2d = self.X_test[:, :2]
        
        knn_2d = KNeighborsClassifier(n_neighbors=self.best_k)
        knn_2d.fit(X_train_2d, self.y_train)
        
        # Create mesh
        h = 0.02
        x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
        y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        plt.figure(figsize=(12, 8))
        plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
        
        # Plot training points
        for i, target in enumerate([0, 1, 2]):
            idx = self.y_train == target
            plt.scatter(X_train_2d[idx, 0], X_train_2d[idx, 1], 
                       label=f'{self.target_names[target]} (train)',
                       alpha=0.6, s=50, edgecolors='black')
        
        # Plot test points
        for i, target in enumerate([0, 1, 2]):
            idx = self.y_test == target
            plt.scatter(X_test_2d[idx, 0], X_test_2d[idx, 1], 
                       label=f'{self.target_names[target]} (test)',
                       alpha=0.8, s=100, marker='*', edgecolors='black')
        
        plt.xlabel(f'{self.feature_names[0]} (normalized)', fontsize=12)
        plt.ylabel(f'{self.feature_names[1]} (normalized)', fontsize=12)
        plt.title(f'KNN Decision Boundaries (K={self.best_k})', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=9)
        plt.tight_layout()
        plt.savefig('decision_boundary.png', dpi=300, bbox_inches='tight')
        print(" Decision boundary plot saved")
        plt.close()
        
    def run_complete_analysis(self):
        """Run complete analysis"""
        print("\n" + "="*70)
        print(" KNN CLASSIFICATION - COMPLETE ANALYSIS")
        print("="*70)
        
        self.load_data()
        self.explore_data()
        self.prepare_data()
        self.find_optimal_k()
        self.train_model()
        self.evaluate_model()
        self.plot_confusion_matrix()
        self.visualize_decision_boundary()
        
        print("\n" + "="*70)
        print(" ANALYSIS COMPLETED!")
        print("="*70)
        print("\n Files:")
        print("   1. eda_analysis.png")
        print("   2. k_optimization.png")
        print("   3. confusion_matrix.png")
        print("   4. decision_boundary.png")


if __name__ == "__main__":
    analyzer = KNNAnalysis()
    analyzer.run_complete_analysis()
    
    print("\n" + "="*70)
    print(" INTERVIEW QUESTIONS")
    print("="*70)
    print("""
1. How KNN works:
   - Instance-based learning
   - Finds K nearest neighbors
   - Majority vote for classification
   - No training phase (lazy learning)

2. Choosing K:
   - Small K: Sensitive to noise
   - Large K: Smoother boundaries
   - Use cross-validation
   - Typically odd number

3. Normalization importance:
   - KNN uses distance metrics
   - Features with larger scales dominate
   - Normalization ensures equal weight
   - Critical for accuracy!

4. Time Complexity:
   - Training: O(1) - no training!
   - Prediction: O(n*d) - n samples, d features
   - Slow for large datasets
   - Use KD-trees for optimization

5. Pros/Cons:
   Pros: Simple, no training, multi-class
   Cons: Slow prediction, memory intensive, sensitive to noise

6. Noise Sensitivity:
   - Yes, very sensitive
   - Outliers affect predictions
   - Use larger K to reduce impact

7. Multi-class:
   - Naturally handles multi-class
   - Majority vote among K neighbors
   - No modification needed

8. Distance Metrics:
   - Euclidean (default)
   - Manhattan
   - Minkowski
   - Cosine similarity
   - Choice affects performance
    """)

