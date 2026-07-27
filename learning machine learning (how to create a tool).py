# Step 1: Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score)
from sklearn.metrics import (f1_score, classification_report, confusion_matrix, roc_curve, precision_recall_curve)
import matplotlib.ticker as ticker

# Step 2: Load dataset
df = pd.read_csv(r"C:\Users\LENOVO\OneDrive\Desktop\cancer patient data sets.csv")

print("\n--- Dataset Info ---")
print(df.info())

# Show all columns when printing a DataFrame
pd.set_option("display.max_columns", None)

# Prevent line wrapping so the DataFrame prints in one line
pd.set_option("display.width", None)

print("\n--- First 5 rows of Dataset ---")
print(df.head())

print("\n--- Summary Statistics (features on left) ---")
print(df.describe().T.round(2))

print("\n--- Class Distribution ---")
print(df.duplicated().sum())

print(df['Level'].value_counts())

# Step 3: Clean dataset
df.rename(columns=str.lower, inplace=True)
df.rename(columns={col: col.replace(" ", "_") for col in df.columns}, inplace=True)
df = df.drop(columns=['index','patient_id'], errors='ignore')

# Step 4: Encode target labels
label_encoder = LabelEncoder()
df["level"] = label_encoder.fit_transform(df["level"])  # Low=0, Medium=1, High=2
# Step 5: Split into features and labels
X = df.drop(columns="level").values
y = df["level"].values

print("\n--- First 5 rows of Dataset after cleaning ---")
print(df.head())

# Step 6: Feature importance (ExtraTrees)
et = ExtraTreesClassifier(random_state=42).fit(X, y)

# Create a pandas Series for feature importance
feat_importances = pd.Series(et.feature_importances_, index=df.drop(columns="level").columns)

# Plot ExtraTrees Feature Importance
plt.figure(figsize=(10,6))
feat_importances.sort_values().plot.barh(color="orange")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Feature Importance using ExtraTreesClassifier")
plt.show()

# RandomForest Feature Importance
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
rf_importances = pd.Series(rf.feature_importances_, index=df.drop(columns="level").columns)

plt.figure(figsize=(10,6))
rf_importances.sort_values().plot.barh(color="forestgreen")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.title("Feature Importance using RandomForestClassifier")
plt.show()

# Step 6d: Combined Medical Feature Importance (ExtraTrees + RandomForest)

# Train both models
et = ExtraTreesClassifier(random_state=42).fit(X, y)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)

# Get importance scores
et_importances = pd.Series(et.feature_importances_, index=df.drop(columns="level").columns)
rf_importances = pd.Series(rf.feature_importances_, index=df.drop(columns="level").columns)

# Average the two importance scores
combined_importances = (et_importances + rf_importances) / 2

# Filter only medically validated features
medical_features = [
    "smoking","air_pollution","genetic_risk","coughing_of_blood",
    "wheezing","chest_pain","shortness_of_breath","chronic_lung_disease",
    "passive_smoker","fatigue","obesity","alcohol_use"
]
medical_importances = combined_importances[combined_importances.index.isin(medical_features)]

# Plot combined medical feature importance
plt.figure(figsize=(10,6))
medical_importances.sort_values().plot.barh(color="steelblue")
plt.xlabel("Average Importance Score (ExtraTrees + RandomForest)")
plt.ylabel("Medical Feature")
plt.title("Combined Medical Feature Importance (ExtraTrees + RandomForest)")
plt.show()

# Update X and y to only use medical features
selected_features = list(medical_importances.index)
X = df[selected_features].values
y = df["level"].values


# Step 7: Stratified 60/20/20 split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.40, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

# Step 8: Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
X_test  = scaler.transform(X_test)

# Step 9: Hyperparameter tuning for KNN
best_score, best_params = 0, None
results = []
for n in range(1, 21):
    for w in ["uniform", "distance"]:
        for p in [1, 2]:
            knn = KNeighborsClassifier(n_neighbors=n, weights=w, p=p)
            knn.fit(X_train, y_train)
            score = knn.score(X_val, y_val)
            results.append((n, w, p, score))
            if score > best_score:
                best_score = score
                best_params = (n, w, p)

results_df = pd.DataFrame(results, columns=["k","weights","p","accuracy"])
print("Best validation score:", best_score)
print("Best parameters:", best_params)

# Step 9c: Comparative Survey of AI Approaches
gus_knn = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(X_train, y_train)
gus_rf  = RandomForestClassifier(random_state=40).fit(X_train, y_train)
gus_svm = SVC(random_state=40).fit(X_train, y_train)
gus_nb  = GaussianNB().fit(X_train, y_train)

my_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
rf      = RandomForestClassifier(random_state=42).fit(X_train, y_train)
et      = ExtraTreesClassifier(random_state=42).fit(X_train, y_train)

comparison = pd.DataFrame({
    "Algorithm": ["Gus KNN","Gus RF","Gus SVM","Gus NB","My KNN (untuned)","My RF","My ET"],
    "Accuracy": [
        gus_knn.score(X_test,y_test), gus_rf.score(X_test,y_test),
        gus_svm.score(X_test,y_test), gus_nb.score(X_test,y_test),
        my_knn.score(X_test,y_test), rf.score(X_test,y_test), et.score(X_test,y_test)
    ],
    "Interpretability": ["Medium","Low","Hard","Easy","Medium","Low","Low"],
    "Scalability": ["Low","High","Slow","Fast","Low","High","High"],
    "Uncertainty Handling": ["Weak","Strong","Good","Weak","Weak","Strong","Strong"]
})
print("\n--- Comparative Survey of AI Approaches ---")
print(comparison)

# Step 10: Train final tuned KNN
best_knn = KNeighborsClassifier(n_neighbors=best_params[0], weights=best_params[1], p=best_params[2])
best_knn.fit(np.vstack((X_train,X_val)), np.hstack((y_train,y_val)))

# Step 11: Evaluate tuned KNN
y_pred = best_knn.predict(X_test)
print("Final Test Accuracy:", accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

results_table = pd.DataFrame({
    "Accuracy": [accuracy_score(y_test,y_pred)],
    "Precision (macro)": [precision_score(y_test,y_pred,average="macro")],
    "Recall (macro)": [recall_score(y_test,y_pred,average="macro")],
    "F1-score (macro)": [f1_score(y_test,y_pred,average="macro")]
}, index=["Tuned KNN"])
print("\n--- Results Table ---")
print(results_table.round(3))

# Step 12: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Low","Medium","High"],
            yticklabels=["Low","Medium","High"])
plt.title("Confusion Matrix - Tuned KNN")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# Step 13: ROC Curve
y_prob = best_knn.predict_proba(X_test)
plt.figure(figsize=(6,6))
for i in range(len(np.unique(y))):
    if np.sum(y_test == i) == 0:   # skip missing classes
        continue
    fpr, tpr, _ = roc_curve(y_test == i, y_prob[:, i])
    plt.plot(fpr, tpr, label=f"Class {i}")
plt.plot([0,1],[0,1],'k--')
plt.title("ROC Curve - Tuned KNN")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Step 14: Precision-Recall Curve
plt.figure(figsize=(6,6))
for i in range(len(np.unique(y))):
    if np.sum(y_test == i) == 0:   # skip missing classes
        continue
    prec, rec, _ = precision_recall_curve(y_test == i, y_prob[:, i])
    plt.plot(rec, prec, label=f"Class {i}")
plt.title("Precision-Recall Curve - Tuned KNN")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.show()

# Step 15: Comparative Bar Chart (Literature vs Yours)
literature_models = {
    "Moon & Jetawat KNN (2024)": 0.95,
    "Shoewu KNN (2025)": 0.87,
    "Rahmani & Katouli KNN (2019)": 0.9865,
    "Xin You KNN (2024)": 0.90,
    "My Tuned KNN": accuracy_score(y_test, y_pred)
}
plt.figure(figsize=(10,6))
plt.bar(literature_models.keys(), literature_models.values(),
        color=['#6495ED','#1E90FF','#90EE90','#87CEEB','yellow'])
plt.title("Comparison of Literature Review KNN vs My Tuned KNN")
plt.ylabel("Accuracy")
plt.ylim(0.8,1.05)
plt.xticks(rotation=30, ha="right")
plt.show()


# Step 16: Decision Boundaries (2D visualization)
def plot_decision_boundaries(X, y, model, feature_names, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    cmap_light = ListedColormap(['#87CEEB','#4682B4','#1E90FF'])
    cmap_bold = ['navy','blue','deepskyblue']

    for i, (f1, f2) in enumerate(pairs):
        X2 = X[:, [f1, f2]]
        model.fit(X2, y)

        # Mesh grid
        x_min, x_max = X2[:,0].min()-1, X2[:,0].max()+1
        y_min, y_max = X2[:,1].min()-1, X2[:,1].max()+1
        xx, yy = np.meshgrid(np.arange(x_min,x_max,0.1),
                             np.arange(y_min,y_max,0.1))

        Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).astype(float).reshape(xx.shape)

        # Plot decision boundary
        axes[i].contourf(xx, yy, Z, alpha=0.3, cmap=cmap_light)
        sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=y,
                        palette=cmap_bold, edgecolor='k', ax=axes[i])

        axes[i].set_xlabel(feature_names[f1])
        axes[i].set_ylabel(feature_names[f2])
        axes[i].set_title(f"Decision Boundary ({feature_names[f1]} vs {feature_names[f2]})")

        # Force integer ticks (shows odd numbers too)
        axes[i].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        axes[i].yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout(pad=4.0)
    plt.show()

# Usage
feature_names = list(selected_features)
pairs = [
    (feature_names.index("smoking"), feature_names.index("air_pollution")),
    (feature_names.index("genetic_risk"), feature_names.index("obesity")),
    (feature_names.index("passive_smoker"), feature_names.index("wheezing")),
    (feature_names.index("chest_pain"), feature_names.index("shortness_of_breath"))
]
plot_decision_boundaries(X, y, best_knn, feature_names, pairs)


