from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
from math import log2
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import pandas as pd
from ctgan import CTGAN
import numpy as np

# STEP 0: Synthetic Data Generation 
# Read the original dataset (categorical healthcare recruitment data)
data = pd.read_csv("healthcare_recruitment_dataset.csv")

# Define categorical columns to be modeled
categorical_columns = [
    'ExperienceLevel', 'EducationDegree', 'CertificationStatus',
    'Specialization', 'WorkSchedule', 'LocationType',
    'RecruitmentSuccess'
]

# Train CTGAN (synthetic data generator)
ctgan = CTGAN(epochs=300)
ctgan.fit(data, categorical_columns)

# Generate 20 synthetic rows for testing
synthetic_data = ctgan.sample(20)
synthetic_data.to_csv("synthetic_healthcare_recruitment.csv", index=False)
print(" Synthetic dataset saved as 'synthetic_healthcare_recruitment.csv'\n")


print(" Synthetic Healthcare Recruitment Dataset (20 rows):\n")
print(synthetic_data.to_string(index=True))

# Utility Functions for ID3 & C4.5 
# Entropy calculation for classification
def entropy(data, target):
    values = data[target].value_counts(normalize=True)
    return -sum(values * np.log2(values))

# Information gain (used in ID3)
def info_gain(data, feature, target):
    total_entropy = entropy(data, target)
    values = data[feature].value_counts(normalize=True)
    weighted_entropy = sum(
        values[val] * entropy(data[data[feature] == val], target)
        for val in values.index
    )
    return total_entropy - weighted_entropy

# STEP 1: Load the cleaned dataset 
df = pd.read_csv("healthcare_recruitment_dataset.csv")   # Use the clean binary dataset

# Features and target
X = df.drop("RecruitmentSuccess", axis=1)
y = df["RecruitmentSuccess"]

# Encode categorical variables
label_encoders = {}
for col in X.columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Encode target
le_target = LabelEncoder()
y_enc = le_target.fit_transform(y)

# STEP 2: ID3(Using algorithm)
class TreeNode:
    def __init__(self, feature=None, children=None, label=None):
        self.feature = feature
        self.children = children or {}
        self.label = label

# Recursive function to build ID3 tree
def id3_tree(data, labels, features):
    labels = pd.Series(labels, name="target")  # FIX: add name for join()

    # Base case 1: all labels are same → return leaf node
    if len(set(labels)) == 1:
        return TreeNode(label=labels.iloc[0])
    
    # Base case 2: no features left → return majority class
    if not features:
        return TreeNode(label=labels.value_counts().idxmax())

    # Select feature with max information gain
    best_gain, best_feat = -1, None

    # Create internal node
    for feat in features:
        gain = info_gain(data.join(labels), feat, "target")
        if gain > best_gain:
            best_gain, best_feat = gain, feat

    # Recursively split for each feature value
    node = TreeNode(feature=best_feat)
    for val in data[best_feat].unique():
        sub_data = data[data[best_feat] == val].drop(columns=[best_feat])
        sub_labels = labels[data[best_feat] == val].tolist()
        node.children[val] = id3_tree(sub_data, sub_labels, [f for f in features if f != best_feat])
    return node

#STEP 3: From-Scratch C4.5(Using algorithm)
# Split info for Gain Ratio
def split_info(data, feature):
    values = data[feature].value_counts(normalize=True)
    return -sum(values * np.log2(values))

# Gain Ratio (extension of ID3)
def gain_ratio(data, feature, target):
    ig = info_gain(data, feature, target)
    si = split_info(data, feature)
    return ig/si if si != 0 else 0


# Recursive function for C4.5
def c45_tree(data, labels, features):
    labels = pd.Series(labels, name="target")  # FIX

    if len(set(labels)) == 1:
        return TreeNode(label=labels.iloc[0])
    if not features:
        return TreeNode(label=labels.value_counts().idxmax())

    best_ratio, best_feat = -1, None
    for feat in features:
        ratio = gain_ratio(data.join(labels), feat, "target")
        if ratio > best_ratio:
            best_ratio, best_feat = ratio, feat

    node = TreeNode(feature=best_feat)
    for val in data[best_feat].unique():
        sub_data = data[data[best_feat] == val].drop(columns=[best_feat])
        sub_labels = labels[data[best_feat] == val].tolist()
        node.children[val] = c45_tree(sub_data, sub_labels, [f for f in features if f != best_feat])
    return node

# STEP 4: CART using sklearn 
cart_model = DecisionTreeClassifier(criterion="gini", random_state=42)
cart_model.fit(X, y_enc)

# STEP 5: Visualize Trees 
# Use sklearn versions for diagrams with enhanced styling
id3_model = DecisionTreeClassifier(criterion="entropy", random_state=42, max_depth=5)
id3_model.fit(X, y_enc)

# Enhanced ID3 Tree Visualization
plt.figure(figsize=(20,12))
plot_tree(id3_model, 
          feature_names=X.columns, 
          class_names=le_target.classes_, 
          filled=True,
          rounded=True,
          fontsize=10,
          node_ids=True,
          proportion=True)
plt.title("ID3 Decision Tree (Information Gain)", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("ID3_DecisionTree.png", dpi=300, bbox_inches='tight')
plt.show()

c45_model = DecisionTreeClassifier(criterion="entropy", splitter="best", random_state=42, max_depth=5)
c45_model.fit(X, y_enc)

# Enhanced C4.5 Tree Visualization
plt.figure(figsize=(20,12))
plot_tree(c45_model, 
          feature_names=X.columns, 
          class_names=le_target.classes_, 
          filled=True,
          rounded=True,
          fontsize=10,
          node_ids=True,
          proportion=True)
plt.title("C4.5 Decision Tree (Gain Ratio Approx)", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("C45_DecisionTree.png", dpi=300, bbox_inches='tight')
plt.show()

# Enhanced CART Tree Visualization
cart_model = DecisionTreeClassifier(criterion="gini", random_state=42, max_depth=5)
cart_model.fit(X, y_enc)

plt.figure(figsize=(20,12))
plot_tree(cart_model, 
          feature_names=X.columns, 
          class_names=le_target.classes_, 
          filled=True,
          rounded=True,
          fontsize=10,
          node_ids=True,
          proportion=True)
plt.title("CART Decision Tree (Gini Index)", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("CART_DecisionTree.png", dpi=300, bbox_inches='tight')
plt.show()

# Create a custom tree visualization function
def visualize_decision_tree_custom(model, feature_names, class_names, title, filename):
    """Create a custom tree visualization with better formatting."""
    
    plt.figure(figsize=(24,16))
    
    # Get tree structure
    tree = model.tree_
    n_nodes = tree.node_count
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    values = tree.value
    
    # Create a more readable tree
    def plot_node(node_id, x, y, dx, dy):
        if children_left[node_id] == children_right[node_id]:  # Leaf node
            # Get class distribution
            class_counts = values[node_id][0]
            total = sum(class_counts)
            class_probs = [count/total for count in class_counts]
            predicted_class = class_names[np.argmax(class_counts)]
            
            # Color based on majority class
            if predicted_class == 'Yes':
                color = 'lightgreen'
            else:
                color = 'lightcoral'
            
            # Draw leaf node
            circle = plt.Circle((x, y), 0.3, color=color, ec='black', linewidth=2)
            plt.gca().add_patch(circle)
            
            # Add text
            plt.text(x, y, f'Leaf {node_id}\\n{predicted_class}\\n{total} samples', 
                    ha='center', va='center', fontsize=8, fontweight='bold')
            
        else:  # Internal node
            # Draw decision node
            circle = plt.Circle((x, y), 0.4, color='lightblue', ec='black', linewidth=2)
            plt.gca().add_patch(circle)
            
            # Add feature and threshold
            feature_name = feature_names[feature[node_id]]
            thresh = threshold[node_id]
            plt.text(x, y, f'Node {node_id}\\n{feature_name}\\n≤ {thresh:.1f}', 
                    ha='center', va='center', fontsize=8, fontweight='bold')
            
            # Recursively plot children
            if children_left[node_id] != -1:
                # Left child
                new_x = x - dx
                new_y = y - dy
                plt.plot([x, new_x], [y, new_y], 'k-', linewidth=2)
                plt.text((x + new_x)/2, (y + new_y)/2, 'Yes', 
                        ha='center', va='center', fontsize=7, 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
                plot_node(children_left[node_id], new_x, new_y, dx/1.5, dy)
            
            if children_right[node_id] != -1:
                # Right child
                new_x = x + dx
                new_y = y - dy
                plt.plot([x, new_x], [y, new_y], 'k-', linewidth=2)
                plt.text((x + new_x)/2, (y + new_y)/2, 'No', 
                        ha='center', va='center', fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
                plot_node(children_right[node_id], new_x, new_y, dx/1.5, dy)
    
    # Start plotting from root
    plot_node(0, 0, 0, 4, 2)
    
    plt.xlim(-6, 6)
    plt.ylim(-8, 2)
    plt.axis('off')
    plt.title(title, fontsize=18, fontweight='bold', pad=20)
    
    # Add legend
    legend_elements = [
        plt.Circle((0, 0), 0.1, color='lightblue', ec='black', label='Decision Node'),
        plt.Circle((0, 0), 0.1, color='lightgreen', ec='black', label='Leaf (Yes)'),
        plt.Circle((0, 0), 0.1, color='lightcoral', ec='black', label='Leaf (No)')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

# Create custom tree visualizations
print("\nCreating custom tree visualizations...")
visualize_decision_tree_custom(id3_model, X.columns, le_target.classes_, 
                              "ID3 Decision Tree - Custom Visualization", 
                              "ID3_Custom_Tree.png")

visualize_decision_tree_custom(c45_model, X.columns, le_target.classes_, 
                              "C4.5 Decision Tree - Custom Visualization", 
                              "C45_Custom_Tree.png")

visualize_decision_tree_custom(cart_model, X.columns, le_target.classes_, 
                              "CART Decision Tree - Custom Visualization", 
                              "CART_Custom_Tree.png")

# STEP 6: Evaluate Accuracy
X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

models = {"ID3": id3_model, "C4.5-like": c45_model, "CART": cart_model}

# Evaluate accuracy of each model
accuracy_results = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracy_results[name] = acc
    print(f"{name} Accuracy: {acc*100:.2f}%")

#  STEP 7: Accuracy Bar Graph 
plt.figure(figsize=(8,5))
bars = plt.bar(accuracy_results.keys(), [v*100 for v in accuracy_results.values()],
               color=['skyblue','lightgreen','salmon'], width=0.6)

plt.title("Decision Tree Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)

# Show percentage above each bar
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height+2, f"{height:.2f}%",
             ha='center', va='bottom', fontsize=10)

plt.savefig("DecisionTree_Accuracy_Comparison.png")
plt.show()

# STEP 10: User Input Prediction 
print("\nEnter details to predict Recruitment Success:")

# Collect user input for features
experience = input("Experience Level (Entry/Mid/Senior): ").capitalize()
education = input("Education Degree (Bachelor/Master/PhD): ").capitalize()
certification = input("Certification Status (None/Basic/Advanced): ").capitalize()
specialization = input("Specialization (General/Specialized): ").capitalize()
schedule = input("Work Schedule (Full-time/Part-time/Flexible): ").capitalize()
location = input("Location Type (Urban/Suburban/Rural): ").capitalize()

# Encode user input to numeric using trained label encoders
user_sample = pd.DataFrame([{
    'ExperienceLevel': label_encoders['ExperienceLevel'].transform([experience])[0],
    'EducationDegree': label_encoders['EducationDegree'].transform([education])[0],
    'CertificationStatus': label_encoders['CertificationStatus'].transform([certification])[0],
    'Specialization': label_encoders['Specialization'].transform([specialization])[0],
    'WorkSchedule': label_encoders['WorkSchedule'].transform([schedule])[0],
    'LocationType': label_encoders['LocationType'].transform([location])[0]
}])

# Predict with all three models
id3_pred = le_target.inverse_transform(id3_model.predict(user_sample))[0]
c45_pred = le_target.inverse_transform(c45_model.predict(user_sample))[0]
cart_pred = le_target.inverse_transform(cart_model.predict(user_sample))[0]

# Display predictions
print("\nPredicted Recruitment Success:")
print(f"ID3 suggests: {id3_pred}")
print(f"C4.5-like suggests: {c45_pred}")
print(f"CART suggests: {cart_pred}")

# Print final accuracies (from Step 6)
print(f"ID3 Accuracy: {accuracy_results['ID3']*100:.2f}%")
print(f"C4.5-like Accuracy: {accuracy_results['C4.5-like']*100:.2f}%")
print(f"CART Accuracy: {accuracy_results['CART']*100:.2f}%")
