#!/usr/bin/env python3
"""
Tree Visualizer for Decision Trees

This script creates beautiful and informative tree diagrams for the healthcare recruitment dataset.
It provides multiple visualization styles and detailed analysis of the decision tree structure.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

# Set style for better visualizations
plt.style.use('default')
sns.set_palette("husl")

def load_and_prepare_data():
    """Load and prepare the healthcare recruitment dataset."""
    
    # Load the dataset
    df = pd.read_csv("healthcare_recruitment_dataset.csv")
    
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
    
    return X, y_enc, label_encoders, le_target

def create_standard_tree_visualization(model, feature_names, class_names, title, filename):
    """Create a standard sklearn tree visualization with enhanced styling."""
    
    plt.figure(figsize=(24, 16))
    
    plot_tree(model, 
              feature_names=feature_names, 
              class_names=class_names, 
              filled=True,
              rounded=True,
              fontsize=12,
              node_ids=True,
              proportion=True,
              precision=2)
    
    plt.title(title, fontsize=20, fontweight='bold', pad=30)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

def create_circular_tree_visualization(model, feature_names, class_names, title, filename):
    """Create a circular tree visualization."""
    
    fig, ax = plt.subplots(1, 1, figsize=(20, 20))
    
    # Get tree structure
    tree = model.tree_
    n_nodes = tree.node_count
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    values = tree.value
    
    def plot_circular_node(node_id, angle, radius, parent_angle=None, parent_radius=None):
        if children_left[node_id] == children_right[node_id]:  # Leaf node
            # Leaf node
            class_counts = values[node_id][0]
            total = sum(class_counts)
            predicted_class = class_names[np.argmax(class_counts)]
            
            # Color based on majority class
            if predicted_class == 'Yes':
                color = 'lightgreen'
                edge_color = 'darkgreen'
            else:
                color = 'lightcoral'
                edge_color = 'darkred'
            
            # Draw leaf node
            circle = plt.Circle((radius * np.cos(angle), radius * np.sin(angle)), 0.3, 
                              color=color, ec=edge_color, linewidth=2)
            ax.add_patch(circle)
            
            # Add text
            ax.text(radius * np.cos(angle), radius * np.sin(angle), 
                   f'{predicted_class}\\n{total}', 
                   ha='center', va='center', fontsize=10, fontweight='bold')
            
        else:  # Internal node
            # Decision node
            circle = plt.Circle((radius * np.cos(angle), radius * np.sin(angle)), 0.4, 
                              color='lightblue', ec='darkblue', linewidth=2)
            ax.add_patch(circle)
            
            # Add feature and threshold
            feature_name = feature_names[feature[node_id]]
            thresh = threshold[node_id]
            ax.text(radius * np.cos(angle), radius * np.sin(angle), 
                   f'{feature_name}\\n≤ {thresh:.1f}', 
                   ha='center', va='center', fontsize=9, fontweight='bold')
            
            # Connect to parent if exists
            if parent_angle is not None:
                x1, y1 = parent_radius * np.cos(parent_angle), parent_radius * np.sin(parent_angle)
                x2, y2 = radius * np.cos(angle), radius * np.sin(angle)
                ax.plot([x1, x2], [y1, y2], 'k-', linewidth=2, alpha=0.7)
            
            # Calculate child positions
            if children_left[node_id] != -1:
                child_angle = angle - np.pi/4
                child_radius = radius + 1
                plot_circular_node(children_left[node_id], child_angle, child_radius, angle, radius)
                
                # Add edge label
                mid_angle = (angle + child_angle) / 2
                mid_radius = (radius + child_radius) / 2
                ax.text(mid_radius * np.cos(mid_angle), mid_radius * np.sin(mid_angle), 
                       'Yes', ha='center', va='center', fontsize=8,
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
            
            if children_right[node_id] != -1:
                child_angle = angle + np.pi/4
                child_radius = radius + 1
                plot_circular_node(children_right[node_id], child_angle, child_radius, angle, radius)
                
                # Add edge label
                mid_angle = (angle + child_angle) / 2
                mid_radius = (radius + child_radius) / 2
                ax.text(mid_radius * np.cos(mid_angle), mid_radius * np.sin(mid_angle), 
                       'No', ha='center', va='center', fontsize=8,
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
    
    # Start from root
    plot_circular_node(0, 0, 0)
    
    # Set plot limits and style
    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # Add title
    plt.title(title, fontsize=18, fontweight='bold', pad=30)
    
    # Add legend
    legend_elements = [
        plt.Circle((0, 0), 0.1, color='lightblue', ec='darkblue', label='Decision Node'),
        plt.Circle((0, 0), 0.1, color='lightgreen', ec='darkgreen', label='Leaf (Yes)'),
        plt.Circle((0, 0), 0.1, color='lightcoral', ec='darkred', label='Leaf (No)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

def create_hierarchical_tree_visualization(model, feature_names, class_names, title, filename):
    """Create a hierarchical tree visualization with boxes."""
    
    fig, ax = plt.subplots(1, 1, figsize=(24, 16))
    
    # Get tree structure
    tree = model.tree_
    n_nodes = tree.node_count
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    values = tree.value
    
    def plot_hierarchical_node(node_id, x, y, width, height, level):
        if children_left[node_id] == children_right[node_id]:  # Leaf node
            # Leaf node
            class_counts = values[node_id][0]
            total = sum(class_counts)
            predicted_class = class_names[np.argmax(class_counts)]
            
            # Color based on majority class
            if predicted_class == 'Yes':
                color = 'lightgreen'
                edge_color = 'darkgreen'
            else:
                color = 'lightcoral'
                edge_color = 'darkred'
            
            # Draw leaf box
            box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                                boxstyle="round,pad=0.1", 
                                facecolor=color, edgecolor=edge_color, linewidth=2)
            ax.add_patch(box)
            
            # Add text
            ax.text(x, y, f'{predicted_class}\\n{total} samples', 
                   ha='center', va='center', fontsize=10, fontweight='bold')
            
        else:  # Internal node
            # Decision node
            box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                                boxstyle="round,pad=0.1", 
                                facecolor='lightblue', edgecolor='darkblue', linewidth=2)
            ax.add_patch(box)
            
            # Add feature and threshold
            feature_name = feature_names[feature[node_id]]
            thresh = threshold[node_id]
            ax.text(x, y, f'{feature_name}\\n≤ {thresh:.1f}', 
                   ha='center', va='center', fontsize=9, fontweight='bold')
            
            # Calculate child positions
            child_width = width * 0.8
            child_height = height * 0.8
            child_y = y - height - 1
            
            if children_left[node_id] != -1:
                child_x = x - width/3
                # Draw connection line
                ax.plot([x, child_x], [y - height/2, child_y + child_height/2], 'k-', linewidth=2)
                # Add edge label
                ax.text((x + child_x)/2, (y - height/2 + child_y + child_height/2)/2, 
                       'Yes', ha='center', va='center', fontsize=8,
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
                plot_hierarchical_node(children_left[node_id], child_x, child_y, child_width, child_height, level + 1)
            
            if children_right[node_id] != -1:
                child_x = x + width/3
                # Draw connection line
                ax.plot([x, child_x], [y - height/2, child_y + child_height/2], 'k-', linewidth=2)
                # Add edge label
                ax.text((x + child_x)/2, (y - height/2 + child_y + child_height/2)/2, 
                       'No', ha='center', va='center', fontsize=8,
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
                plot_hierarchical_node(children_right[node_id], child_x, child_y, child_width, child_height, level + 1)
    
    # Start from root
    plot_hierarchical_node(0, 0, 6, 3, 1.5, 0)
    
    # Set plot limits and style
    ax.set_xlim(-8, 8)
    ax.set_ylim(-2, 8)
    ax.axis('off')
    
    # Add title
    plt.title(title, fontsize=18, fontweight='bold', pad=30)
    
    # Add legend
    legend_elements = [
        FancyBboxPatch((0, 0), 0.1, 0.1, boxstyle="round,pad=0.1", 
                      facecolor='lightblue', edgecolor='darkblue', label='Decision Node'),
        FancyBboxPatch((0, 0), 0.1, 0.1, boxstyle="round,pad=0.1", 
                      facecolor='lightgreen', edgecolor='darkgreen', label='Leaf (Yes)'),
        FancyBboxPatch((0, 0), 0.1, 0.1, boxstyle="round,pad=0.1", 
                      facecolor='lightcoral', edgecolor='darkred', label='Leaf (No)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

def print_tree_structure(model, feature_names, class_names):
    """Print the tree structure in text format."""
    
    print("\n" + "="*60)
    print("DECISION TREE STRUCTURE (Text Format)")
    print("="*60)
    
    tree_text = export_text(model, feature_names=feature_names, class_names=class_names)
    print(tree_text)
    
    # Also print feature importance
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE")
    print("="*60)
    
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(feature_importance.to_string(index=False))

def main():
    """Main function to create all tree visualizations."""
    
    print("Healthcare Recruitment Decision Tree Visualizer")
    print("=" * 60)
    
    # Load and prepare data
    print("Loading and preparing data...")
    X, y_enc, label_encoders, le_target = load_and_prepare_data()
    
    # Create models
    print("Training decision tree models...")
    
    # ID3-like model (entropy)
    id3_model = DecisionTreeClassifier(criterion="entropy", random_state=42, max_depth=5)
    id3_model.fit(X, y_enc)
    
    # C4.5-like model (entropy with best splitter)
    c45_model = DecisionTreeClassifier(criterion="entropy", splitter="best", random_state=42, max_depth=5)
    c45_model.fit(X, y_enc)
    
    # CART model (gini)
    cart_model = DecisionTreeClassifier(criterion="gini", random_state=42, max_depth=5)
    cart_model.fit(X, y_enc)
    
    models = {
        "ID3": id3_model,
        "C4.5": c45_model,
        "CART": cart_model
    }
    
    # Create visualizations for each model
    for name, model in models.items():
        print(f"\nCreating visualizations for {name} model...")
        
        # Standard sklearn visualization
        create_standard_tree_visualization(
            model, X.columns, le_target.classes_,
            f"{name} Decision Tree - Standard Visualization",
            f"{name}_Standard_Tree.png"
        )
        
        # Circular visualization
        create_circular_tree_visualization(
            model, X.columns, le_target.classes_,
            f"{name} Decision Tree - Circular Visualization",
            f"{name}_Circular_Tree.png"
        )
        
        # Hierarchical visualization
        create_hierarchical_tree_visualization(
            model, X.columns, le_target.classes_,
            f"{name} Decision Tree - Hierarchical Visualization",
            f"{name}_Hierarchical_Tree.png"
        )
        
        # Print tree structure
        print_tree_structure(model, X.columns, le_target.classes_)
    
    print("\n" + "="*60)
    print("ALL TREE VISUALIZATIONS COMPLETED!")
    print("="*60)
    print("\nGenerated files:")
    for name in models.keys():
        print(f"- {name}_Standard_Tree.png")
        print(f"- {name}_Circular_Tree.png")
        print(f"- {name}_Hierarchical_Tree.png")

if __name__ == "__main__":
    main()
