#!/usr/bin/env python3
"""
Healthcare Recruitment Dataset Creation Script

This script creates a synthetic healthcare recruitment dataset for the decision tree ML project.
The dataset includes various factors that influence recruitment success in healthcare organizations.
"""

import pandas as pd
import numpy as np
from ctgan import CTGAN
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seed for reproducibility
np.random.seed(42)

def create_initial_dataset():
    """Create initial dataset with realistic healthcare recruitment patterns."""
    
    # Define the feature categories
    experience_levels = ['Entry', 'Mid', 'Senior']
    education_degrees = ['Bachelor', 'Master', 'PhD']
    certification_statuses = ['None', 'Basic', 'Advanced']
    specializations = ['General', 'Specialized']
    work_schedules = ['Full-time', 'Part-time', 'Flexible']
    location_types = ['Urban', 'Suburban', 'Rural']
    
    # Create initial dataset with realistic patterns
    n_samples = 100
    data = []
    
    for i in range(n_samples):
        # Experience level influences other factors
        exp_level = np.random.choice(experience_levels, p=[0.4, 0.4, 0.2])
        
        # Education degree (higher experience often means higher education)
        if exp_level == 'Entry':
            edu_weights = [0.7, 0.25, 0.05]
        elif exp_level == 'Mid':
            edu_weights = [0.3, 0.6, 0.1]
        else:  # Senior
            edu_weights = [0.1, 0.4, 0.5]
        edu_degree = np.random.choice(education_degrees, p=edu_weights)
        
        # Certification status
        if exp_level == 'Entry':
            cert_weights = [0.6, 0.3, 0.1]
        elif exp_level == 'Mid':
            cert_weights = [0.2, 0.5, 0.3]
        else:
            cert_weights = [0.1, 0.3, 0.6]
        cert_status = np.random.choice(certification_statuses, p=cert_weights)
        
        # Specialization
        if exp_level == 'Senior':
            spec_weights = [0.2, 0.8]
        else:
            spec_weights = [0.7, 0.3]
        specialization = np.random.choice(specializations, p=spec_weights)
        
        # Work schedule
        if exp_level == 'Entry':
            schedule_weights = [0.8, 0.15, 0.05]
        elif exp_level == 'Mid':
            schedule_weights = [0.7, 0.2, 0.1]
        else:
            schedule_weights = [0.6, 0.2, 0.2]
        work_schedule = np.random.choice(work_schedules, p=schedule_weights)
        
        # Location type
        location_type = np.random.choice(location_types, p=[0.5, 0.3, 0.2])
        
        # Recruitment success (target variable)
        # Higher success rates for experienced, educated, certified candidates
        success_prob = 0.3  # Base probability
        
        if exp_level == 'Senior':
            success_prob += 0.3
        elif exp_level == 'Mid':
            success_prob += 0.15
        
        if edu_degree == 'PhD':
            success_prob += 0.2
        elif edu_degree == 'Master':
            success_prob += 0.1
        
        if cert_status == 'Advanced':
            success_prob += 0.15
        elif cert_status == 'Basic':
            success_prob += 0.05
        
        if specialization == 'Specialized':
            success_prob += 0.1
        
        if work_schedule == 'Full-time':
            success_prob += 0.05
        
        if location_type == 'Urban':
            success_prob += 0.05
        
        # Cap probability at 0.95
        success_prob = min(success_prob, 0.95)
        
        recruitment_success = 'Yes' if np.random.random() < success_prob else 'No'
        
        data.append([
            exp_level, edu_degree, cert_status, specialization,
            work_schedule, location_type, recruitment_success
        ])
    
    # Create DataFrame
    columns = ['ExperienceLevel', 'EducationDegree', 'CertificationStatus', 
               'Specialization', 'WorkSchedule', 'LocationType', 'RecruitmentSuccess']
    df = pd.DataFrame(data, columns=columns)
    
    return df

def analyze_dataset(df):
    """Analyze and display dataset statistics."""
    
    print("Dataset Analysis")
    print("=" * 50)
    print(f"Total samples: {len(df)}")
    print(f"Features: {len(df.columns) - 1}")
    print(f"Target variable: RecruitmentSuccess")
    
    print("\nFeature Summary:")
    for col in df.columns[:-1]:  # Exclude target variable
        print(f"{col}: {df[col].nunique()} unique values")
    
    print("\nTarget Variable Distribution:")
    target_counts = df['RecruitmentSuccess'].value_counts()
    print(target_counts)
    print(f"Success Rate: {(target_counts['Yes'] / len(df)) * 100:.2f}%")
    
    print("\nValue counts for each column:")
    for col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts())

def generate_synthetic_data(df):
    """Generate synthetic data using CTGAN."""
    
    print("\nGenerating synthetic data with CTGAN...")
    
    # Define categorical columns for CTGAN
    categorical_columns = [
        'ExperienceLevel', 'EducationDegree', 'CertificationStatus',
        'Specialization', 'WorkSchedule', 'LocationType', 'RecruitmentSuccess'
    ]
    
    # Initialize and train CTGAN
    print("Training CTGAN model...")
    ctgan = CTGAN(epochs=300, verbose=True)
    ctgan.fit(df, categorical_columns)
    
    # Generate synthetic data
    print("Generating synthetic data...")
    synthetic_data = ctgan.sample(200)  # Generate 200 additional samples
    
    print(f"Synthetic data shape: {synthetic_data.shape}")
    print("\nFirst 10 synthetic samples:")
    print(synthetic_data.head(10))
    
    return ctgan, synthetic_data

def create_visualizations(df):
    """Create visualizations for the dataset."""
    
    print("\nCreating visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create subplots for different features
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Healthcare Recruitment Dataset - Feature Distributions', fontsize=16)
    
    # Experience Level
    df['ExperienceLevel'].value_counts().plot(kind='bar', ax=axes[0,0], color='skyblue')
    axes[0,0].set_title('Experience Level Distribution')
    axes[0,0].set_ylabel('Count')
    
    # Education Degree
    df['EducationDegree'].value_counts().plot(kind='bar', ax=axes[0,1], color='lightgreen')
    axes[0,1].set_title('Education Degree Distribution')
    axes[0,1].set_ylabel('Count')
    
    # Certification Status
    df['CertificationStatus'].value_counts().plot(kind='bar', ax=axes[0,2], color='salmon')
    axes[0,2].set_title('Certification Status Distribution')
    axes[0,2].set_ylabel('Count')
    
    # Specialization
    df['Specialization'].value_counts().plot(kind='bar', ax=axes[1,0], color='gold')
    axes[1,0].set_title('Specialization Distribution')
    axes[1,0].set_ylabel('Count')
    
    # Work Schedule
    df['WorkSchedule'].value_counts().plot(kind='bar', ax=axes[1,1], color='lightcoral')
    axes[1,1].set_title('Work Schedule Distribution')
    axes[1,1].set_ylabel('Count')
    
    # Location Type
    df['LocationType'].value_counts().plot(kind='bar', ax=axes[1,2], color='lightsteelblue')
    axes[1,2].set_title('Location Type Distribution')
    axes[1,2].set_ylabel('Count')
    
    plt.tight_layout()
    plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Analyze recruitment success by different features
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Recruitment Success Rate by Different Features', fontsize=16)
    
    # Experience Level vs Success
    success_by_exp = df.groupby('ExperienceLevel')['RecruitmentSuccess'].value_counts(normalize=True).unstack()
    success_by_exp.plot(kind='bar', ax=axes[0,0], stacked=True, color=['red', 'green'])
    axes[0,0].set_title('Success Rate by Experience Level')
    axes[0,0].set_ylabel('Proportion')
    axes[0,0].legend(['No', 'Yes'])
    
    # Education Degree vs Success
    success_by_edu = df.groupby('EducationDegree')['RecruitmentSuccess'].value_counts(normalize=True).unstack()
    success_by_edu.plot(kind='bar', ax=axes[0,1], stacked=True, color=['red', 'green'])
    axes[0,1].set_title('Success Rate by Education Degree')
    axes[0,1].set_ylabel('Proportion')
    axes[0,1].legend(['No', 'Yes'])
    
    # Certification Status vs Success
    success_by_cert = df.groupby('CertificationStatus')['RecruitmentSuccess'].value_counts(normalize=True).unstack()
    success_by_cert.plot(kind='bar', ax=axes[0,2], stacked=True, color=['red', 'green'])
    axes[0,2].set_title('Success Rate by Certification Status')
    axes[0,2].set_ylabel('Proportion')
    axes[0,2].legend(['No', 'Yes'])
    
    # Specialization vs Success
    success_by_spec = df.groupby('Specialization')['RecruitmentSuccess'].value_counts(normalize=True).unstack()
    success_by_spec.plot(kind='bar', ax=axes[1,0], stacked=True, color=['red', 'green'])
    axes[1,0].set_title('Success Rate by Specialization')
    axes[1,0].set_ylabel('Proportion')
    axes[1,0].legend(['No', 'Yes'])
    
    # Work Schedule vs Success
    success_by_sched = df.groupby('WorkSchedule')['RecruitmentSuccess'].value_counts(normalize=True).unstack()
    success_by_sched.plot(kind='bar', ax=axes[1,1], stacked=True, color=['red', 'green'])
    axes[1,1].set_title('Success Rate by Work Schedule')
    axes[1,1].set_ylabel('Proportion')
    axes[1,1].legend(['No', 'Yes'])
    
    # Location Type vs Success
    success_by_loc = df.groupby('LocationType')['RecruitmentSuccess'].value_counts(normalize=True).unstack()
    success_by_loc.plot(kind='bar', ax=axes[1,2], stacked=True, color=['red', 'green'])
    axes[1,2].set_title('Success Rate by Location Type')
    axes[1,2].set_ylabel('Proportion')
    axes[1,2].legend(['No', 'Yes'])
    
    plt.tight_layout()
    plt.savefig('success_rates.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to create the dataset."""
    
    print("Healthcare Recruitment Dataset Creation")
    print("=" * 50)
    
    # Step 1: Create initial dataset
    print("\nStep 1: Creating initial dataset...")
    df = create_initial_dataset()
    
    # Step 2: Analyze the dataset
    print("\nStep 2: Analyzing dataset...")
    analyze_dataset(df)
    
    # Step 3: Create visualizations
    print("\nStep 3: Creating visualizations...")
    create_visualizations(df)
    
    # Step 4: Save initial dataset
    print("\nStep 4: Saving initial dataset...")
    df.to_csv('healthcare_recruitment_dataset.csv', index=False)
    print("Initial dataset saved as 'healthcare_recruitment_dataset.csv'")
    
    # Step 5: Generate synthetic data
    print("\nStep 5: Generating synthetic data...")
    ctgan, synthetic_data = generate_synthetic_data(df)
    
    # Step 6: Combine and save final dataset
    print("\nStep 6: Combining and saving final dataset...")
    combined_df = pd.concat([df, synthetic_data], ignore_index=True)
    combined_df.to_csv('healthcare_recruitment_dataset.csv', index=False)
    print("Combined dataset saved as 'healthcare_recruitment_dataset.csv'")
    
    # Step 7: Generate test synthetic dataset
    print("\nStep 7: Generating test synthetic dataset...")
    test_synthetic = ctgan.sample(20)
    test_synthetic.to_csv('synthetic_healthcare_recruitment.csv', index=False)
    print("Test synthetic dataset saved as 'synthetic_healthcare_recruitment.csv'")
    
    # Final summary
    print("\n" + "=" * 50)
    print("DATASET CREATION COMPLETE!")
    print("=" * 50)
    print(f"Final dataset shape: {combined_df.shape}")
    print(f"Features: {len(combined_df.columns) - 1}")
    print(f"Target variable: RecruitmentSuccess")
    
    print("\nFiles created:")
    print("- healthcare_recruitment_dataset.csv (main dataset)")
    print("- synthetic_healthcare_recruitment.csv (test synthetic data)")
    print("- feature_distributions.png (feature distribution plots)")
    print("- success_rates.png (success rate analysis plots)")
    
    print("\nDataset is ready for decision tree analysis!")
    
    return combined_df

if __name__ == "__main__":
    main()
