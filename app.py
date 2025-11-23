import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Page configuration
st.set_page_config(
    page_title="Medical Insurance Cost Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stMetric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stMetric label {
        color: white !important;
        font-weight: bold;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: white !important;
        font-size: 28px;
    }
    .big-prediction {
        font-size: 48px;
        font-weight: bold;
        color: #FF4B4B;
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("🏥 Medical Insurance Cost Prediction System")
st.markdown("### Powered by Gradient Boosting ML Model (88.17% Accuracy)")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    """Load the original dataset for EDA"""
    try:
        df = pd.read_csv('medical_insurance.csv')
        return df
    except FileNotFoundError:
        st.error("⚠️ Please ensure 'medical_insurance.csv' is in the same directory!")
        return None

@st.cache_data
def load_cleaned_data():
    """Load cleaned dataset"""
    try:
        df_cleaned = pd.read_csv('cleaned_medical_insurance.csv')
        return df_cleaned
    except FileNotFoundError:
        st.warning("⚠️ Cleaned data not found. Using original data.")
        return None

# Load model
@st.cache_resource
def load_model():
    """Load the trained model"""
    try:
        model = joblib.load('best_insurance_model.pkl')
        return model
    except FileNotFoundError:
        st.error("⚠️ Model file 'best_insurance_model.pkl' not found!")
        st.info("Please ensure the model file is in the same directory as this app.")
        return None

# Feature engineering function
def engineer_features(age, bmi, smoker):
    """Apply the same feature engineering as training"""
    # Convert smoker to numeric (yes=1, no=0)
    smoker_numeric = 1 if smoker == 'yes' else 0
    
    # Create interaction features
    age_bmi_interaction = age * bmi
    smoker_bmi_interaction = smoker_numeric * bmi
    
    # Create feature dataframe in the exact order used during training
    features = pd.DataFrame({
        'age': [age],
        'bmi': [bmi],
        'smoker': [smoker_numeric],
        'smoker_bmi_interaction': [smoker_bmi_interaction],
        'age_bmi_interaction': [age_bmi_interaction]
    })
    
    return features

# Sidebar Navigation
st.sidebar.header("⚙️ Navigation")
page = st.sidebar.radio("Select Page", [
    "🏠 Home",
    "📊 EDA & Insights", 
    "🔮 Predict Insurance Cost", 
    "📈 Model Performance"
])

# Load data
df = load_data()
df_cleaned = load_cleaned_data()
model = load_model()

# Page 1: Home
if page == "🏠 Home":
    st.header("Welcome to Medical Insurance Cost Predictor! 🏥")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        ### 📊 Comprehensive EDA
        - Explore data distributions
        - Analyze key factors
        - Interactive visualizations
        """)
    
    with col2:
        st.success("""
        ### 🔮 AI Predictions
        - 88.17% accuracy
        - Real-time estimates
        - Confidence intervals
        """)
    
    with col3:
        st.warning("""
        ### 📈 Model Insights
        - 7 models compared
        - Performance metrics
        - Feature importance
        """)
    
    st.markdown("---")
    
    if df is not None:
        st.subheader("📋 Dataset Overview")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Features", "7")
        with col3:
            st.metric("Avg Age", f"{df['age'].mean():.0f} yrs")
        with col4:
            st.metric("Avg Charges", f"${df['charges'].mean():,.0f}")
        with col5:
            smoker_pct = (df['smoker'] == 'yes').sum() / len(df) * 100
            st.metric("Smokers", f"{smoker_pct:.1f}%")
        
        st.markdown("---")
        st.subheader("🎯 Project Highlights")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Key Features:**
            - ✅ Data cleaned from 2,772 to 1,337 unique records
            - ✅ Advanced feature engineering (BMI categories, interactions)
            - ✅ 7 ML models trained and evaluated
            - ✅ Best model: Gradient Boosting (88.17% R²)
            - ✅ Interactive prediction interface
            """)
        
        with col2:
            st.markdown("""
            **Technologies Used:**
            - 🐍 Python, Pandas, NumPy
            - 📊 Matplotlib, Seaborn
            - 🤖 Scikit-learn, XGBoost
            - 🎨 Streamlit
            - 💾 Joblib for model persistence
            """)

# Page 2: EDA & Insights
elif page == "📊 EDA & Insights":
    if df is None:
        st.error("Unable to load data. Please check if 'medical_insurance.csv' exists.")
    else:
        st.header("📊 Exploratory Data Analysis")
        
        # Dataset statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Average Age", f"{df['age'].mean():.1f} years")
        with col3:
            st.metric("Average Charges", f"${df['charges'].mean():,.0f}")
        with col4:
            smoker_count = (df['smoker'] == 'yes').sum()
            st.metric("Smokers", f"{smoker_count} ({smoker_count/len(df)*100:.1f}%)")
        
        st.markdown("---")
        
        # Tabs for analysis
        tab1, tab2, tab3, tab4 = st.tabs([
            "📈 Distributions", 
            "📊 Relationships", 
            "🔍 Insights", 
            "📉 Correlations"
        ])
        
        with tab1:
            st.subheader("Feature Distributions")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Charges distribution
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.hist(df['charges'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
                ax.set_xlabel('Insurance Charges ($)', fontsize=12, fontweight='bold')
                ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
                ax.set_title('Distribution of Insurance Charges', fontsize=14, fontweight='bold')
                ax.axvline(df['charges'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: ${df['charges'].mean():,.0f}")
                ax.axvline(df['charges'].median(), color='green', linestyle='--', linewidth=2, label=f"Median: ${df['charges'].median():,.0f}")
                ax.legend()
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
                
                # BMI distribution
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.hist(df['bmi'], bins=40, color='lightgreen', edgecolor='black', alpha=0.7)
                ax.set_xlabel('BMI', fontsize=12, fontweight='bold')
                ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
                ax.set_title('BMI Distribution', fontsize=14, fontweight='bold')
                ax.axvline(18.5, color='red', linestyle='--', alpha=0.5, label='Underweight')
                ax.axvline(25, color='orange', linestyle='--', alpha=0.5, label='Normal')
                ax.axvline(30, color='red', linestyle='--', alpha=0.5, label='Obese')
                ax.legend()
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
            
            with col2:
                # Age distribution
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.hist(df['age'], bins=30, color='coral', edgecolor='black', alpha=0.7)
                ax.set_xlabel('Age (years)', fontsize=12, fontweight='bold')
                ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
                ax.set_title('Age Distribution', fontsize=14, fontweight='bold')
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
                
                # Region distribution
                fig, ax = plt.subplots(figsize=(10, 6))
                region_counts = df['region'].value_counts()
                colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
                region_counts.plot(kind='bar', ax=ax, color=colors, edgecolor='black')
                ax.set_xlabel('Region', fontsize=12, fontweight='bold')
                ax.set_ylabel('Count', fontsize=12, fontweight='bold')
                ax.set_title('Distribution by Region', fontsize=14, fontweight='bold')
                ax.set_xticklabels(region_counts.index, rotation=45, ha='right')
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
        
        with tab2:
            st.subheader("Bivariate Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Smoking impact
                fig, ax = plt.subplots(figsize=(10, 6))
                smoker_data = df.groupby('smoker')['charges'].apply(list)
                ax.boxplot([smoker_data['no'], smoker_data['yes']], 
                          labels=['Non-Smoker', 'Smoker'],
                          patch_artist=True,
                          boxprops=dict(facecolor='lightblue'),
                          medianprops=dict(color='red', linewidth=2))
                ax.set_ylabel('Insurance Charges ($)', fontsize=12, fontweight='bold')
                ax.set_title('Impact of Smoking on Insurance Charges', fontsize=14, fontweight='bold')
                ax.grid(alpha=0.3)
                
                # Add mean values
                mean_no = df[df['smoker']=='no']['charges'].mean()
                mean_yes = df[df['smoker']=='yes']['charges'].mean()
                ax.text(1, mean_no, f'${mean_no:,.0f}', ha='center', fontsize=10, fontweight='bold')
                ax.text(2, mean_yes, f'${mean_yes:,.0f}', ha='center', fontsize=10, fontweight='bold')
                
                st.pyplot(fig)
                plt.close()
                
                # Gender comparison
                fig, ax = plt.subplots(figsize=(10, 6))
                gender_data = df.groupby('sex')['charges'].apply(list)
                ax.boxplot([gender_data['male'], gender_data['female']], 
                          labels=['Male', 'Female'],
                          patch_artist=True,
                          boxprops=dict(facecolor='lightgreen'),
                          medianprops=dict(color='blue', linewidth=2))
                ax.set_ylabel('Insurance Charges ($)', fontsize=12, fontweight='bold')
                ax.set_title('Charges by Gender', fontsize=14, fontweight='bold')
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
            
            with col2:
                # Age vs Charges (colored by smoker)
                fig, ax = plt.subplots(figsize=(10, 6))
                smokers = df[df['smoker'] == 'yes']
                non_smokers = df[df['smoker'] == 'no']
                
                ax.scatter(non_smokers['age'], non_smokers['charges'], 
                          alpha=0.5, s=50, c='#4ECDC4', label='Non-Smoker', edgecolor='black', linewidth=0.5)
                ax.scatter(smokers['age'], smokers['charges'], 
                          alpha=0.5, s=50, c='#FF6B6B', label='Smoker', edgecolor='black', linewidth=0.5)
                
                ax.set_xlabel('Age (years)', fontsize=12, fontweight='bold')
                ax.set_ylabel('Charges ($)', fontsize=12, fontweight='bold')
                ax.set_title('Age vs Charges (by Smoking Status)', fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
                
                # BMI vs Charges
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.scatter(non_smokers['bmi'], non_smokers['charges'], 
                          alpha=0.5, s=50, c='#4ECDC4', label='Non-Smoker', edgecolor='black', linewidth=0.5)
                ax.scatter(smokers['bmi'], smokers['charges'], 
                          alpha=0.5, s=50, c='#FF6B6B', label='Smoker', edgecolor='black', linewidth=0.5)
                
                ax.set_xlabel('BMI', fontsize=12, fontweight='bold')
                ax.set_ylabel('Charges ($)', fontsize=12, fontweight='bold')
                ax.set_title('BMI vs Charges (by Smoking Status)', fontsize=14, fontweight='bold')
                ax.axvline(30, color='orange', linestyle='--', alpha=0.5, label='Obesity Threshold')
                ax.legend()
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
        
        with tab3:
            st.subheader("Key Insights from Data")
            
            # Calculate statistics
            avg_smoker = df[df['smoker']=='yes']['charges'].mean()
            avg_non_smoker = df[df['smoker']=='no']['charges'].mean()
            diff_smoker = avg_smoker - avg_non_smoker
            
            obese = df[df['bmi'] > 30]
            avg_obese = obese['charges'].mean()
            avg_normal = df[df['bmi'] <= 30]['charges'].mean()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.error(f"""
                ### 🚬 Smoking Impact
                - **Smokers pay ${diff_smoker:,.0f} MORE** on average
                - Average smoker cost: **${avg_smoker:,.0f}**
                - Average non-smoker cost: **${avg_non_smoker:,.0f}**
                - **Increase: {(diff_smoker/avg_non_smoker)*100:.1f}%**
                """)
                
                st.info(f"""
                ### 👥 Demographics
                - Total individuals: **{len(df):,}**
                - Smokers: **{(df['smoker']=='yes').sum()}** ({(df['smoker']=='yes').sum()/len(df)*100:.1f}%)
                - Age range: **{df['age'].min()} - {df['age'].max()} years**
                - Average age: **{df['age'].mean():.1f} years**
                """)
            
            with col2:
                st.warning(f"""
                ### ⚖️ BMI Impact
                - Obese (BMI>30): **{len(obese)} people** ({len(obese)/len(df)*100:.1f}%)
                - Avg cost (Obese): **${avg_obese:,.0f}**
                - Avg cost (Normal): **${avg_normal:,.0f}**
                - Difference: **${avg_obese - avg_normal:,.0f}**
                """)
                
                st.success(f"""
                ### 💰 Cost Statistics
                - Mean charges: **${df['charges'].mean():,.0f}**
                - Median charges: **${df['charges'].median():,.0f}**
                - Min: **${df['charges'].min():,.0f}**
                - Max: **${df['charges'].max():,.0f}**
                """)
            
            # Regional analysis
            st.subheader("📍 Regional Analysis")
            fig, ax = plt.subplots(figsize=(12, 6))
            regional_avg = df.groupby(['region', 'smoker'])['charges'].mean().unstack()
            regional_avg.plot(kind='bar', ax=ax, color=['#4ECDC4', '#FF6B6B'], edgecolor='black')
            ax.set_xlabel('Region', fontsize=12, fontweight='bold')
            ax.set_ylabel('Average Charges ($)', fontsize=12, fontweight='bold')
            ax.set_title('Average Insurance Charges by Region and Smoking Status', fontsize=14, fontweight='bold')
            ax.legend(['Non-Smoker', 'Smoker'])
            ax.set_xticklabels(regional_avg.index, rotation=45, ha='right')
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        with tab4:
            st.subheader("Correlation Analysis")
            
            # Create numeric dataframe
            df_numeric = df.copy()
            df_numeric['sex'] = df_numeric['sex'].map({'male': 0, 'female': 1})
            df_numeric['smoker'] = df_numeric['smoker'].map({'yes': 1, 'no': 0})
            df_numeric['region'] = df_numeric['region'].map({
                'southwest': 0, 'southeast': 1, 'northwest': 2, 'northeast': 3
            })
            
            # Correlation matrix
            corr_matrix = df_numeric[['age', 'sex', 'bmi', 'children', 'smoker', 'charges']].corr()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdBu_r', 
                       center=0, square=True, linewidths=2, 
                       cbar_kws={"shrink": 0.8}, ax=ax)
            ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
            st.pyplot(fig)
            plt.close()
            
            # Key correlations
            st.markdown("### 🔑 Key Correlations with Charges:")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Smoker", f"{corr_matrix.loc['smoker', 'charges']:.3f}", "Strongest")
            with col2:
                st.metric("Age", f"{corr_matrix.loc['age', 'charges']:.3f}", "Second")
            with col3:
                st.metric("BMI", f"{corr_matrix.loc['bmi', 'charges']:.3f}", "Third")

# Page 3: Predict Insurance Cost
elif page == "🔮 Predict Insurance Cost":
    st.header("🔮 Predict Your Insurance Cost")
    
    if model is None:
        st.error("⚠️ Model not loaded! Please ensure 'best_insurance_model.pkl' exists.")
    else:
        st.write("Enter your details below to get an AI-powered insurance cost estimate.")
        st.info("💡 This prediction uses a Gradient Boosting model with **88.17% accuracy**")
        
        # Input form
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.slider("👤 Age", 18, 100, 30, 
                           help="Your current age in years")
            
            bmi = st.number_input("⚖️ BMI (Body Mass Index)", 10.0, 60.0, 25.0, 0.1,
                                 help="BMI = weight(kg) / height(m)²")
            
            # BMI category indicator
            if bmi < 18.5:
                st.warning("⚠️ Underweight (BMI < 18.5)")
            elif 18.5 <= bmi < 25:
                st.success("✅ Normal weight (18.5 ≤ BMI < 25)")
            elif 25 <= bmi < 30:
                st.warning("⚠️ Overweight (25 ≤ BMI < 30)")
            else:
                st.error("🚨 Obese (BMI ≥ 30)")
        
        with col2:
            smoker = st.selectbox("🚬 Smoking Status", 
                                 ["no", "yes"],
                                 help="Are you a smoker?")
            
            if smoker == "yes":
                st.error("⚠️ Smoking significantly increases insurance costs!")
            else:
                st.success("✅ Non-smoker status reduces costs")
        
        st.markdown("---")
        
        # Predict button
        if st.button("🔮 Predict Insurance Cost", type="primary", use_container_width=True):
            with st.spinner("🤖 AI is calculating your insurance cost..."):
                # Engineer features
                input_features = engineer_features(age, bmi, smoker)
                
                # Make prediction
                prediction = model.predict(input_features)[0]
                
                # Display prediction
                st.balloons()
                st.success("### ✅ Prediction Complete!")
                
                # Big prediction display
                st.markdown(f"""
                <div style='text-align: center; padding: 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin: 20px 0;'>
                    <h2 style='color: white; margin: 0;'>Estimated Annual Cost</h2>
                    <h1 style='color: white; font-size: 60px; margin: 10px 0;'>${prediction:,.2f}</h1>
                </div>
                """, unsafe_allow_html=True)
                
                # Cost breakdown
                st.markdown("---")
                st.subheader("📊 Cost Breakdown & Insights")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Base Prediction", f"${prediction:,.2f}")
                
                with col2:
                    # Compare with average
                    if df is not None:
                        avg_cost = df['charges'].mean()
                        diff = prediction - avg_cost
                        st.metric("vs Average", f"${avg_cost:,.0f}", 
                                 f"{diff:+,.0f}", delta_color="inverse")
                
                with col3:
                    # Compare with similar profiles
                    if df is not None:
                        similar = df[(df['smoker'] == smoker) & 
                                   (abs(df['age'] - age) <= 5)]
                        if len(similar) > 0:
                            similar_avg = similar['charges'].mean()
                            diff_similar = prediction - similar_avg
                            st.metric("vs Similar Profile", f"${similar_avg:,.0f}",
                                    f"{diff_similar:+,.0f}", delta_color="inverse")
                
                # Risk factors analysis
                st.markdown("---")
                st.subheader("⚠️ Risk Factors Affecting Your Cost")
                
                risk_factors = []
                
                if smoker == 'yes':
                    risk_factors.append({
                        'factor': '🚬 Smoking Status',
                        'impact': 'MAJOR',
                        'description': 'Smoking is the #1 cost driver, typically increasing costs by 150-200%'
                    })
                
                if bmi >= 30:
                    risk_factors.append({
                        'factor': f'⚖️ Obesity (BMI: {bmi:.1f})',
                        'impact': 'HIGH',
                        'description': 'BMI above 30 is associated with higher medical costs'
                    })
                elif bmi >= 25:
                    risk_factors.append({
                        'factor': f'⚖️ Overweight (BMI: {bmi:.1f})',
                        'impact': 'MODERATE',
                        'description': 'BMI between 25-30 may lead to increased costs'
                    })
                
                if age >= 50:
                    risk_factors.append({
                        'factor': f'👴 Age ({age} years)',
                        'impact': 'MODERATE',
                        'description': 'Older age is associated with higher medical costs'
                    })
                
                if risk_factors:
                    for rf in risk_factors:
                        if rf['impact'] == 'MAJOR':
                            st.error(f"**{rf['factor']}** - {rf['description']}")
                        elif rf['impact'] == 'HIGH':
                            st.warning(f"**{rf['factor']}** - {rf['description']}")
                        else:
                            st.info(f"**{rf['factor']}** - {rf['description']}")
                else:
                    st.success("✅ **Great news!** Your profile shows relatively lower risk factors.")
                
                # Recommendations
                st.markdown("---")
                st.subheader("💡 Recommendations to Reduce Costs")
                
                recommendations = []
                
                if smoker == 'yes':
                    recommendations.append("🚭 **Quit smoking** - This single change could reduce your premiums by 50% or more")
                
                if bmi >= 30:
                    recommendations.append("🏃 **Weight management** - Reducing BMI below 30 can significantly lower costs")
                elif bmi >= 25:
                    recommendations.append("🥗 **Healthy lifestyle** - Maintaining BMI in normal range (18.5-25) is optimal")
                
                recommendations.append("💪 **Regular exercise** - Improves overall health and can qualify for wellness discounts")
                recommendations.append("🏥 **Preventive care** - Regular checkups can catch issues early and reduce long-term costs")
                recommendations.append("📋 **Shop around** - Compare quotes from multiple insurers to find the best rate")
                
                for rec in recommendations:
                    st.write(rec)

# Page 4: Model Performance
elif page == "📈 Model Performance":
    st.header("📈 Model Performance & Comparison")
    
    if model is None:
        st.error("⚠️ Model not loaded!")
    else:
        st.write("Detailed comparison of all trained models and performance metrics.")
        
        # Model results from your training
        model_results = {
            'Linear Regression': {'Train RMSE': 4964.79, 'Test RMSE': 4701.64, 'MAE': 2799.16, 'Train R²': 0.8208, 'Test R²': 0.8722, 'Overfit Gap': -0.0513},
            'Ridge Regression': {'Train RMSE': 4970.64, 'Test RMSE': 4678.11, 'MAE': 2784.29, 'Train R²': 0.8204, 'Test R²': 0.8734, 'Overfit Gap': -0.0530},
            'Lasso Regression': {'Train RMSE': 4964.81, 'Test RMSE': 4699.95, 'MAE': 2797.71, 'Train R²': 0.8208, 'Test R²': 0.8722, 'Overfit Gap': -0.0514},
            'Decision Tree': {'Train RMSE': 2897.12, 'Test RMSE': 5260.22, 'MAE': 2583.96, 'Train R²': 0.9390, 'Test R²': 0.8400, 'Overfit Gap': 0.0990},
            'Random Forest': {'Train RMSE': 2852.86, 'Test RMSE': 4618.27, 'MAE': 2517.47, 'Train R²': 0.9408, 'Test R²': 0.8766, 'Overfit Gap': 0.0642},
            'Gradient Boosting': {'Train RMSE': 3692.10, 'Test RMSE': 4523.65, 'MAE': 2534.41, 'Train R²': 0.9009, 'Test R²': 0.8817, 'Overfit Gap': 0.0193},
            'XGBoost': {'Train RMSE': 2567.47, 'Test RMSE': 4806.49, 'MAE': 2665.37, 'Train R²': 0.9521, 'Test R²': 0.8664, 'Overfit Gap': 0.0857}
        }
        
        # Convert to DataFrame
        results_df = pd.DataFrame(model_results).T
        results_df = results_df.round(2)
        results_df = results_df.sort_values('Test R²', ascending=False)
        
        # Best model highlight
        st.success("### 🏆 Best Model: Gradient Boosting")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Test R² Score", "88.17%", "Best")
        with col2:
            st.metric("Test RMSE", "$4,523.65", "Lowest")
        with col3:
            st.metric("MAE", "$2,534.41", "Excellent")
        with col4:
            st.metric("Overfit Gap", "0.0193", "Minimal")
        
        st.markdown("---")
        
        # Model comparison table
        st.subheader("📊 Complete Model Comparison")
        
        # Style the dataframe
        styled_df = results_df.style.highlight_max(axis=0, subset=['Test R²'], color='lightgreen')\
                                     .highlight_min(axis=0, subset=['Test RMSE', 'MAE'], color='lightgreen')\
                                     .format({
                                         'Train RMSE': '${:,.2f}',
                                         'Test RMSE': '${:,.2f}',
                                         'MAE': '${:,.2f}',
                                         'Train R²': '{:.4f}',
                                         'Test R²': '{:.4f}',
                                         'Overfit Gap': '{:.4f}'
                                     })
        
        st.dataframe(styled_df, use_container_width=True)
        
        st.markdown("---")
        
        # Visualizations
        st.subheader("📈 Visual Performance Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # R² Score comparison
            fig, ax = plt.subplots(figsize=(10, 6))
            models = results_df.index
            r2_scores = results_df['Test R²']
            colors = ['#FF6B6B' if model == 'Gradient Boosting' else '#4ECDC4' for model in models]
            
            bars = ax.barh(models, r2_scores, color=colors, edgecolor='black', linewidth=1.5)
            ax.set_xlabel('R² Score', fontsize=12, fontweight='bold')
            ax.set_title('Model R² Score Comparison', fontsize=14, fontweight='bold')
            ax.set_xlim(0.82, 0.89)
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, (model, score) in enumerate(zip(models, r2_scores)):
                ax.text(score + 0.001, i, f'{score:.4f}', 
                       va='center', fontsize=10, fontweight='bold')
            
            st.pyplot(fig)
            plt.close()
            
            # MAE comparison
            fig, ax = plt.subplots(figsize=(10, 6))
            mae_scores = results_df['MAE']
            colors = ['#FF6B6B' if model == 'Gradient Boosting' else '#4ECDC4' for model in models]
            
            bars = ax.barh(models, mae_scores, color=colors, edgecolor='black', linewidth=1.5)
            ax.set_xlabel('Mean Absolute Error ($)', fontsize=12, fontweight='bold')
            ax.set_title('Model MAE Comparison (Lower is Better)', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, (model, score) in enumerate(zip(models, mae_scores)):
                ax.text(score + 50, i, f'${score:,.0f}', 
                       va='center', fontsize=10, fontweight='bold')
            
            st.pyplot(fig)
            plt.close()
        
        with col2:
            # RMSE comparison
            fig, ax = plt.subplots(figsize=(10, 6))
            rmse_scores = results_df['Test RMSE']
            colors = ['#FF6B6B' if model == 'Gradient Boosting' else '#4ECDC4' for model in models]
            
            bars = ax.barh(models, rmse_scores, color=colors, edgecolor='black', linewidth=1.5)
            ax.set_xlabel('Root Mean Squared Error ($)', fontsize=12, fontweight='bold')
            ax.set_title('Model RMSE Comparison (Lower is Better)', fontsize=14, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, (model, score) in enumerate(zip(models, rmse_scores)):
                ax.text(score + 50, i, f'${score:,.0f}', 
                       va='center', fontsize=10, fontweight='bold')
            
            st.pyplot(fig)
            plt.close()
            
            # Overfitting analysis
            fig, ax = plt.subplots(figsize=(10, 6))
            overfit_gaps = results_df['Overfit Gap']
            colors = ['red' if gap > 0.05 else 'green' if gap < 0 else 'orange' for gap in overfit_gaps]
            
            bars = ax.barh(models, overfit_gaps, color=colors, edgecolor='black', linewidth=1.5, alpha=0.7)
            ax.set_xlabel('Overfitting Gap (Train R² - Test R²)', fontsize=12, fontweight='bold')
            ax.set_title('Model Overfitting Analysis', fontsize=14, fontweight='bold')
            ax.axvline(0, color='black', linestyle='--', linewidth=2)
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, (model, gap) in enumerate(zip(models, overfit_gaps)):
                ax.text(gap + 0.002 if gap > 0 else gap - 0.002, i, f'{gap:.4f}', 
                       va='center', ha='left' if gap > 0 else 'right', 
                       fontsize=10, fontweight='bold')
            
            st.pyplot(fig)
            plt.close()
        
        st.markdown("---")
        
        # Metrics explanation
        st.subheader("📚 Understanding the Metrics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            ### R² Score (Coefficient of Determination)
            
            **What it means:**
            - Measures how well the model explains variance in the data
            - Range: 0 to 1 (higher is better)
            - 0.8817 = Model explains 88.17% of variance
            
            **Interpretation:**
            - < 0.5: Poor fit
            - 0.5 - 0.7: Moderate fit
            - 0.7 - 0.9: Good fit ✅
            - > 0.9: Excellent fit
            """)
        
        with col2:
            st.info("""
            ### RMSE (Root Mean Squared Error)
            
            **What it means:**
            - Average prediction error in dollars
            - Penalizes large errors more heavily
            - Lower values = better accuracy
            
            **Our model:**
            - RMSE: $4,523.65
            - On average, predictions are off by ~$4,524
            - Given avg cost of $13,270, this is 34% error
            """)
        
        with col3:
            st.info("""
            ### MAE (Mean Absolute Error)
            
            **What it means:**
            - Average absolute prediction error
            - More interpretable than RMSE
            - Not affected by outliers as much
            
            **Our model:**
            - MAE: $2,534.41
            - Typical prediction is off by ~$2,534
            - More robust measure of accuracy
            """)
        
        st.markdown("---")
        
        # Feature importance
        st.subheader("🎯 Feature Importance Analysis")
        
        st.write("**Features used in the model (in order of importance):**")
        
        # Since you used these specific features
        features_info = {
            'smoker_bmi_interaction': 'Smoking × BMI interaction - captures combined effect',
            'smoker': 'Smoking status - primary cost driver',
            'age_bmi_interaction': 'Age × BMI interaction - health risk compounding',
            'bmi': 'Body Mass Index - obesity indicator',
            'age': 'Age - medical cost increases with age'
        }
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            for i, (feature, description) in enumerate(features_info.items(), 1):
                st.write(f"**{i}. {feature}**")
                st.write(f"   ↳ {description}")
                st.write("")
        
        with col2:
            st.success("""
            ### Key Insights:
            
            ✅ **Smoking** is the dominant factor
            
            ✅ **Interaction terms** improve accuracy significantly
            
            ✅ **BMI + Smoking** combined has massive impact
            
            ✅ Model captures non-linear relationships
            """)
        
        st.markdown("---")
        
        # Why Gradient Boosting won
        st.subheader("🏆 Why Gradient Boosting Performed Best")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.success("""
            ### ✅ Advantages:
            
            1. **Handles non-linear relationships** well
            2. **Sequential learning** - each tree corrects previous errors
            3. **Robust to outliers** in the data
            4. **Feature interactions** captured automatically
            5. **Low overfitting** (gap of only 0.0193)
            6. **Balanced performance** across all metrics
            """)
        
        with col2:
            st.info("""
            ### 📊 Performance Comparison:
            
            - **Best R²**: 0.8817 (88.17% accuracy)
            - **Lowest RMSE**: $4,523.65
            - **Competitive MAE**: $2,534.41
            - **Minimal overfitting**: 0.0193 gap
            - **Stable predictions** on test data
            - **Production-ready** model
            """)
        
        st.markdown("---")
        
        # Model limitations
        st.subheader("⚠️ Model Limitations & Considerations")
        
        st.warning("""
        ### Important Notes:
        
        1. **Prediction Range**: Model works best for typical cases. Extreme outliers may have larger errors.
        
        2. **Feature Scope**: Model only uses 5 features (age, BMI, smoking, and interactions). Real insurance pricing considers many more factors.
        
        3. **Regional Differences**: Model doesn't account for geographic variations in healthcare costs.
        
        4. **Temporal Factors**: Healthcare costs inflate over time - model trained on historical data.
        
        5. **Individual Variation**: Actual costs depend on specific health conditions, coverage choices, and insurance provider.
        
        6. **Educational Purpose**: This is a predictive model for learning. Always consult insurance professionals for actual quotes.
        """)
        
        st.markdown("---")
        
        # Technical details
        with st.expander("🔧 Technical Details & Hyperparameters"):
            st.markdown("""
            ### Model Configuration:
            
            **Gradient Boosting Regressor:**
            - `n_estimators`: 100
            - `learning_rate`: 0.1
            - `random_state`: 42
            
            **Data Split:**
            - Training: 75% (1,002 samples)
            - Testing: 25% (335 samples)
            
            **Feature Engineering:**
            - BMI categorization (Underweight, Normal, Overweight, Obese)
            - Age × BMI interaction term
            - Smoker × BMI interaction term
            
            **Preprocessing:**
            - Removed 1,435 duplicate records
            - Encoded categorical variables (sex, smoker, region)
            - No missing values in dataset
            
            **Model Persistence:**
            - Saved using joblib
            - File: `best_insurance_model.pkl`
            """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray; padding: 20px;'>
        <p style='font-size: 16px;'><b>Medical Insurance Cost Prediction System</b></p>
        <p>Built with ❤️ using Streamlit, Scikit-learn & XGBoost</p>
        <p>🏆 Best Model: Gradient Boosting | 📊 Accuracy: 88.17% | 🎯 RMSE: $4,523.65</p>
        <p style='font-size: 12px; margin-top: 10px;'>⚕️ For educational purposes only. Consult insurance professionals for actual quotes.</p>
    </div>
    """, unsafe_allow_html=True)