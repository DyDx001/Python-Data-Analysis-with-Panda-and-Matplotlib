#!/usr/bin/env python3

"""
Data Analysis and Visualization Assignment

This script demonstrates a complete, simple data analysis workflow:
1.  Loads and cleans a (synthetic) sales dataset using pandas.
2.  Performs basic statistical analysis.
3.  Generates and saves four key visualizations using matplotlib and seaborn.

As an experienced engineer, I've structured this with helper functions
for clarity and reusability, and included robust error handling.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import io # Used to simulate a file from a string

# --- Configuration ---
# Set a clean, modern plotting style from seaborn
sns.set_theme(style="whitegrid")
# Define the directory to save our plot images
OUTPUT_DIR = "visualizations"


def load_and_clean_data(file_path: str = None, data_string: str = None) -> pd.DataFrame:
    """
    Loads data from a CSV file or string, explores, and cleans it.
    
    Demonstrates Task 1: Load, Explore, Clean
    """
    print("--- Task 1: Load and Explore Dataset ---")
    df = None
    
    try:
        if file_path:
            # Read from a physical file
            print(f"Loading data from file: {file_path}...")
            df = pd.read_csv(file_path, parse_dates=['Date'])
        elif data_string:
            # Read from an in-memory string (for this demo)
            print("Loading synthetic data from memory...")
            df = pd.read_csv(io.StringIO(data_string), parse_dates=['Date'])
        else:
            raise ValueError("Must provide either a file_path or data_string.")
            
    except FileNotFoundError:
        print(f"❌ ERROR: The file '{file_path}' was not found.")
        return None
    except Exception as e:
        print(f"❌ ERROR: An error occurred while loading data: {e}")
        return None

    # 1.1 Inspect the first few rows
    print("\n[1.1] Data Head:")
    print(df.head())

    # 1.2 Explore structure, data types, and missing values
    print("\n[1.2] Data Info (Structure & Types):")
    # Using a buffer to capture the .info() output for cleaner printing
    buffer = io.StringIO()
    df.info(buf=buffer)
    print(buffer.getvalue())

    # 1.3 Explicit check for missing values
    print("\n[1.3] Missing Values (Before Cleaning):")
    missing_vals = df.isnull().sum()
    print(missing_vals[missing_vals > 0])

    # 1.4 Clean the dataset
    # We will fill the missing 'Sales' with the mean value of its 'Product'
    # This is a more nuanced approach than a simple global mean.
    if 'Sales' in df.columns:
        print("\n[1.4] Cleaning Data: Filling missing 'Sales' with product-specific mean...")
        # Use transform to get a series of the same index as df
        product_mean_sales = df.groupby('Product')['Sales'].transform('mean')
        df['Sales'] = df['Sales'].fillna(product_mean_sales)
    
    # Drop any remaining rows with NaNs (e.g., the missing 'Region')
    if df.isnull().any().any():
        df = df.dropna()
        print("Dropped any remaining rows with NaN values.")

    print("\n✅ Task 1 Complete: Data loaded and cleaned.")
    return df


def perform_basic_analysis(df: pd.DataFrame):
    """
    Computes basic statistics and performs group-by analysis.
    
    Demonstrates Task 2: Basic Data Analysis
    """
    if df is None:
        print("Skipping Task 2: No data to analyze.")
        return
        
    print("\n--- Task 2: Basic Data Analysis ---")

    # 2.1 Compute basic statistics
    print("\n[2.1] Basic Statistics (Numerical Columns):")
    # We select only numeric columns for a cleaner .describe()
    numeric_cols = ['Sales', 'Quantity']
    print(df[numeric_cols].describe())

    # 2.2 Group-by analysis
    print("\n[2.2] Group-by Analysis: Average Sales by Region")
    # Group by the 'Region' categorical column, compute mean of 'Sales'
    avg_sales_by_region = df.groupby('Region')['Sales'].mean().sort_values(ascending=False)
    print(avg_sales_by_region)
    
    print("\n[2.3] Group-by Analysis: Total Sales by Product")
    total_sales_by_product = df.groupby('Product')['Sales'].sum().sort_values(ascending=False)
    print(total_sales_by_product)

    # 2.4 Identify patterns
    print("\n[2.4] Findings / Observations:")
    print(f"  - Finding 1: The '{avg_sales_by_region.idxmax()}' region has the highest average sales (${avg_sales_by_region.max():.2f}).")
    print(f"  - Finding 2: The '{total_sales_by_product.idxmax()}' is the best-selling product by total revenue.")
    
    print("\n✅ Task 2 Complete: Basic analysis finished.")


def create_visualizations(df: pd.DataFrame):
    """
    Generates and saves four different plot types.
    
    Demonstrates Task 3: Data Visualization
    """
    if df is None:
        print("Skipping Task 3: No data to visualize.")
        return

    print("\n--- Task 3: Data Visualization ---")
    
    # Create the output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Saving plots to '{OUTPUT_DIR}/' directory...")

    # --- 3.1 Line Chart: Sales Trend Over Time ---
    # Aggregate data by date to get total daily sales
    daily_sales = df.groupby('Date')['Sales'].sum().reset_index()
    
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=daily_sales, x='Date', y='Sales', marker='o')
    plt.title('Daily Sales Trend Over Time', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Total Sales ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '1_line_chart_sales_trend.png'))
    print("  - Saved 1_line_chart_sales_trend.png")
    plt.show() # Display the plot

    # --- 3.2 Bar Chart: Average Sales by Region ---
    # Re-calculate for this function (good practice)
    avg_sales_by_region = df.groupby('Region')['Sales'].mean().sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    # Use seaborn's barplot for easy labels
    sns.barplot(x=avg_sales_by_region.index, y=avg_sales_by_region.values, palette='viridis')
    plt.title('Average Sales per Region', fontsize=16)
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Average Sales ($)', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '2_bar_chart_avg_sales_region.png'))
    print("  - Saved 2_bar_chart_avg_sales_region.png")
    plt.show()

    # --- 3.3 Histogram: Distribution of Sales Amount ---
    plt.figure(figsize=(10, 6))
    # Plot histogram with a Kernel Density Estimate (KDE)
    sns.histplot(df['Sales'], bins=20, kde=True, color='purple')
    plt.title('Distribution of Individual Sale Amounts', fontsize=16)
    plt.xlabel('Sales Amount ($)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '3_histogram_sales_distribution.png'))
    print("  - Saved 3_histogram_sales_distribution.png")
    plt.show()

    # --- 3.4 Scatter Plot: Relationship between Quantity and Sales ---
    plt.figure(figsize=(10, 6))
    # Use 'hue' to add a third dimension (Region)
    sns.scatterplot(data=df, x='Quantity', y='Sales', hue='Region', s=100, alpha=0.7)
    plt.title('Relationship between Quantity Sold and Sales Amount', fontsize=16)
    plt.xlabel('Quantity Sold', fontsize=12)
    plt.ylabel('Sales Amount ($)', fontsize=12)
    plt.legend(title='Region', loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '4_scatter_plot_quantity_vs_sales.png'))
    print("  - Saved 4_scatter_plot_quantity_vs_sales.png")
    plt.show()

    print("\n✅ Task 3 Complete: All visualizations generated and saved.")


def main():
    """
    Main function to orchestrate the ETL and analysis pipeline.
    """
    
    # --- Synthetic Sales Dataset (CSV format) ---
    # This avoids needing an external file, making the script runnable.
    # I've intentionally included missing values (NaNs).
    synthetic_csv_data = """Date,Region,Product,Quantity,Sales
2025-01-01,North,Laptop,2,2400.00
2025-01-01,South,Mouse,5,125.50
2025-01-02,East,Keyboard,10,750.00
2025-01-02,North,Monitor,3,
2025-01-03,West,Laptop,1,1200.00
2025-01-03,South,Monitor,2,300.00
2025-01-04,East,Laptop,1,1200.00
2025-01-04,North,Mouse,10,251.00
2025-01-05,West,Keyboard,5,375.00
2025-01-05,,Mouse,3,75.00
2025-01-06,South,Laptop,1,
2025-01-06,East,Monitor,4,600.00
"""
    
    # ----------------------------------------------------------------------
    # To run this script on your own file:
    # 1. Comment out the line below:
    #    df = load_and_clean_data(data_string=synthetic_csv_data)
    # 2. Uncomment the line below and change 'your_file.csv':
    #    df = load_and_clean_data(file_path='your_file.csv')
    # ----------------------------------------------------------------------
    
    # Run the full pipeline
    df = load_and_clean_data(data_string=synthetic_csv_data)
    perform_basic_analysis(df)
    create_visualizations(df)
    
    print("\n--- 🚀 Data Analysis Pipeline Finished Successfully! ---")


if __name__ == "__main__":
    main()
