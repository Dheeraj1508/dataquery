
import pandas as pd


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
 
    # Clean column names
    df.columns = [str(col).strip() for col in df.columns]
    
    # Remove completely empty rows
    df = df.dropna(how='all')
    
    # Strip whitespace from string columns
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    
    # Reset index after dropping rows
    df = df.reset_index(drop=True)
    
    return df

def load_excel(file_path) -> pd.DataFrame:

    try:
        # Attempt to read the Excel file
        data = pd.read_excel(file_path)
        return clean_dataframe(data)
    except Exception as e:
        print(f"Error loading data: {e}")
        return None
    
