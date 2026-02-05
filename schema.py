"""
Schema definitions and building utilities using Pydantic.
"""
from typing import Any, Optional
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np


class ColumnSchema(BaseModel):
    """Schema for a single column in the dataset."""
    name: str = Field(description="Column name")
    dtype: str = Field(description="Inferred data type (string/int/float/bool/date)")
    null_percent: float = Field(description="Percentage of null values")
    distinct_count: int = Field(description="Approximate count of distinct values")
    sample_values: list[Any] = Field(description="Up to 5 sample non-null values")
    min_value: Optional[Any] = Field(default=None, description="Minimum value for numeric/date columns")
    max_value: Optional[Any] = Field(default=None, description="Maximum value for numeric/date columns")


class DatasetSchema(BaseModel):
    """Schema for the entire dataset."""
    table_name: str = Field(default="data", description="Name of the table in DuckDB")
    row_count: int = Field(description="Total number of rows")
    column_count: int = Field(description="Total number of columns")
    columns: list[ColumnSchema] = Field(description="Schema for each column")


class ColumnProfile(BaseModel):
    """Detailed profile for a single column."""
    name: str
    null_count: int
    distinct_count: int
    min_value: Optional[Any] = None
    max_value: Optional[Any] = None
    top_values: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Top 10 values with their frequencies"
    )





def infer_column_type(series: pd.Series) -> str:
    """Infer a simplified column type from pandas dtype."""
    dtype = series.dtype
    
    # Check for boolean
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    
    # Check for integer
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    
    # Check for float
    if pd.api.types.is_float_dtype(dtype):
        # Check if it's actually integers stored as float (common for columns with nulls)
        non_null = series.dropna()
        if len(non_null) > 0 and (non_null == non_null.astype(int)).all():
            return "int"
        return "float"
    
    # Check for datetime
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "date"
    
    # Check for object type - could be dates stored as strings
    if dtype == object:
        non_null = series.dropna()
        if len(non_null) > 0:
            sample = non_null.head(100)
            # Try to parse as dates
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(sample, errors='coerce', format='mixed')
                if parsed.notna().sum() / len(sample) > 0.8:
                    return "date"
            except Exception:
                pass
    
    return "string"


def get_sample_values(series: pd.Series, n: int = 5) -> list[Any]:
    """Get up to n sample non-null values from a series."""
    non_null = series.dropna().unique()
    samples = []
    for val in non_null[:n]:
        # Convert numpy types to Python types for JSON serialization
        if isinstance(val, (np.integer, np.floating)):
            samples.append(val.item())
        elif isinstance(val, np.bool_):
            samples.append(bool(val))
        elif isinstance(val, (pd.Timestamp, np.datetime64)):
            samples.append(str(val))
        else:
            samples.append(str(val) if not isinstance(val, (str, int, float, bool)) else val)
    return samples


def get_min_max(series: pd.Series, dtype: str) -> tuple[Any, Any]:
    """Get min and max values for numeric or date columns."""
    if dtype not in ("int", "float", "date"):
        return None, None
    
    non_null = series.dropna()
    if len(non_null) == 0:
        return None, None
    
    try:
        if dtype == "date":
            # Try to parse as datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(non_null.dtype):
                non_null = pd.to_datetime(non_null, errors='coerce').dropna()
                if len(non_null) == 0:
                    return None, None
            min_val = str(non_null.min())
            max_val = str(non_null.max())
        else:
            min_val = non_null.min()
            max_val = non_null.max()
            # Convert numpy types
            if isinstance(min_val, (np.integer, np.floating)):
                min_val = min_val.item()
            if isinstance(max_val, (np.integer, np.floating)):
                max_val = max_val.item()
        return min_val, max_val
    except Exception:
        return None, None


def build_column_schema(series: pd.Series, name: str) -> ColumnSchema:
    """Build schema for a single column."""
    dtype = infer_column_type(series)
    null_count = series.isna().sum()
    total_count = len(series)
    null_percent = round((null_count / total_count) * 100, 2) if total_count > 0 else 0.0
    
    # For large datasets, use approximate distinct count
    if len(series) > 10000:
        distinct_count = series.nunique(dropna=True)
    else:
        distinct_count = series.nunique(dropna=True)
    
    sample_values = get_sample_values(series)
    min_val, max_val = get_min_max(series, dtype)
    
    return ColumnSchema(
        name=name,
        dtype=dtype,
        null_percent=null_percent,
        distinct_count=distinct_count,
        sample_values=sample_values,
        min_value=min_val,
        max_value=max_val
    )


def build_dataset_schema(df: pd.DataFrame) -> DatasetSchema:
    """Build schema for the entire dataset."""
    columns = []
    for col in df.columns:
        col_schema = build_column_schema(df[col], col)
        columns.append(col_schema)
    
    return DatasetSchema(
        table_name="data",
        row_count=len(df),
        column_count=len(df.columns),
        columns=columns
    )


def schema_to_text(schema: DatasetSchema) -> str:
    """Convert schema to a human-readable text"""
    lines = [
        f"Dataset: {schema.table_name}",
        f"Total rows: {schema.row_count:,}",
        f"Total columns: {schema.column_count}",
        "",
        "Columns:"
    ]
    
    for col in schema.columns:
        lines.append(f"\n  {col.name} ({col.dtype})")
        lines.append(f"    - Null %: {col.null_percent}%")
        lines.append(f"    - Distinct values: {col.distinct_count:,}")
        if col.min_value is not None:
            lines.append(f"    - Min: {col.min_value}")
        if col.max_value is not None:
            lines.append(f"    - Max: {col.max_value}")
        if col.sample_values:
            samples = ", ".join(str(v) for v in col.sample_values[:5])
            lines.append(f"    - Sample values: {samples}")
    
    return "\n".join(lines)
