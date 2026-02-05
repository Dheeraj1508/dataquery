
from typing import Any, Optional
import pandas as pd
import duckdb
from rapidfuzz import fuzz, process
import numpy as np
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_schema",
            "description": "Get the schema summary for all columns in the dataset. Returns column names, types, null percentages, distinct counts, sample values, and min/max for numeric/date columns. Call this first to understand the dataset structure.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fuzzy_find_columns",
            "description": "Find column names that best match the user's terms. Use this when the user mentions column names that might not exactly match the actual column names in the dataset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_terms": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of terms to match against column names"
                    }
                },
                "required": ["user_terms"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a SQL SELECT query against the 'data' table. Use this to retrieve, filter, aggregate, or analyze data. The query must be a valid SELECT statement. Results are limited to 200 rows by default. Use double quotes for column names with spaces or special characters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "SQL SELECT query to execute against the 'data' table"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "profile_column",
            "description": "Get detailed profile for a specific column including null count, distinct count, min/max values (for numeric/date), and top 10 most frequent values with their counts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "Name of the column to profile"
                    }
                },
                "required": ["column"]
            }
        }
    }
]

from schema import (
    DatasetSchema, ColumnProfile,
    build_dataset_schema, schema_to_text
)

class ToolExecutor:
    def __init__(self, df: pd.DataFrame, conn: duckdb.DuckDBPyConnection):
        self.df = df
        self.conn = conn
        self._schema: Optional[DatasetSchema] = None
        self._column_profiles: dict[str, ColumnProfile] = {}

    @property
    def schema(self) -> DatasetSchema:
        """Get or build the dataset schema."""
        if self._schema is None:
            self._schema = build_dataset_schema(self.df)
        return self._schema
    
    
    def get_schema(self) -> dict[str, Any]:
        """
        Returns schema summary for all columns.
        """
        schema = self.schema
        return {
            "table_name": schema.table_name,
            "row_count": schema.row_count,
            "column_count": schema.column_count,
            "columns": [
                {
                    "name": col.name,
                    "type": col.dtype,
                    "null_percent": col.null_percent,
                    "distinct_count": col.distinct_count,
                    "sample_values": col.sample_values,
                    "min": col.min_value,
                    "max": col.max_value
                }
                for col in schema.columns
            ],
            "schema_text": schema_to_text(schema)
        }
    def fuzzy_find_columns(self, user_terms: list[str]) -> list[dict[str, Any]]:
        """
        Returns best matching column names with confidence scores.

        """
        column_names = list(self.df.columns)
        results = []
        
        for term in user_terms:
            if not term:
                results.append({
                    "user_term": term,
                    "matched_column": None,
                    "confidence": 0.0
                })
                continue
            
            # Try exact match first (case-insensitive)
            lower_term = term.lower()
            for col in column_names:
                if col.lower() == lower_term:
                    results.append({
                        "user_term": term,
                        "matched_column": col,
                        "confidence": 100.0
                    })
                    break
            else:
                # Use fuzzy matching
                match = process.extractOne(
                    term,
                    column_names,
                    scorer=fuzz.WRatio,
                    score_cutoff=50
                )
                
                if match:
                    matched_col, score, _ = match
                    results.append({
                        "user_term": term,
                        "matched_column": matched_col,
                        "confidence": round(score, 1)
                    })
                else:
                    results.append({
                        "user_term": term,
                        "matched_column": None,
                        "confidence": 0.0
                    })
        
        return results
    
    def run_sql(self, query: str) -> dict[str, Any]:
        """
        Executes a SQL query against the dataset.
        
        """
        try:
            print(f"Executing SQL query: {query}")
            result = self.conn.execute(query)
            print("Query executed successfully.",result)
            columns = [desc[0] for desc in result.description]
            rows = result.fetchall()
            serializable_rows = []
            for row in rows:
                serializable_row = []
                for val in row:
                    if isinstance(val, (np.integer, np.floating)):
                        serializable_row.append(val.item())
                    elif isinstance(val, np.bool_):
                        serializable_row.append(bool(val))
                    elif isinstance(val, (pd.Timestamp, np.datetime64)):
                        serializable_row.append(str(val))
                    elif pd.isna(val):
                        serializable_row.append(None)
                    else:
                        serializable_row.append(val)
                serializable_rows.append(serializable_row)
            return {
                "columns": columns,
                "rows": serializable_rows,
                "row_count": len(serializable_rows),
                "truncated": False,
                "error": None
            }
                
            
        except Exception as e:
            return {
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "error": str(e)
            }
            
    def profile_column(self, column: str) -> dict[str, Any]:
        """
        Tool: profile_column
        Returns detailed profile for a single column.
        
        Args:
            column: Name of the column to profile
        """
        # Check if column exists
        if column not in self.df.columns:
            # Try fuzzy match
            matches = self.fuzzy_find_columns([column])
            if matches and matches[0]["matched_column"]:
                suggestion = matches[0]["matched_column"]
                return {
                    "error": f"Column '{column}' not found. Did you mean '{suggestion}'?"
                }
            return {
                "error": f"Column '{column}' not found in the dataset."
            }
        
        # Check cache
        if column in self._column_profiles:
            profile = self._column_profiles[column]
            return profile.model_dump()
        
        series = self.df[column]
        
        # Basic stats
        null_count = int(series.isna().sum())
        distinct_count = int(series.nunique(dropna=True))
        
        # Min/max for numeric/date columns
        min_value = None
        max_value = None
        
        from schema import infer_column_type
        dtype = infer_column_type(series)
        
        if dtype in ("int", "float", "date"):
            non_null = series.dropna()
            if len(non_null) > 0:
                try:
                    if dtype == "date":
                        if not pd.api.types.is_datetime64_any_dtype(non_null.dtype):
                            non_null = pd.to_datetime(non_null, errors='coerce').dropna()
                        if len(non_null) > 0:
                            min_value = str(non_null.min())
                            max_value = str(non_null.max())
                    else:
                        min_val = non_null.min()
                        max_val = non_null.max()
                        min_value = min_val.item() if isinstance(min_val, (np.integer, np.floating)) else min_val
                        max_value = max_val.item() if isinstance(max_val, (np.integer, np.floating)) else max_val
                except Exception:
                    pass
        
        # Top 10 values frequency
        top_values = []
        value_counts = series.value_counts(dropna=True).head(10)
        for val, count in value_counts.items():
            if isinstance(val, (np.integer, np.floating)):
                val = val.item()
            elif isinstance(val, (pd.Timestamp, np.datetime64)):
                val = str(val)
            top_values.append({
                "value": val,
                "count": int(count),
                "percentage": round((count / len(series)) * 100, 2)
            })
        
        profile = ColumnProfile(
            name=column,
            null_count=null_count,
            distinct_count=distinct_count,
            min_value=min_value,
            max_value=max_value,
            top_values=top_values
        )
        
        # Cache the profile
        self._column_profiles[column] = profile
        
        return profile.model_dump()
    
    def execute_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    
        if tool_name == "get_schema":
            return self.get_schema()
        elif tool_name == "fuzzy_find_columns":
            user_terms = arguments.get("user_terms", [])
            return {"matches": self.fuzzy_find_columns(user_terms)}
        elif tool_name == "run_sql":
            query = arguments.get("query", "")
            return self.run_sql(query)
        elif tool_name == "profile_column":
            column = arguments.get("column", "")
            return self.profile_column(column)
        else:
            return {"error": f"Unknown tool: {tool_name}"}