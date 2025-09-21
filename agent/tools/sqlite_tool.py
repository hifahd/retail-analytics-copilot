"""
SQLite database tool for Northwind operations.
Handles schema introspection, query execution, and result formatting.
Includes error handling and column/row separation.
"""

import sqlite3
from typing import Dict, List, Tuple, Any
import os

class SQLiteTool:
    """SQLite database interface for Northwind analytics"""

    def __init__(self, db_path: str = "data/northwind.sqlite"):
        """Initialize with path to SQLite database"""
        self.db_path = db_path
        self.connection = None

    def connect(self) -> None:
        """Establish database connection"""
        try:
            if not os.path.exists(self.db_path):
                raise FileNotFoundError(f"Database file not found: {self.db_path}")

            self.connection = sqlite3.connect(self.db_path)
            self.connection.row_factory = sqlite3.Row  # Enable column access by name
        except Exception as e:
            print(f"Error connecting to database: {e}")
            self.connection = None

    def get_schema(self) -> str:
        """Get database schema using PRAGMA commands"""
        if not self.connection:
            return "No database connection"

        try:
            cursor = self.connection.cursor()
            schema_parts = []

            # Focus on core tables from assignment requirements
            core_tables = ["Orders", "Order Details", "Products", "Customers", "Categories"]

            for table_name in core_tables:
                # Check if table exists
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,))
                if cursor.fetchone():
                    schema_parts.append(f"\nTable: {table_name}")

                    # Get column info for each table (quote table name for special characters)
                    cursor.execute(f"PRAGMA table_info([{table_name}])")
                    columns = cursor.fetchall()

                    for col in columns:
                        col_name = col[1]
                        col_type = col[2]
                        is_pk = " (PK)" if col[5] else ""
                        schema_parts.append(f"  {col_name}: {col_type}{is_pk}")

            return "\n".join(schema_parts)

        except Exception as e:
            return f"Error getting schema: {e}"

    def execute_query(self, sql: str) -> Dict[str, Any]:
        """Execute SQL query and return structured results"""
        if not self.connection:
            return {"columns": [], "rows": [], "error": "No database connection"}

        if not sql.strip():
            return {"columns": [], "rows": [], "error": "Empty SQL query"}

        try:
            cursor = self.connection.cursor()
            cursor.execute(sql)

            # Check if it's a SELECT query (has results)
            if cursor.description:
                return self.format_results(cursor)
            else:
                # Non-SELECT query (INSERT, UPDATE, DELETE)
                affected_rows = cursor.rowcount
                return {
                    "columns": [],
                    "rows": [],
                    "error": None,
                    "affected_rows": affected_rows
                }

        except Exception as e:
            return {"columns": [], "rows": [], "error": str(e)}

    def format_results(self, cursor) -> Dict[str, Any]:
        """Convert cursor results to structured format"""
        try:
            # Extract column names
            columns = [desc[0] for desc in cursor.description]

            # Fetch all rows
            rows = cursor.fetchall()

            # Convert rows to lists (handles different data types)
            formatted_rows = []
            for row in rows:
                formatted_row = []
                for value in row:
                    # Convert to appropriate Python types
                    if value is None:
                        formatted_row.append(None)
                    elif isinstance(value, (int, float, str)):
                        formatted_row.append(value)
                    else:
                        formatted_row.append(str(value))
                formatted_rows.append(formatted_row)

            return {
                "columns": columns,
                "rows": formatted_rows,
                "error": None
            }

        except Exception as e:
            return {"columns": [], "rows": [], "error": f"Error formatting results: {e}"}

    def close(self) -> None:
        """Close database connection"""
        if self.connection:
            try:
                self.connection.close()
                self.connection = None
            except Exception as e:
                print(f"Error closing connection: {e}")

    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()