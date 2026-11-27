"""
Development utilities for Databricks local development.
"""

import os


def is_running_in_databricks() -> bool:
    """
    Detect if code is running in Databricks workspace.

    Returns:
        True if running in Databricks, False if running locally.
    """
    databricks_indicators = [
        "DATABRICKS_RUNTIME_VERSION",
        "DB_IS_DRIVER",
        "SPARK_HOME",
    ]

    # Check for Databricks-specific environment variables
    for indicator in databricks_indicators:
        if indicator in os.environ:
            # SPARK_HOME alone isn't definitive, check for Databricks-specific path
            if indicator == "SPARK_HOME":
                spark_home = os.environ.get("SPARK_HOME", "")
                if "databricks" in spark_home.lower():
                    return True
            else:
                return True

    # Check for Databricks notebook context
    try:
        # This import only works in Databricks
        from dbruntime.databricks_repl_context import get_context
        get_context()
        return True
    except (ImportError, Exception):
        pass

    return False
