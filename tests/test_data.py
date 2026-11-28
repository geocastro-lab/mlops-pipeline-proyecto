import pandas as pd
import pandera as pa
import pytest

from src.data_validation import validate_dataframe


def test_valid_data_passes():
    df_valid = pd.DataFrame({
        "edad": [25, 45],
        "ingresos_mensuales": [15000.0, 32000.5],
        "deuda_actual": [2000.0, 0.0],
        "historial_crediticio": [1, 0],
        "target": [0, 1],
    })
    validated = validate_dataframe(df_valid)
    assert len(validated) == 2


def test_invalid_age_raises_schema_error():
    df_invalid = pd.DataFrame({
        "edad": [15],
        "ingresos_mensuales": [12000.0],
        "deuda_actual": [500.0],
        "historial_crediticio": [1],
        "target": [0],
    })
    with pytest.raises(pa.errors.SchemaErrors):
        validate_dataframe(df_invalid)
