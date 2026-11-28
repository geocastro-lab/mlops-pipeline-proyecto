import pandas as pd
import pandera as pa
from pandera.typing import Series


class DatasetSchema(pa.DataFrameModel):
    edad: Series[int] = pa.Field(ge=18, le=100, nullable=False)
    ingresos_mensuales: Series[float] = pa.Field(gt=0.0, nullable=False)
    deuda_actual: Series[float] = pa.Field(ge=0.0, nullable=False)
    historial_crediticio: Series[int] = pa.Field(isin=[0, 1], nullable=False)
    target: Series[int] = pa.Field(isin=[0, 1], nullable=False)

    class Config:
        strict = True
        coerce = True

def validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("El dataset de entrada está vacío.")
    return DatasetSchema.validate(df, lazy=True)
