import sys
from pathlib import Path
sys.path.append(str(Path("c:/Users/jeelp/Stonks/AI Stonks V2")))
from src.data_processor import DataProcessor
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
try:
    from src.data_processor import DataProcessor
    dp = DataProcessor(tickers=["AAPL"])
    
    df = dp.build_hybrid_dataset(start="2023-01-01", end="2023-06-01")
    print("Dataset built successfully!")
    print(df.head())
except Exception as e:
    import traceback
    with open("err_trace.txt", "w") as f:
        traceback.print_exc(file=f)
    print("Error captured in err_trace.txt")
