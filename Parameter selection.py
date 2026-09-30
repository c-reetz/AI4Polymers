import pandas as pd
import matplotlib.pyplot as plt
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="yhayashi1986/PolyOmics",
    repo_type="dataset",
    filename="all_data.csv",
)

df = pd.read_csv(path, low_memory=False)

print(df.shape)
