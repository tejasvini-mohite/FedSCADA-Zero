import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from dashboard.data.model_loader import get_model, validate_input_csv

df_b = pd.read_csv("dashboard/demo_data/benign_validation_demo.csv")
df_a = pd.read_csv("dashboard/demo_data/heldout_attack_demo.csv")

_, _, arr_b = validate_input_csv(df_b)
_, _, arr_a = validate_input_csv(df_a)

models = ["Centralized Autoencoder", "IID Federated FedAvg", "Non-IID FedAvg Recovery"]

for m_name in models:
    m = get_model(m_name)
    rb = m.predict(arr_b)
    ra = m.predict(arr_a)
    print(f"=== {m_name} (Threshold: {m.threshold:.10e}) ===")
    print(f"  BENIGN: Normal={rb['normal_count']}/500 ({rb['normal_count']/5:.1f}%), Attack={rb['attack_count']}/500, Mean MSE={rb['mean_mse']:.10e}, Max MSE={rb['max_mse']:.10e}")
    print(f"  ATTACK: Normal={ra['normal_count']}/500, Attack={ra['attack_count']}/500 ({ra['attack_count']/5:.1f}%), Mean MSE={ra['mean_mse']:.10e}, Min MSE={ra['min_mse']:.10e}")
