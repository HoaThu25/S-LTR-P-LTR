"""
Standalone script to generate Skip-gram with Negative Sampling (SGNS) embeddings
from mimic_hf_clean.csv and save to ./data_temp/sgns_embedding.csv & sgns_row_names.csv
"""
from Standard_Logistic_Tensor_Regression.load_data import load_data_main

if __name__ == '__main__':
    load_data_main(pooling_methods='global_average', save_file=False)
