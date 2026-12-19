import numpy as np
import os
import pandas as pd
from evo.utils import preprocessing_general

def test_pca_preprocessing(tmp_path):
    # Create dummy feature file with high correlation to ensure PCA reduces dimensions
    feat_path = tmp_path / "feat_pca.csv"
    
    # 100 samples, 10 features, but only 2 independent ones
    x1 = np.random.randn(100)
    x2 = np.random.randn(100)
    data = np.zeros((100, 10))
    for i in range(5):
        data[:, i] = x1 + np.random.normal(0, 0.01, 100)
    for i in range(5, 10):
        data[:, i] = x2 + np.random.normal(0, 0.01, 100)
        
    labels = np.random.randint(0, 2, 100)
    df = pd.DataFrame(data, columns=[f'f{i}' for i in range(10)])
    df['label'] = labels
    df.to_csv(feat_path, index=False)
    
    # Test PCA - 95% variance should result in fewer than 10 features
    data_res, labels_res = preprocessing_general(str(feat_path), None, None, pca=True)
    X_train, X_val, X_test = data_res
    
    print(f"Original features: 10, PCA features: {X_train.shape[1]}")
    assert X_train.shape[1] < 10
    assert X_train.shape[0] == 100

def test_lda_preprocessing(tmp_path):
    # Create dummy feature file
    feat_path = tmp_path / "feat_lda.csv"
    
    # 100 samples, 10 features
    data = np.random.randn(100, 10)
    labels = np.random.randint(0, 2, 100)
    # Make labels somewhat dependent on features to avoid LDA issues
    data[labels == 1] += 2.0
    
    df = pd.DataFrame(data, columns=[f'f{i}' for i in range(10)])
    df['label'] = labels
    df.to_csv(feat_path, index=False)
    
    # Test LDA - for 2 classes, LDA should result in 1 component
    data_res, labels_res = preprocessing_general(str(feat_path), None, None, lda=True)
    X_train, X_val, X_test = data_res
    
    print(f"Original features: 10, LDA features: {X_train.shape[1]}")
    assert X_train.shape[1] == 1 # 2 classes -> 1 component
    assert X_train.shape[0] == 100


def test_optional_impute_minmax_standard_none_train_to_test(tmp_path):
    tr_path = tmp_path / "tr.csv"
    te_path = tmp_path / "te.csv"

    # Train has values [0.0, NaN, 10.0] in col 0 -> mean is 5.0, min=0, max=10
    df_tr = pd.DataFrame({"f0": [0.0, np.nan, 10.0, 5.0], "f1": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]})
    # Test has [np.nan, 20.0] in col 0 -> imputed with Train mean (5.0), MinMax scaled by Train [0..10] -> [0.5, 2.0]!
    df_te = pd.DataFrame({"f0": [np.nan, 20.0], "f1": [1.0, 4.0], "y": [0, 1]})
    df_tr.to_csv(tr_path, index=False)
    df_te.to_csv(te_path, index=False)

    # 1. Impute + MinMax (fit strictly on Train -> applied on Test)
    (X_tr_mm, _, X_te_mm), _ = preprocessing_general(
        str(tr_path), None, str(te_path), scaler_type="MinMax", impute=True
    )
    assert np.allclose(X_tr_mm[:, 0], [0.0, 0.5, 1.0, 0.5])
    assert np.allclose(X_te_mm[:, 0], [0.5, 2.0])  # 20.0 > 1.0 proves scaler was NOT leaked/refit on Test!

    # 2. No Impute + No Scaler ("None") preserves raw values untouched
    df_clean = pd.DataFrame({"f0": [10.0, 20.0, 30.0], "f1": [1.0, 2.0, 3.0], "y": [0, 1, 0]})
    clean_tr = tmp_path / "clean_tr.csv"
    clean_te = tmp_path / "clean_te.csv"
    df_clean.to_csv(clean_tr, index=False)
    df_clean.iloc[:2].to_csv(clean_te, index=False)
    (X_tr_raw, _, X_te_raw), _ = preprocessing_general(
        str(clean_tr), None, str(clean_te), scaler_type="None", impute=False
    )
    assert np.allclose(X_tr_raw[:, 0], [10.0, 20.0, 30.0])
    assert np.allclose(X_te_raw[:, 0], [10.0, 20.0])

if __name__ == "__main__":
    import pytest
    pytest.main([__file__])
