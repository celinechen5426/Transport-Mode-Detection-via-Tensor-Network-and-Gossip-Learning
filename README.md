<p align="center">
  <h1 align="center">🌐 TN-GL TMD</h1>
  <h3 align="center">Tensor Network with Gossip Learning Transport Mode Detection</h3>
</p>

---

**TN-GL TMD** performs decentralized gossip learning with tensor network for privacy-preserving and resilient transport mode detection. Each user employs a TN-based classifier to achieve lightweight and interpretable modeling of high-dimensional trajectory features. Decentralized gossip learning eliminates the need for a central server while alleviating challenges associated with non-IID data.

<p align="center">
  <img src="figures/framework.svg" width="600" />
</p>


## Results

| Model | Configuration | Train Acc | Test Acc | Post-Test Acc |
|-------|---------------|-----------|----------|---------------|
| SVM | Regularization: 4 | 72.17% | 70.93% | — |
| Decision Tree | Max. depth of tree: 8 | 78.88% | 71.23% | — |
| Random Forest | No. of trees: 85 | 79.39% | 72.51% | — |
| MLP | Hidden layer size: (100,) | 67.22% | 65.93% | — |
| **TN** *(Ours)* | Bond dimension: 9 | 80.18% | 77.39% | **80.14%** |

## Main Function

<p align="center">
  <img src="figures/mainfunction.svg" width="500" />
</p>


## Helper Functions

<details>
  <summary><b>Data Preparation</b> — <code>src.data_preparation.py</code></summary>
  <ul>
    <li><code>DataPreparation</code>: compute motion features</li>
    <li><code>timeseries_dataset</code>: include previous motion features</li>
    <li><code>postprocess</code>: smooth predictions to reduce fluctuations</li>
    <li><code>assign_trajectories</code>: segment trajectories</li>
    <li><code>generate_synthetic_users</code>: create synthetic trajectories by adding Gaussian noise (latitude, longitude)</li>
  </ul>
</details>

<details>
  <summary><b>Tensor Network Multiclassification</b> — <code>src.tn_classification.py</code></summary>
  <ul>
    <li><code>train_label</code>: train a binary TN model for each label
      <ul>
        <li>relies on <code>batch_loss_and_gradient</code> and functions like
          <code>FeatureMap</code>, <code>rand_anomdet_MPO</code>, <code>apply_MPO_to_fvec</code>,
          <code>reduce_MPS</code>, <code>L2norm_MPS</code>, <code>decision_fun</code>,
          <code>loss_function</code>, <code>L2Norm_MPO</code>, <code>sum_grads</code>,
          <code>get_feature_fit</code>, and <code>get_feature_maps</code>
        </li>
      </ul>
    </li>
    <li><code>roc_curve</code>, <code>score_distribution</code>, <code>evaluate</code>: evaluates performance</li>
  </ul>
</details>

<details>
  <summary><b>Gossip Learning Communication</b> — <code>src.gl_communication.py</code></summary>
  <ul>
    <li><code>GLNode</code>: represents a real or synthetic user, storing the model and performing updates</li>
    <li><code>run_gossip_simulation</code>: simulate gossip learning among spatiotemporally proximate users</li>
    <li><code>gossip_evaluation</code>: measure gossip learning performance</li>
  </ul>
</details>


## Experiment

<details>
  <summary><b>Train locally</b> - bond dimension 3, local dimension 6 </summary>

| User ID | Epochs | Train Acc (%) | Test Acc (%) | Post-Test Acc (%) |
| :--- | :--- | :--- | :--- | :--- |
| User 10 | 1 | 81.14 | 80.93 | 82.31 |
| User 20 | 5 | 76.17 | 75.96 | 80.51 |
| User 21 | 10 | 89.23 | 91.39 | 92.23 |
| User 52 | 5 | 57.42 | 57.68 | 61.54 |
| User 53 | 5 | 80.59 | 78.33 | 78.33 |
| User 56 | 1 | 60.35 | 57.36 | 57.36 |
| User 58 | 3 | 65.32 | 65.94 | 69.43 |
| User 62 | 5 | 62.36 | 61.95 | 65.90 |
| User 64 | 5 | 74.28 | 73.32 | 77.68 |
| User 65 | 5 | 69.68 | 69.42 | 72.32 |
| User 67 | 5 | 80.10 | 80.47 | 83.74 |
| User 68 | 1 | 61.69 | 61.40 | 65.58 |
| User 69 | 10 | 54.84 | 56.38 | 60.55 |
| User 73 | 10 | 89.00 | 89.81 | 95.14 |
| User 75 | 3 | 67.45 | 69.31 | 72.96 |
| User 76 | 1 | 100.00 | 100.00 | 100.00 |
| User 78 | 5 | 67.38 | 67.66 | 70.97 |
| User 80 | 3 | 55.66 | 62.79 | 63.57 |
| User 81 | 5 | 50.87 | 51.41 | 53.21 |
| User 82 | 5 | 87.45 | 87.58 | 92.38 |
| User 84 | 5 | 66.95 | 66.98 | 71.05 |
| User 85 | 5 | 67.96 | 67.44 | 70.84 |
| User 86 | 3 | 83.71 | 84.82 | 85.71 |
| User 87 | 1 | 100.00 | 100.00 | 100.00 |
| User 89 | 1 | 83.35 | 79.75 | 85.15 |
| User 91 | 5 | 64.57 | 70.20 | 72.85 |
| User 92 | 5 | 82.93 | 85.65 | 90.00 |
| User 96 | 5 | 80.28 | 79.15 | 84.47 |
| User 97 | 10 | 84.35 | 86.14 | 86.14 |
| User 98 | 10 | 61.96 | 50.71 | 50.71 |
| User 101 | 10 | 85.56 | 83.72 | 89.53 |
| User 102 | 10 | 65.11 | 65.37 | 67.69 |
| User 104 | 1 | 100.00 | 100.00 | 100.00 |
| User 105 | 5 | 58.27 | 55.93 | 57.73 |
| User 106 | 1 | 100.00 | 100.00 | 100.00 |
| User 107 | 5 | 50.94 | 55.00 | 55.00 |
| User 108 | 10 | 77.26 | 67.01 | 69.07 |
| User 110 | 10 | 99.55 | 98.20 | 98.20 |
| User 111 | 10 | 73.91 | 73.81 | 79.52 |
| User 112 | 1 | 79.47 | 80.30 | 85.25 |
| User 114 | 10 | 97.78 | 100.00 | 100.00 |
| User 115 | 1 | 96.23 | 96.18 | 97.68 |
| User 117 | 5 | 84.23 | 83.61 | 83.61 |
| User 125 | 5 | 60.41 | 59.74 | 63.04 |
| User 126 | 5 | 71.16 | 71.49 | 74.91 |
| User 128 | 1 | 58.56 | 58.27 | 61.72 |
| User 129 | 5 | 60.40 | 60.64 | 66.38 |
| User 136 | 1 | 100.00 | 100.00 | 100.00 |
| User 138 | 5 | 81.81 | 77.61 | 80.67 |
| User 139 | 20 | 63.26 | 65.27 | 66.03 |
| User 141 | 5 | 79.94 | 79.73 | 84.52 |
| User 144 | 5 | 78.24 | 78.81 | 85.61 |
| User 153 | 1 | 64.35 | 62.68 | 65.07 |
| User 154 | 5 | 71.74 | 69.11 | 70.08 |
| User 161 | 10 | 77.27 | 71.97 | 71.97 |
| User 163 | 5 | 75.22 | 75.06 | 78.07 |
| User 167 | 1 | 68.16 | 67.54 | 71.67 |
| User 170 | 5 | 85.49 | 86.22 | 89.78 |
| User 174 | 10 | 88.20 | 86.42 | 88.89 |
| User 175 | 10 | 68.64 | 68.33 | 68.33 |
| User 179 | 5 | 59.67 | 59.33 | 62.12 |
| **Avg** | | **75.21%** | **74.87%** | **77.46%** |

</details>


<details>
  <summary><b>Train locally</b> - bond dimension 9, local dimension 6 </summary>

| User ID | Epochs | Train Acc (%) | Test Acc (%) | Post-Test Acc (%) |
| :--- | :--- | :--- | :--- | :--- |
| User 10 | 1 | 82.39 | 82.02 | 83.55 |
| User 20 | 5 | 78.32 | 77.64 | 83.00 |
| User 21 | 10 | 93.70 | 93.49 | 94.96 |
| User 52 | 5 | 58.50 | 57.41 | 61.50 |
| User 53 | 10 | 87.34 | 76.67 | 76.67 |
| User 56 | 10 | 83.77 | 81.01 | 82.17 |
| User 58 | 10 | 70.24 | 62.88 | 62.88 |
| User 62 | 5 | 65.73 | 64.46 | 68.90 |
| User 64 | 5 | 75.08 | 74.32 | 78.76 |
| User 65 | 5 | 72.55 | 71.69 | 74.59 |
| User 67 | 5 | 82.52 | 82.23 | 86.26 |
| User 68 | 5 | 69.47 | 68.64 | 74.02 |
| User 69 | 10 | 67.81 | 62.69 | 69.37 |
| User 73 | 10 | 92.21 | 91.98 | 96.32 |
| User 75 | 10 | 69.37 | 67.91 | 71.91 |
| User 76 | 1 | 100.00 | 100.00 | 100.00 |
| User 78 | 10 | 71.17 | 69.95 | 73.76 |
| User 80 | 5 | 59.38 | 62.02 | 62.02 |
| User 81 | 10 | 56.64 | 55.10 | 58.29 |
| User 82 | 5 | 88.36 | 88.13 | 92.61 |
| User 84 | 5 | 66.55 | 65.66 | 70.71 |
| User 85 | 5 | 71.27 | 70.19 | 75.30 |
| User 86 | 10 | 87.95 | 85.71 | 87.50 |
| User 87 | 1 | 100.00 | 100.00 | 100.00 |
| User 89 | 10 | 84.22 | 81.53 | 87.70 |
| User 91 | 5 | 89.57 | 84.11 | 86.75 |
| User 92 | 10 | 87.49 | 88.70 | 90.87 |
| User 96 | 5 | 81.28 | 58.07 | 60.43 |
| User 97 | 10 | 92.38 | 90.76 | 90.76 |
| User 98 | 10 | 74.46 | 55.00 | 55.00 |
| User 101 | 5 | 88.86 | 88.76 | 95.35 |
| User 102 | 10 | 70.39 | 66.28 | 69.52 |
| User 104 | 1 | 100.00 | 100.00 | 100.00 |
| User 105 | 10 | 61.24 | 55.93 | 57.22 |
| User 106 | 1 | 100.00 | 100.00 | 100.00 |
| User 107 | 10 | 85.53 | 80.00 | 80.00 |
| User 108 | 10 | 86.82 | 71.13 | 74.23 |
| User 110 | 10 | 98.65 | 94.59 | 95.50 |
| User 111 | 10 | 76.70 | 76.10 | 81.71 |
| User 112 | 5 | 79.95 | 80.13 | 86.19 |
| User 114 | 5 | 97.78 | 100.00 | 100.00 |
| User 115 | 5 | 97.81 | 97.53 | 98.46 |
| User 117 | 10 | 96.27 | 91.80 | 91.80 |
| User 125 | 5 | 64.02 | 62.54 | 66.83 |
| User 126 | 5 | 72.81 | 72.02 | 75.99 |
| User 128 | 1 | 60.41 | 59.45 | 63.44 |
| User 129 | 10 | 69.46 | 65.16 | 71.03 |
| User 136 | 1 | 100.00 | 100.00 | 100.00 |
| User 138 | 5 | 86.57 | 81.90 | 84.66 |
| User 139 | 10 | 75.86 | 70.23 | 71.76 |
| User 141 | 5 | 82.19 | 81.78 | 86.33 |
| User 144 | 10 | 84.97 | 83.74 | 89.61 |
| User 153 | 5 | 67.89 | 64.19 | 67.58 |
| User 154 | 10 | 80.77 | 78.76 | 79.15 |
| User 161 | 5 | 81.63 | 76.52 | 76.52 |
| User 163 | 5 | 77.65 | 76.65 | 79.76 |
| User 167 | 1 | 71.69 | 70.85 | 75.26 |
| User 170 | 10 | 87.25 | 86.91 | 89.55 |
| User 174 | 10 | 97.52 | 97.53 | 98.77 |
| User 175 | 10 | 69.07 | 60.00 | 61.67 |
| User 179 | 5 | 61.57 | 60.39 | 64.06 |
| **Average** | | **80.18%** | **77.39%** | **80.14%** |

<p align="left">
  <img src="figures/mode_accuracy_1.svg" width="500" />
</p>

</details>



<details>
  <summary><b>Gossip learning</b> - bond dimension 3, local dimension 9 </summary>

| User ID | Epochs | Train Acc (%) | Test Acc (%) |
| :--- | :--- | :--- | :--- |
| User 10 | 1 | 82.45 | 82.20 |
| User 20 | 1 | 82.18 | 81.48 |
| User 21 | 10 | 90.70 | 90.34 |
| User 52 | 1 | 61.79 | 61.61 |
| User 53 | 10 | 75.53 | 65.00 |
| User 56 | 5 | 70.94 | 69.38 |
| User 58 | 1 | 63.46 | 64.19 |
| User 62 | 1 | 69.79 | 69.43 |
| User 64 | 1 | 68.89 | 68.61 |
| User 65 | 1 | 71.37 | 71.13 |
| User 67 | 1 | 71.55 | 71.69 |
| User 68 | 1 | 64.02 | 64.24 |
| User 69 | 10 | 60.66 | 60.07 |
| User 73 | 5 | 92.80 | 93.02 |
| User 75 | 5 | 67.64 | 68.68 |
| User 76 | 1 | 100.00 | 100.00 |
| User 78 | 5 | 70.73 | 70.03 |
| User 80 | 5 | 54.10 | 60.47 |
| User 81 | 5 | 51.49 | 51.27 |
| User 82 | 1 | 85.54 | 85.69 |
| User 84 | 1 | 62.89 | 62.67 |
| User 85 | 1 | 66.29 | 65.91 |
| User 86 | 3 | 86.83 | 89.29 |
| User 87 | 1 | 100.00 | 100.00 |
| User 89 | 5 | 85.43 | 88.21 |
| User 91 | 1 | 70.86 | 69.54 |
| User 92 | 5 | 82.28 | 86.09 |
| User 96 | 1 | 81.90 | 72.17 |
| User 97 | 1 | 91.31 | 90.43 |
| User 98 | 5 | 60.71 | 55.71 |
| User 101 | 10 | 90.21 | 85.66 |
| User 102 | 10 | 62.51 | 61.54 |
| User 104 | 1 | 100.00 | 100.00 |
| User 105 | 5 | 58.01 | 58.25 |
| User 106 | 1 | 100.00 | 100.00 |
| User 107 | 5 | 56.60 | 55.00 |
| User 108 | 10 | 73.90 | 70.10 |
| User 110 | 5 | 98.87 | 99.10 |
| User 111 | 10 | 71.31 | 71.05 |
| User 112 | 1 | 82.04 | 82.23 |
| User 114 | 10 | 66.67 | 83.33 |
| User 115 | 1 | 96.32 | 96.57 |
| User 117 | 5 | 87.14 | 80.33 |
| User 125 | 1 | 54.53 | 54.38 |
| User 126 | 1 | 62.59 | 62.88 |
| User 128 | 1 | 62.58 | 62.88 |
| User 129 | 10 | 62.76 | 63.08 |
| User 136 | 1 | 100.00 | 100.00 |
| User 138 | 20 | 86.11 | 86.20 |
| User 139 | 10 | 58.21 | 58.02 |
| User 141 | 1 | 79.12 | 78.82 |
| User 144 | 5 | 80.34 | 80.00 |
| User 153 | 1 | 63.26 | 63.93 |
| User 154 | 5 | 69.81 | 70.66 |
| User 161 | 5 | 74.62 | 75.76 |
| User 163 | 1 | 73.09 | 73.06 |
| User 167 | 1 | 63.62 | 63.21 |
| User 170 | 5 | 86.07 | 85.65 |
| User 174 | 5 | 89.44 | 93.83 |
| User 175 | 20 | 58.47 | 58.33 |
| User 179 | 1 | 57.54 | 57.75 |
| **Average** | | **74.92%** | **74.76%** |

<p align="left">
  <img src="figures/mode_accuracy_2.svg" width="500" />
</p>

</details>



