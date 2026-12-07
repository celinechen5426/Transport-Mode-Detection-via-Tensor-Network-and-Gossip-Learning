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

| Model | Configuration | Train Acc | Test Acc |
|-------|---------------|-----------|----------|
| SVM | Regularization: 4 | 72.17% | 70.93% |
| Decision Tree | Max. depth of tree: 8 | 78.88% | 71.23% |
| Random Forest | No. of trees: 85 | 79.39% | 72.51% |
| MLP | Hidden layer size: (100,) | 67.22% | 65.93% |
| **TN** | Bond dimension: 9 | 80.18% | 77.39% (**80.14%**†) |
| **TN-GL** | Bond dimension: 9 | 80.88% | 78.27% (**81.28%**†) |

† After post-processing smoothing.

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


## Experiments

<details>
  <summary><b>Train locally</b> - bond dimension 3 </summary>

| User ID | Train Acc (%) | Test Acc (%) | Post-Test Acc (%) |
| :--- | :--- | :--- | :--- |
| User 10 | 81.14 | 80.93 | 82.31 |
| User 20 | 76.17 | 75.96 | 80.51 |
| User 21 | 89.23 | 91.39 | 92.23 |
| User 52 | 57.42 | 57.68 | 61.54 |
| User 53 | 80.59 | 78.33 | 78.33 |
| User 56 | 60.35 | 57.36 | 57.36 |
| User 58 | 65.32 | 65.94 | 69.43 |
| User 62 | 62.36 | 61.95 | 65.90 |
| User 64 | 74.28 | 73.32 | 77.68 |
| User 65 | 69.68 | 69.42 | 72.32 |
| User 67 | 80.10 | 80.47 | 83.74 |
| User 68 | 61.69 | 61.40 | 65.58 |
| User 69 | 54.84 | 56.38 | 60.55 |
| User 73 | 89.00 | 89.81 | 95.14 |
| User 75 | 67.45 | 69.31 | 72.96 |
| User 76 | 100.00 | 100.00 | 100.00 |
| User 78 | 67.38 | 67.66 | 70.97 |
| User 80 | 55.66 | 62.79 | 63.57 |
| User 81 | 50.87 | 51.41 | 53.21 |
| User 82 | 87.45 | 87.58 | 92.38 |
| User 84 | 66.95 | 66.98 | 71.05 |
| User 85 | 67.96 | 67.44 | 70.84 |
| User 86 | 83.71 | 84.82 | 85.71 |
| User 87 | 100.00 | 100.00 | 100.00 |
| User 89 | 83.35 | 79.75 | 85.15 |
| User 91 | 64.57 | 70.20 | 72.85 |
| User 92 | 82.93 | 85.65 | 90.00 |
| User 96 | 80.28 | 79.15 | 84.47 |
| User 97 | 84.35 | 86.14 | 86.14 |
| User 98 | 61.96 | 50.71 | 50.71 |
| User 101 | 85.56 | 83.72 | 89.53 |
| User 102 | 65.11 | 65.37 | 67.69 |
| User 104 | 100.00 | 100.00 | 100.00 |
| User 105 | 58.27 | 55.93 | 57.73 |
| User 106 | 100.00 | 100.00 | 100.00 |
| User 107 | 50.94 | 55.00 | 55.00 |
| User 108 | 77.26 | 67.01 | 69.07 |
| User 110 | 99.55 | 98.20 | 98.20 |
| User 111 | 73.91 | 73.81 | 79.52 |
| User 112 | 79.47 | 80.30 | 85.25 |
| User 114 | 97.78 | 100.00 | 100.00 |
| User 115 | 96.23 | 96.18 | 97.68 |
| User 117 | 84.23 | 83.61 | 83.61 |
| User 125 | 60.41 | 59.74 | 63.04 |
| User 126 | 71.16 | 71.49 | 74.91 |
| User 128 | 58.56 | 58.27 | 61.72 |
| User 129 | 60.40 | 60.64 | 66.38 |
| User 136 | 100.00 | 100.00 | 100.00 |
| User 138 | 81.81 | 77.61 | 80.67 |
| User 139 | 63.26 | 65.27 | 66.03 |
| User 141 | 79.94 | 79.73 | 84.52 |
| User 144 | 78.24 | 78.81 | 85.61 |
| User 153 | 64.35 | 62.68 | 65.07 |
| User 154 | 71.74 | 69.11 | 70.08 |
| User 161 | 77.27 | 71.97 | 71.97 |
| User 163 | 75.22 | 75.06 | 78.07 |
| User 167 | 68.16 | 67.54 | 71.67 |
| User 170 | 85.49 | 86.22 | 89.78 |
| User 174 | 88.20 | 86.42 | 88.89 |
| User 175 | 68.64 | 68.33 | 68.33 |
| User 179 | 59.67 | 59.33 | 62.12 |
| **Avg** | **75.21** | **74.87** | **77.46** |

</details>


<details>
  <summary><b>Train locally</b> - bond dimension 9 </summary>

| User ID | Train Acc (%) | Test Acc (%) | Post-Test Acc (%) |
| :--- | :--- | :--- | :--- |
| User 10 | 82.39 | 82.02 | 83.55 |
| User 20 | 78.32 | 77.64 | 83.00 |
| User 21 | 93.70 | 93.49 | 94.96 |
| User 52 | 58.50 | 57.41 | 61.50 |
| User 53 | 87.34 | 76.67 | 76.67 |
| User 56 | 83.77 | 81.01 | 82.17 |
| User 58 | 70.24 | 62.88 | 62.88 |
| User 62 | 65.73 | 64.46 | 68.90 |
| User 64 | 75.08 | 74.32 | 78.76 |
| User 65 | 72.55 | 71.69 | 74.59 |
| User 67 | 82.52 | 82.23 | 86.26 |
| User 68 | 69.47 | 68.64 | 74.02 |
| User 69 | 67.81 | 62.69 | 69.37 |
| User 73 | 92.21 | 91.98 | 96.32 |
| User 75 | 69.37 | 67.91 | 71.91 |
| User 76 | 100.00 | 100.00 | 100.00 |
| User 78 | 71.17 | 69.95 | 73.76 |
| User 80 | 59.38 | 62.02 | 62.02 |
| User 81 | 56.64 | 55.10 | 58.29 |
| User 82 | 88.36 | 88.13 | 92.61 |
| User 84 | 66.55 | 65.66 | 70.71 |
| User 85 | 71.27 | 70.19 | 75.30 |
| User 86 | 87.95 | 85.71 | 87.50 |
| User 87 | 100.00 | 100.00 | 100.00 |
| User 89 | 84.22 | 81.53 | 87.70 |
| User 91 | 89.57 | 84.11 | 86.75 |
| User 92 | 87.49 | 88.70 | 90.87 |
| User 96 | 81.28 | 58.07 | 60.43 |
| User 97 | 92.38 | 90.76 | 90.76 |
| User 98 | 74.46 | 55.00 | 55.00 |
| User 101 | 88.86 | 88.76 | 95.35 |
| User 102 | 70.39 | 66.28 | 69.52 |
| User 104 | 100.00 | 100.00 | 100.00 |
| User 105 | 61.24 | 55.93 | 57.22 |
| User 106 | 100.00 | 100.00 | 100.00 |
| User 107 | 85.53 | 80.00 | 80.00 |
| User 108 | 86.82 | 71.13 | 74.23 |
| User 110 | 98.65 | 94.59 | 95.50 |
| User 111 | 76.70 | 76.10 | 81.71 |
| User 112 | 79.95 | 80.13 | 86.19 |
| User 114 | 97.78 | 100.00 | 100.00 |
| User 115 | 97.81 | 97.53 | 98.46 |
| User 117 | 96.27 | 91.80 | 91.80 |
| User 125 | 64.02 | 62.54 | 66.83 |
| User 126 | 72.81 | 72.02 | 75.99 |
| User 128 | 60.41 | 59.45 | 63.44 |
| User 129 | 69.46 | 65.16 | 71.03 |
| User 136 | 100.00 | 100.00 | 100.00 |
| User 138 | 86.57 | 81.90 | 84.66 |
| User 139 | 75.86 | 70.23 | 71.76 |
| User 141 | 82.19 | 81.78 | 86.33 |
| User 144 | 84.97 | 83.74 | 89.61 |
| User 153 | 67.89 | 64.19 | 67.58 |
| User 154 | 80.77 | 78.76 | 79.15 |
| User 161 | 81.63 | 76.52 | 76.52 |
| User 163 | 77.65 | 76.65 | 79.76 |
| User 167 | 71.69 | 70.85 | 75.26 |
| User 170 | 87.25 | 86.91 | 89.55 |
| User 174 | 97.52 | 97.53 | 98.77 |
| User 175 | 69.07 | 60.00 | 61.67 |
| User 179 | 61.57 | 60.39 | 64.06 |
| **Avg** | **80.18** | **77.39** | **80.14** |

<p align="left">
  <img src="figures/mode_accuracy_1.svg" width="500" />
</p>

</details>



<details>
  <summary><b>Gossip learning</b> - bond dimension 9 </summary>

| User ID | Train Acc (%) | Test Acc (%) | Post-Test Acc (%) |
| :--- | :--- | :--- | :--- |
| User 10 | 81.69 | 81.16 | 82.78 |
| User 20 | 78.03 | 77.14 | 82.15 |
| User 21 | 94.01 | 95.59 | 97.27 |
| User 52 | 61.20 | 60.15 | 65.37 |
| User 53 | 83.97 | 68.33 | 68.33 |
| User 56 | 86.78 | 81.78 | 84.11 |
| User 58 | 70.68 | 64.63 | 65.94 |
| User 62 | 67.76 | 66.28 | 70.89 |
| User 64 | 75.71 | 75.20 | 79.07 |
| User 65 | 67.82 | 67.32 | 69.78 |
| User 67 | 82.07 | 81.84 | 85.79 |
| User 68 | 67.34 | 66.79 | 71.98 |
| User 69 | 70.13 | 67.22 | 73.54 |
| User 73 | 93.73 | 93.91 | 97.92 |
| User 75 | 67.64 | 65.03 | 69.24 |
| User 76 | 100.00 | 100.00 | 100.00 |
| User 78 | 72.70 | 71.17 | 75.43 |
| User 80 | 71.68 | 65.89 | 65.89 |
| User 81 | 56.80 | 55.62 | 59.47 |
| User 82 | 88.57 | 87.76 | 90.68 |
| User 84 | 66.75 | 66.39 | 71.90 |
| User 85 | 70.23 | 69.51 | 74.13 |
| User 86 | 84.38 | 82.14 | 87.50 |
| User 87 | 100.00 | 100.00 | 100.00 |
| User 89 | 86.06 | 85.32 | 90.53 |
| User 91 | 91.56 | 87.42 | 87.42 |
| User 92 | 88.80 | 91.30 | 93.04 |
| User 96 | 82.57 | 83.32 | 86.98 |
| User 97 | 94.12 | 91.75 | 92.41 |
| User 98 | 73.57 | 52.86 | 52.86 |
| User 101 | 91.47 | 87.98 | 94.96 |
| User 102 | 71.49 | 68.19 | 73.75 |
| User 104 | 100.00 | 96.92 | 96.92 |
| User 105 | 63.37 | 53.35 | 54.64 |
| User 106 | 100.00 | 100.00 | 100.00 |
| User 107 | 86.16 | 80.00 | 90.00 |
| User 108 | 88.63 | 74.23 | 79.38 |
| User 110 | 99.10 | 98.20 | 99.10 |
| User 111 | 78.79 | 77.90 | 83.62 |
| User 112 | 79.98 | 79.49 | 86.03 |
| User 114 | 95.56 | 100.00 | 100.00 |
| User 115 | 96.90 | 96.87 | 97.56 |
| User 117 | 96.68 | 90.16 | 90.16 |
| User 125 | 65.35 | 63.85 | 68.20 |
| User 126 | 70.89 | 70.73 | 74.83 |
| User 128 | 62.47 | 61.62 | 66.00 |
| User 129 | 71.18 | 63.57 | 69.19 |
| User 136 | 100.00 | 100.00 | 100.00 |
| User 138 | 88.18 | 83.74 | 87.12 |
| User 139 | 73.57 | 67.94 | 69.47 |
| User 141 | 77.21 | 76.50 | 80.08 |
| User 144 | 85.63 | 84.36 | 89.82 |
| User 153 | 67.52 | 66.65 | 70.38 |
| User 154 | 80.14 | 77.99 | 80.12 |
| User 161 | 86.93 | 81.82 | 81.82 |
| User 163 | 77.13 | 76.58 | 79.97 |
| User 167 | 70.58 | 69.71 | 73.71 |
| User 170 | 87.42 | 86.45 | 87.26 |
| User 174 | 97.20 | 97.53 | 98.77 |
| User 175 | 84.32 | 76.67 | 76.67 |
| User 179 | 63.36 | 62.35 | 66.21 |
| **Avg** | **80.88** | **78.27** | **81.28** |

<p align="left">
  <img src="figures/mode_accuracy_2.svg" width="500" />
</p>

</details>