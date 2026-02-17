<p align="center">
  <h1 align="center">🌐 TN-GL TMD</h1>
  <h3 align="center">Tensor Network with Gossip Learning Transport Mode Detection</h3>
</p>

---

**TN-GL TMD** performs decentralized gossip learning with tensor network for privacy-preserving and resilient transport mode detection. Each user employs a TN-based classifier to achieve lightweight and interpretable modeling of high-dimensional trajectory features. Decentralized gossip learning eliminates the need for a central server while alleviating challenges associated with non-IID data through peer-to-peer model exchange.

<p align="center">
  <img src="figures/framework.svg" width="600" />
</p>


## Main Function

<p align="center">
  <img src="figures/mainfunction.svg" width="500" />
</p>


## Helper Functions

<details>
  <summary><b>Data Preparation</b> — <code>src.data_preparation.py</code></summary>
  <ul>
    <li><code>assign_trajectories</code>: segment trajectories</li>
    <li><code>DataPreparation</code>: compute motion features</li>
    <li><code>timeseries_dataset</code>: include previous motion features</li>
    <li><code>postprocess</code>: smooth predictions to reduce fluctuations</li>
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



