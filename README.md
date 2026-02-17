<p align="center">
  <h1 align="center">GL-TN TMD</h1>
  <h3 align="center">Gossip Learning with Tensor Network-Based Transport Mode Detection</h3>
</p>

---

**GL-TN TMD** performs decentralized gossip learning with tensor network for privacy-preserving and resilient transport mode detection. Each user employs a TN-based classifier to achieve lightweight and interpretable modeling of high-dimensional trajectory features. Decentralized gossip learning eliminates the need for a central server while alleviating challenges associated with non-IID data through peer-to-peer model exchange.

<p align="center">
  <img src="figures/framework.svg" width="800" />
</p>


## Key Results

<div align="center">

|                  | **Mathematics**<br>Erdős Overlap ↓ | **Kernel A100**<br>TriMul ↓ | **Kernel H100**<br>TriMul ↓ | **Algorithms**<br>AtCoder ↑ | **Biology**<br>Denoising ↑ |
|------------------|:----------------------------------:|:---------------------------:|:---------------------------:|:---------------------------:|:--------------------------:|
| Best Human       | 0.380927                           | 4531 μs                     | 1371 μs                     | 566,997                     | 0.64                       |
| Prev. Best AI    | 0.380924                           | —                           | —                           | 558,026                     | —                          |
| **TTT-Discover** | **0.380876**                       | **2198 μs**                 | **1161 μs**                 | **567,062**                 | **0.71**                   |

</div>

## Main Function

<!-- Full Horizontal Pipeline -->
<div style="display:flex; align-items:center; justify-content:center; gap:25px;">

  <!-- Process -->
  <div style="background:#f8fafc; padding:14px 18px; border-radius:14px; border:1.2px solid #c4b5fd; box-shadow:0 3px 8px rgba(0,0,0,0.05); text-align:center; width:180px;">
    <span style="font-size:15px; color:#6d28d9;"><b>Process Raw GPS Data</b></span><br>
    <span style="font-size:13px; color:#64748b;">Motion features</span>
  </div>

  <!-- Arrow -->
  <div style="font-size:24px; color:#94a3b8;">
    ➜
  </div>

  <!-- Path A -->
  <div style="background:#f8fafc; padding:14px 18px; border-radius:14px; border:1.2px solid #6ee7b7; box-shadow:0 3px 8px rgba(0,0,0,0.05); text-align:center; width:180px;">
    <b style="font-size:13px; color:#047857;">PATH A</b><br>
    <span style="font-size:16px;">👤</span><br>
    <span style="font-size:15px; color:#065f46;"><b>Train Locally</b></span><br>
    <span style="font-size:13px; color:#64748b;">Per-user models</span>
  </div>

  <!-- VS -->
  <div style="font-size:16px; font-weight:600; color:#94a3b8;">
    VS
  </div>

  <!-- Path B -->
  <div style="background:#f8fafc; padding:14px 18px; border-radius:14px; border:1.2px solid #fdba74; box-shadow:0 3px 8px rgba(0,0,0,0.05); text-align:center; width:180px;">
    <b style="font-size:13px; color:#c2410c;">PATH B</b><br>
    <span style="font-size:16px;">💬</span><br>
    <span style="font-size:15px; color:#9a3412;"><b>Gossip Learning</b></span><br>
    <span style="font-size:13px; color:#64748b;">Distributed simulation</span>
  </div>

</div>


## Helper Functions

<details>
  <summary><b>Data Preparation</b> — <code>data_preparation.py</code></summary>
  <ul>
    <li><code>assign_trajectories</code>: segment trajectories</li>
    <li><code>DataPreparation</code>: compute motion features</li>
    <li><code>timeseries_dataset</code>: include previous motion features</li>
    <li><code>postprocess</code>: smooth predictions to reduce fluctuations</li>
    <li><code>generate_synthetic_users</code>: create synthetic trajectories by adding Gaussian noise (latitude, longitude)</li>
  </ul>
</details>

<details>
  <summary><b>Tensor Network Multiclassification</b> — <code>tn_classification.py</code></summary>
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
  <summary><b>Gossip Learning Communication</b> — <code>gl_communication.py</code></summary>
  <ul>
    <li><code>GLNode</code>: represents a real or synthetic user, storing the model and performing updates</li>
    <li><code>run_gossip_simulation</code>: simulate gossip learning among spatiotemporally proximate users</li>
    <li><code>gossip_evaluation</code>: measure gossip learning performance</li>
  </ul>
</details>



<details>
<p align="center">
  <img src="assets/erdos.png" width="800">
</p>

<div align="center">

| Task | Erdős Min. Overlap ↓ | Autocorr. (AC1) ↓ | Autocorr. (AC2) ↑ |
|------|:--------------------:|:-----------------:|:-----------------:|
| Best Human | 0.380927 | 1.50973 | 0.9015 |
| Prev. Best AI | 0.380924 | 1.50314 | 0.9610 |
| **TTT-Discover** | **0.380876** | **1.50287** | 0.9591 |

</div>






</details>

<details>
<summary><b>Kernel Engineering</b> — GPUMode TriMul competition for triangular matrix multiplication</summary>

<div align="center">

| Task | A100 ↓ | H100 ↓ | B200 ↓ | MI300x ↓ |
|------|:------:|:------:|:------:|:--------:|
| Best Human | 4531 μs | 1371 μs | 1005 μs | 2462 μs |
| **TTT-Discover** | **2198 μs** | **1161 μs** | **905 μs** | **1596 μs** |

</div>

</details>

<details>
<summary><b>Algorithm Engineering</b> — AtCoder Heuristic Contests on real-world optimization [<a href="https://atcoder.jp/contests/ahc039/submissions/72633477">AHC39</a>] [<a href="https://atcoder.jp/contests/ahc058/submissions/72633508">AHC58</a>]</summary>

<div align="center">

| Task | AHC39 (Geometry) ↑ | AHC58 (Scheduling) ↑ |
|------|:------------------:|:--------------------:|
| Best Human | 566,997 | 847,674,723 |
| Prev. Best AI | 558,026 | 848,373,282 |
| **TTT-Discover** | **567,062** | **848,414,228** |

</div>

</details>

<details>
<summary><b>Biology</b> — Single-cell RNA-seq denoising on OpenProblems benchmark</summary>

<div align="center">

| Task | PBMC ↑ | Tabula ↑ |
|------|:------:|:--------:|
| Best Human | 0.64 | 0.64 |
| **TTT-Discover** | **0.71** | **0.73** |

</div>

</details>

## Acknowledgments

This work builds on several outstanding projects and communities:

- **[GPU Mode](https://github.com/gpu-mode)** — Community for GPU kernel optimization and the TriMul competition
- **[ALE-Bench](https://github.com/PLACEHOLDER)** — AtCoder-based benchmark for LLM evaluation
- **[AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)** — DeepMind's evolutionary coding agent
- **[OpenEvolve](https://github.com/codelion/openevolve)** — Open-source implementation of AlphaEvolve
- **[Tinker](https://github.com/PLACEHOLDER)** — LLM training recipes and RL framework

## Citation

```bibtex
@article{ttt-discover2026,
  title   = {Learning to Discover at Test Time},
  author  = {Yuksekgonul, Mert and Koceja, Daniel and Li, Xinhao 
             and Bianchi, Federico and McCaleb, Jed and Wang, Xiaolong 
             and Kautz, Jan and Choi, Yejin and Zou, James 
             and Guestrin, Carlos and Sun, Yu},
  journal = {arXiv preprint arXiv:2601.16175},
  year    = {2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

