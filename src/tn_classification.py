import numpy as onp
import tensornetwork as tn
tn.set_default_backend("jax")     # different backends are possible, see the tensornetwork documentation guide
import jax
jax.config.update('jax_enable_x64', True) # enable 64-bit precision
import jax.numpy as np
from jax import grad, random, jit
from sklearn.metrics import accuracy_score, confusion_matrix
from jax.example_libraries import optimizers 
from math import comb
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import time
import os

cols = [
    'Speed_t-2','Acceleration_t-2','Jerk_t-2','Turn_t-2',
    'Speed_t-1','Acceleration_t-1','Jerk_t-1','Turn_t-1',
    'Speed_t0','Acceleration_t0','Jerk_t0','Turn_t0'
] 

class FeatureMap:
    """
    Generalized high-dimensional feature map.
    """

    def __init__(self, d=6, time_window_size=3):
        self.d = d
        self.time_window_size = time_window_size
        self.featureVars = ['Speed', 'Acceleration', 'Jerk', 'Turn']
        self.eps = np.finfo(float).eps
        self.fitted = False

    # FIT: compute normalization parameters (TRAIN ONLY)
    def fit(self, T):
        """
        Parameters
        ----------
        T : np.ndarray
            Shape (n_samples, n_features)
        """
        processed_cols = []

        for i, v in enumerate(self.featureVars * self.time_window_size):
            x = T[:, i].astype(float)

            if v in ['Acceleration', 'Jerk']:
                x = np.abs(x)
                x = x - x.min() + 1e-3
            else:
                x = x - x.min() + 1

            x_log = np.log(x)

            col_min = x_log.min()
            col_max = x_log.max()

            processed_cols.append((col_min, col_max))

        # store per-feature normalization stats
        self.col_min = np.array([m for m, _ in processed_cols])
        self.col_max = np.array([M for _, M in processed_cols])

        self.fitted = True

    # TRANSFORM: apply feature mapping
    def transform(self, T):
        """
        Parameters
        ----------
        T : (np.ndarray) Shape (n_samples, n_features)

        Returns
        -------
        fvecs : (np.ndarray) Shape (n_samples, d, n_features)
        """
        if not self.fitted:
            raise RuntimeError("FeatureMap must be fitted before calling transform().")

        processed_cols = []

        for i, v in enumerate(self.featureVars * self.time_window_size):
            x = T[:, i].astype(float)

            if v in ['Acceleration', 'Jerk']:
                x = np.abs(x)
                x = x - x.min() + 1e-3
            else:
                x = x - x.min() + 1

            x_log = np.log(x)

            # FIXED normalization (from training)
            x_norm = (x_log - self.col_min[i]) / (
                self.col_max[i] - self.col_min[i] + self.eps
            )

            processed_cols.append(x_norm)

        X_proc = np.stack(processed_cols, axis=1)  # (n_samples, n_features)

        # High-dimensional MPO feature map
        theta = np.pi / 2 * X_proc
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        n_samples, n_features = X_proc.shape
        fvecs = np.zeros((n_samples, self.d, n_features))

        for s in range(self.d):
            coeff = np.sqrt(comb(self.d - 1, s))
            value = coeff * (cos_t ** (self.d - 1 - s)) * (sin_t ** s)
            fvecs = fvecs.at[:, s, :].set(value)
            
        return fvecs

def rand_anomdet_MPO(N, d, b, p, S, mean, std):
    """ 
    Function to make a random anomaly detection MPO for which the 
    topology of the network is given in figure 3 of ref [1].
    
    Parameters
    ----------
    N : (int) number of tensors in the matrix product operator
    d : (int) dimension of the local features in the feature vector
    b : (int) bond dimension between neighbouring tensors
    p : (int) MPO output leg dimension
    S : (int) number of out output legs -2 (for the boundaries)
    mean : (float64) mean for the random distribution
    std : (float64) standard deviation for the random distribution
            
    Return 
    ----------
    list of random tensors (numpy arrays) making up the MPO
    """
    
    MPO = [] 
    
    for i in range(N):       
        key = random.PRNGKey(i)
        
        if i == 0:
            MPO.append(mean + std*random.normal(key, shape=(d,b,p,1))) # adds left boundary tensor
        elif i == (N-1):                                              
            MPO.append(mean + std*random.normal(key, shape=(d,p,b))) # adds right boundary tensor
        elif i%S == 0: 
            MPO.append(mean + std*random.normal(key, shape=(d,b,p,b))) # adds a node to the list with 4 bonds
        else:
            MPO.append(mean + std*random.normal(key, shape=(d,b,b))) # adds a node to the list with 3 bonds          
    return MPO

@jit
def apply_MPO_to_fvec(fvec, MPO):
    """ 
    Function that applies our tensor network operator to a feature vector.
    The connected bonds are contracted with the tensor network function 
    ncon.
    
    Parameters
    ----------
    fvec : (numpy array) one single feature vector
    MPO : (list of numpy arrays) matrix product operator
            
    Return
    ----------
    new contracted MPS (list of numpy arrays) with dimensions of 
    the form of figure 6b in [1].
    """
    MPS = []  
               
    for i in range(len(MPO)): # we loop over all the tensors and contract them with ncon
        
        if len(np.shape(MPO[i])) == 3:
            MPS.append(tn.ncon([fvec[:,i], MPO[i]], [[1],[1,-1,-2]]))
        else: 
            MPS.append(tn.ncon([fvec[:,i], MPO[i]], [[1],[1,-1,-2,-3]]))
    return MPS

@jit
def reduce_MPS(MPS):
    """ 
    Reduces the size of the MPS by contracting every horizontal 
    (.1,...S-1) set of bonds (the tensors without any outgoing leg)
    as in Fig. 6c.
    
    Parameters
    ----------
    MPS : (list of numpy arrays) matrix product state
    
    Return
    ----------
    Red_MPS :(list of numpy arrays) size reduced matrix product state in which each tensor has an outgoing leg.
    
    """
    
    Red_MPS = []
    C = MPS[0]   # we start contracting from the left most tensor
    
    # loop over the bulk tensors
    for i in range(1,len(MPS)-1):
        
        # if the tensor has no outgoing leg we contract it
        if len(np.shape(MPS[i])) == 2: 
            C = tn.ncon([C,MPS[i]], [[1,-2,-3],[-1,1]]) 
        else:
            Red_MPS.append(C)
            C = MPS[i]
    Red_MPS.append(C) # C is still part of the bulk    
    
    # add right boundary tensor
    Red_MPS.append(MPS[len(MPS)-1])  
    
    return Red_MPS

@jit
def L2norm_MPS(MPS):
    """ 
    Fully contracts the squared  F 2 norm of an MPS
    Uses zig-zag contraction starting from the left as in figure 7 of [1]
        
    Parameters
    ----------
    MPS : (list of numpy arrays) matrix product state
        
    Return
    ----------
    P : (float64) F 2 norm value
    """
    
    # start contracting from the left boundary
    P = tn.ncon([MPS[0],MPS[0]], [[-1,1,2],[-2,1,2]])
    
    # contract the bulk tensors with zig-zag
    for i in range(1,len(MPS)-1):
        P = tn.ncon([P, MPS[i]], [[1, -3],[-1,-2,1]])
        P = tn.ncon([P, MPS[i]],[[-1,1,2],[-2,1,2]])
    
    # finally contract the right boundary tensor
    P = tn.ncon([P, MPS[len(MPS)-1]],[[1,-2],[-1,1]])
    P = tn.ncon([P, MPS[len(MPS)-1]],[[1,2],[1,2]])   
      
    return P

def decision_fun(eps, MPO, fvec):
    """
    Applies MPO to MPS and computes the anomaly decision value.
    
    Parameters
    ----------
    eps : (float64) decision radius
    MPO : (list of numpy arrays) tensors defining matrix product 
                                operator
    fvec : (numpy 1d array) feature vector
            
    Return
    ----------
    int 0 anomaly; int 1 normal instance
    """
    
    # compute the F 2 normal of MPO applied to the feature vector
    MPS = apply_MPO_to_fvec(fvec, MPO)
    red_MPS = reduce_MPS(MPS)
    dec_value = L2norm_MPS(red_MPS)
    
    if dec_value > eps: 
        return 1 
    
    else:
        return 0
    
@jit
def loss_function(MPO, fvec, y, pos_weight):
    """ 
    Computes the loss of a single training instance (without penalty).
    
    Parameters
    ----------
    MPO : (list of numpy arrays) matrix product operator
    fvec : (numpy array) feature vector for which to compute the loss 
    y : = 1 for positive, 0 for negative
    pos_weight : (float64): weight for positive samples
            
    Return
    ----------
    L : (float64) value of the weighted loss
    """
    
    mps = apply_MPO_to_fvec(fvec, MPO) 
    red_mps = reduce_MPS(mps)
    # L = (np.log(L2norm_MPS(red_mps))-1)**2
    # L = (L2norm_MPS(red_mps)-1)**2
    score = L2norm_MPS(red_mps)

    # Assign weight based on label
    w = pos_weight * y + (1.0 - y)

    return w * (score - y)**2
    
loss_gradient = jit(grad(loss_function))

@jit
def L2Norm_MPO(MPO):
    """ 
    Fully contracts the squared  F 2 norm of an MPO
    Uses zig-zag contraction starting from the left as in figure 7 of [1]
    Note: now we have some double bonds compared to the MPS contractor.

    Parameters
    ----------
    MPO : (list of numpy arrays) matrix product operator

    Return
    ----------
    P : (float64) F 2 norm value
    """
    
    # start contracting from the left boundary 
    P = tn.ncon([MPO[0],MPO[0]], [[1,-1,2,3],[1,-2,2,3]]) 
    
    # contract the bulk tensors with zig-zag
    for i in range(1,len(MPO)-1):
        if len(np.shape(MPO[i])) == 4:
            P = tn.ncon([P, MPO[i]], [[1, -4],[-2,-1,-3, 1]])
            P = tn.ncon([P, MPO[i]], [[-1,1,2,3],[1,-2,2,3]])
        else:
            P = tn.ncon([P, MPO[i]], [[1, -3],[-2,-1,1]])
            P = tn.ncon([P, MPO[i]],[[-1,1,2],[1,-2,2]])
    
    # finally contract the right boundary tensor
    P = tn.ncon([P, MPO[len(MPO)-1]],[[1,-3],[-1,-2,1]])
    P = tn.ncon([P, MPO[len(MPO)-1]],[[1,2,3],[1,2,3]]) 
    
    return P

@jit
def penalty(MPO):
    """
    Computes the penalty for a trivial MPO solution. 
    
    Parameters
    ----------
    MPO (list of numpy arrays) matrix product operator
    
    Return
    ----------
    value of ReLU[log(F2 norm MPO)] (float64)
    """
    return np.max(np.array([0.0, L2Norm_MPO(MPO)]))

penalty_gradient = jit(grad(penalty))

@jit
def sum_grads(gradient_a, gradient_b, batch_size):
    """
    function to average two gradients of the MPO in the batch
    
    Parameters
    ----------
    gradient_a (list of numpy arrays) 
    gradient_b (list of numpy arrays)
    batch_size (float64) 
            
    Return
    ----------
    newly averaged gradient_a (list of numpy arrays)
    """
    for j in range(len(gradient_a)):
        gradient_a[j] = gradient_a[j] + gradient_b[j]/batch_size
    return gradient_a

def batch_loss_and_gradient(MPO, fvecs, labels, alpha, pos_weight):
    """ 
    Computes the loss and gradient for a batch of feature vectors.
    
    Parameters
    ----------
    MPO : (list of numpy arrays) matrix product operator
    fvecs : (numpy array) batch of feature vectors
    alpha : (float64) hyperparameter for importance of penalty
    pos_weight : (float64): weight for positive samples
            
    Return
    ----------
    batch averaged loss : (float64)
    penalty : (float64)
    batch averaged gradient
       
    """
    Loss = 0
    Gradient = 0

    # run over the feature vectors and average the losses and gradients
    for i in range(len(fvecs)):
        # Positive samples (label=1) are pushed toward score≈1,
        # negative samples (label=0) are pushed toward score≈0
        Loss += loss_function(MPO, fvecs[i], labels[i], pos_weight)

        g = loss_gradient(MPO, fvecs[i], labels[i], pos_weight)
        if i == 0:
            Gradient = g
        else:
            # Accumulate and average gradients across the batch
            Gradient = sum_grads(Gradient, g, len(fvecs))

    # Return:
    # 1) batch-averaged loss
    # 2) penalty term to avoid trivial MPO solutions
    # 3) total gradient including penalty gradient scaled by 1/alpha
    return (
        Loss / len(fvecs),
        penalty(MPO),
        sum_grads(Gradient, penalty_gradient(MPO), 1 / alpha)
    )

def anomaly_detection(MPO, fvecs, eps):
    """
    Computes the predictions of the MPO applied to the feature vectors.
    
    Parameters
    ----------
    MPO : (list of numpy arrays) matrix product operator
    fvecs : (numpy array) feature vectors
    
    Return
    ----------
    numpy array of the prediction values
    """
    y_predict = []
    
    for i in range(len(fvecs)):
        y_predict.append(decision_fun(eps, MPO, fvecs[i]))
        
    return np.array(y_predict)

def myprint(msg, verbose=True):
    if verbose:
        print(msg)

def get_feature_fit(label, df_train_full, d=6, time_window_size=3):
    colname = f"label_{label}"
    df_train_pos = df_train_full[df_train_full[colname] == 1].reset_index(drop=True)
    T_train = df_train_pos[cols].to_numpy()
    feature_map = FeatureMap(d, time_window_size)
    feature_map.fit(T_train)
    return feature_map

def get_feature_maps(df, d=6, time_window_size=3):
    feature_maps = {}
    unique_labels = df["label"].unique()
    for label in unique_labels:
        feature_map = get_feature_fit(label, df, d, time_window_size)
        feature_maps[label] = feature_map
    return feature_maps

def train_label(label, df_train_full, train_args, MPO_models={}, feature_map=None, verbose=True):
    t_start = time.perf_counter()
    # ini MPO
    mpo_ini = train_args["mpo_ini"]
    train_setup = train_args["train_setup"]
    d, b, p, S, mean, std, time_window_size = mpo_ini
    alpha, num_epochs, batch_size, step_size, print_perform_every = train_setup
    colname = f"label_{label}"

    # Create one-vs-all training data
    T_train = df_train_full[cols].to_numpy()
    y_train = np.array(df_train_full[colname]) 
    df_train_pos = df_train_full[df_train_full[colname] == 1].reset_index(drop=True)
    pos_weight = (len(df_train_full)-len(df_train_pos)) / max(len(df_train_pos), 1) # for imbalanced classes
    pos_weight = 1 if pos_weight == 0 else pos_weight
    print(f"\nTraining classifier for label: {label} ({100*len(df_train_pos)/len(df_train_full):.2f}%)")
    print(f"{len(df_train_pos)} positive samples, {len(df_train_full)-len(df_train_pos)} negative samples")
    
    # Feature mapping
    feature_map = FeatureMap(d, time_window_size)
    feature_map.fit(T_train)
    f_vecs = feature_map.transform(T_train)
    
    # Create mini-batches
    num_samples = len(f_vecs)
    num_batches = num_samples // batch_size
    if num_batches == 0:
        print(f"Skipping {label}: not enough samples.")
        if MPO_models.get(label) is None:
            return None, [], [], [], [], 0
        else:
            return MPO_models[label], [], [], [], [], 0

    # Initialization MPO
    if MPO_models.get(label) is not None:
        MPO = MPO_models[label]
    else:
        MPO = rand_anomdet_MPO(np.shape(f_vecs)[2], np.shape(f_vecs)[1], b, p, S, mean, std)
    alpha = np.finfo(float).eps
    opt_init, opt_update, get_params = optimizers.adam(step_size)
    opt_state = opt_init(MPO) 
    loss_list, pen_list, loss_total_list = [], [], []

    # Training loop for this label
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_pen  = 0.0
        rng = onp.random.default_rng(seed=42)
        perm = rng.permutation(num_samples)
        f_shuf = f_vecs[perm]
        y_shuf = y_train[perm]
        for i in range(num_batches):
            batch = f_shuf[i * batch_size : (i + 1) * batch_size]
            batch_y = y_shuf[i * batch_size : (i + 1) * batch_size]
            # update the MPO
            value, pen_value, grads = batch_loss_and_gradient(MPO, batch, batch_y, alpha, pos_weight)
            opt_state = opt_update(epoch, grads, opt_state) 
            MPO = get_params(opt_state) 
            epoch_loss += value
            epoch_pen  += pen_value
    
        epoch_loss /= (num_batches * 2 * pos_weight / (pos_weight + 1))
        epoch_pen  /= num_batches
    
        # Track metrics
        loss_list.append(epoch_loss)
        pen_list.append(epoch_pen)
        total_loss = epoch_loss + epoch_pen * alpha
        loss_total_list.append(total_loss)

        # Print the outcome of every epoch
        if epoch % print_perform_every == 0:
            y_pred_train = anomaly_detection(MPO, f_vecs, eps=0.5)
            cm = confusion_matrix(y_train, y_pred_train, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # recall
            tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0   # specificity
    
            myprint(f"Epoch {epoch+1}: train acc = {accuracy_score(y_train, y_pred_train):.4f}, "
                    f"TPR = {tpr:.4f}, "
                    f"TNR = {tnr:.4f}, "
                    f"epoch loss = {float(total_loss):.4f}", verbose)
    
    t_end = time.perf_counter()
    t_label = t_end - t_start
    myprint(f"Training model for this label completed in {t_label:.2f} seconds.", verbose)

    return MPO, feature_map, t_label

def roc_curve(MPO_user_models, df_train_full, label_scores_train):
    eps_list = np.linspace(0.0, 1.0, 50)
    labels = list(MPO_user_models.keys())
    
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["font.size"] = 15 
    
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    
    # Grayscale-friendly styles: Mix of black/gray tones and styles
    line_styles = ['-', '-', '-', '-', '-']
    markers = ['o', 's', '^', 'D', 'v']
    # colors = ["#D8D8D8","#A4A4A4", "#757575", "#424242", "#000000"]
    colors = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#E377C2"]

    for i, label in enumerate(labels):
        colname = f"label_{label}"
        y_train = np.array(df_train_full[colname]) 
        label_scores = label_scores_train[i]
        tpr_list, fpr_list = [], []
        
        for eps in eps_list:
            y_pred_train = (label_scores > eps).astype(int)
            cm = confusion_matrix(y_train, y_pred_train, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
            tpr_list.append(tpr)
            fpr_list.append(fpr)
        
        # Plot with distinct line style and marker
        ax.plot(fpr_list, tpr_list, 
                lw=2, 
                color=colors[i % len(colors)], 
                linestyle=line_styles[i % len(line_styles)],
                marker=markers[i % len(markers)],
                markevery=5, # Only show marker every 5 points so it's readable
                markersize=6,
                markerfacecolor='none',
                markeredgecolor=colors[i % len(colors)],
                markeredgewidth=1.5,
                label=f"{label}")
    
    # Baseline
    ax.plot([0, 1], [0, 1], linestyle="--", lw=1.5, color="#000000", alpha=0.4)
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("False Positive Rate", fontsize=18, fontweight='bold')
    ax.set_ylabel("True Positive Rate", fontsize=18, fontweight='bold')
    
    plt.title("ROC Curve Analysis", fontsize=18, pad=15, fontweight='bold')
    ax.legend(loc="lower right", frameon=False, fontsize=14) 
    ax.grid(True, linestyle=':', alpha=0.2, color='#000000')
    plt.tight_layout()

    # save_dir = "/Users/chenkejin/Documents/NUS 3+1+1 FYP/code/python"
    # file_name = f"Fig_roc.svg"
    # full_path = os.path.join(save_dir, file_name)
    # plt.savefig(full_path, format='svg')
    # print(f"Saved: {full_path}")
    plt.show()
    plt.close()

def score_distribution(MPO_user_models, df_train_full, label_scores_train):
    labels = list(MPO_user_models.keys())
    scores_pos, scores_neg = {}, {}
    
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["font.size"] = 15
    
    fig, ax_neg = plt.subplots(figsize=(8, 5), dpi=150)
    ax_pos = ax_neg.twinx() 
    
    line_styles = ['-', '-', '-', '-', '-']
    markers = ['o', 's', '^', 'D', 'v']
    # colors = ["#D8D8D8","#A4A4A4", "#757575", "#424242", "#000000"]
    colors = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#E377C2"]

    for i, label in enumerate(labels):
        label_scores = label_scores_train[i]
        mask_pos = df_train_full[f"label_{label}"] == 1
        scores_pos[label] = label_scores[mask_pos.values]
        scores_neg[label] = label_scores[~mask_pos.values]
        
        current_style = line_styles[i % len(line_styles)]
        
        # Positive (Solid or specific sub-user dash)
        data_pos = scores_pos[label]
        if len(data_pos) > 1:
            kde_pos = gaussian_kde(data_pos)
            x_pos = np.linspace(min(data_pos), max(data_pos), 400)
            # Added linestyle=current_style
            ax_pos.plot(x_pos, kde_pos(x_pos), color=colors[i % len(colors)], 
                        marker=markers[i % len(markers)],
                        markevery=20, 
                        markersize=6,
                        markerfacecolor='none',
                        markeredgecolor=colors[i % len(colors)],
                        markeredgewidth=1.5,
                        linestyle=current_style, linewidth=2, label=f"{label} (pos)")

        # Negative (Different dash pattern to distinguish from positive)
        data_neg = scores_neg[label]
        if len(data_neg) > 1:   
            kde_neg = gaussian_kde(data_neg)
            x_neg = np.linspace(min(data_neg), max(data_neg), 400)
            # Using a very distinct thin dash for negative across all users
            ax_neg.plot(x_neg, kde_neg(x_neg), color=colors[i % len(colors)], 
                         linestyle=(0, (1, 1)), linewidth=2, label=f"{label} (neg)")
                         
    # Axis lines
    spine_color = "#000000" 
    for ax in [ax_neg, ax_pos]:
        ax.spines["top"].set_visible(False)
        for side in ["left", "right", "bottom"]:
            ax.spines[side].set_color(spine_color)
            ax.spines[side].set_linewidth(1.0)
        ax.tick_params(axis='both', colors=spine_color, labelsize=14)
    
    # Headers
    ax_neg.set_xlabel("Predicted Score", color="#000000", fontsize=18, fontweight='bold')
    ax_neg.set_ylabel("Negative Density", color="#000000", fontsize=18, fontweight='bold')
    ax_pos.set_ylabel("Positive Density", color="#000000", fontsize=18, fontweight='bold')
    
    plt.title("Score Distribution: Positive vs Negative", fontsize=18, pad=15, fontweight='bold', color="#000000")
    
    lines_pos, labels_pos = ax_pos.get_legend_handles_labels()
    lines_neg, labels_neg = ax_neg.get_legend_handles_labels()
    ax_pos.legend(lines_neg + lines_pos, labels_neg + labels_pos, 
                  loc="upper right", frameon=False, fontsize=14)
    
    ax_neg.grid(True, linestyle='--', alpha=0.2, color='#000000')
    plt.tight_layout()
    
    # save_dir = "/Users/chenkejin/Documents/NUS 3+1+1 FYP/code/python"
    # file_name = f"Fig_distribution.svg"
    # full_path = os.path.join(save_dir, file_name)
    # plt.savefig(full_path, format='svg')
    # print(f"Saved: {full_path}")
    plt.show()
    plt.close()

def evaluate(df_full, MPO_user_models, feature_maps, purpose):
    """
    Evaluate OvA MPO classifiers on the training/testing set.

    Each training sample is evaluated by all label-specific MPOs.
    The predicted label is the one with the maximum absolute MPO score.

    Returns
    -------
    acc : (float) Overall training accuracy.
    label_acc : (dict) Per-label accuracy.
    label_scores : (np.ndarray) Array of shape (n_labels, n_samples) with MPO scores.
    y_pred : (np.ndarray) Predicted labels for all samples.
    """
    labels = list(MPO_user_models.keys())
    T = df_full[cols].to_numpy()

    # Compute scores for each MPO
    label_scores = []
    for label in labels:
        MPO = MPO_user_models[label]
        feature_map = feature_maps[label]
        f_vecs = feature_map.transform(T)
        scores = []
        for fvec in f_vecs:
            mps = apply_MPO_to_fvec(fvec, MPO)
            red_mps = reduce_MPS(mps)
            scores.append(L2norm_MPS(red_mps))
        label_scores.append(np.array(scores))

    label_scores = np.stack(label_scores)
    y_pred_index = np.argmax(np.abs(label_scores), axis=0)

    # Overall accuracy
    true_label_index = np.argmax(
        df_full[[f"label_{l}" for l in labels]].to_numpy(),
        axis=1
    )
    acc = np.mean(y_pred_index == true_label_index)
    print(f"\nOverall {purpose}ing classification accuracy: {acc:.4f}")

    # Per-label accuracy
    label_acc = {}
    for i, label in enumerate(labels):
        mask = true_label_index == i
        prop = np.mean(mask)

        acc_i = np.mean(y_pred_index[mask] == i)
        label_acc[label] = acc_i

        print(
            f"Label {label} ({prop*100:.2f}%): "
            f"accuracy = {acc_i:.4f}"
        )
    
    y_pred = [labels[i] for i in y_pred_index]

    return acc, label_acc, label_scores, y_pred
