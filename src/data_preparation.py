import math
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter
from geopy.distance import geodesic
from sklearn.metrics import accuracy_score

def assign_trajectories(df, time_threshold_minutes=20):
    """
    Assign trajectory IDs based on time gaps between GPS points for each user.
    
    Returns
    -------
    - df: pd.DataFrame with a new column 'trajectory_id'
    """
    
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df = df.sort_values(['user_id', 'DateTime'])
    
    # Calculate the time difference between consecutive points for each user
    df['time_diff'] = df.groupby('user_id')['DateTime'].diff()
    df['time_diff_minutes'] = df['time_diff'].dt.total_seconds() / 60
    
    # Initialize trajectory_id
    df['trajectory_id'] = 0
    
    # Assign trajectory IDs based on time threshold
    for user_id in df['user_id'].unique():
        split_points = df.loc[df['user_id'] == user_id, 'time_diff_minutes'] >= time_threshold_minutes
        df.loc[df['user_id'] == user_id, 'trajectory_id'] = split_points.cumsum()
    
    # Drop intermediate columns
    df.drop(['time_diff', 'time_diff_minutes'], axis=1, inplace=True)
    
    return df

class DataPreparation:
    """
    A class for preparing trajectory data by calculating motion features.
    """
    def __init__(
        self,
        max_speed=500 / 3.6,
        max_acc=100,
        max_jerk=100
    ):
        self.max_speed = max_speed
        self.max_acc = max_acc
        self.max_jerk = max_jerk

    @staticmethod
    def _calculate_displacement(group):
        displacements = [
            geodesic(
                (group.iloc[i]['Latitude'], group.iloc[i]['Longitude']),
                (group.iloc[i + 1]['Latitude'], group.iloc[i + 1]['Longitude'])
            ).meters
            for i in range(len(group) - 1)
        ] + [0.0]
        group = group.copy()
        group['Displacement'] = displacements
        return group

    @staticmethod
    def _calculate_speed(group):
        time_deltas = (group['DateTime'].shift(-1) - group['DateTime']).dt.total_seconds()
        time_deltas = np.where(time_deltas == 0, 1, time_deltas)
        group = group.copy()
        group['Speed'] = group['Displacement'] / time_deltas
        return group

    @staticmethod
    def _calculate_acceleration(group):
        time_deltas = (group['DateTime'].shift(-1) - group['DateTime']).dt.total_seconds()
        time_deltas = np.where(time_deltas == 0, 1, time_deltas)
        group = group.copy()
        group['Acceleration'] = (group['Speed'].shift(-1) - group['Speed']) / time_deltas
        return group

    @staticmethod
    def _calculate_jerk(group):
        time_deltas = (group['DateTime'].shift(-1) - group['DateTime']).dt.total_seconds()
        time_deltas = np.where(time_deltas == 0, 1, time_deltas)
        group = group.copy()
        group['Jerk'] = (group['Acceleration'].shift(-1) - group['Acceleration']) / time_deltas
        return group

    @staticmethod
    def _calculate_turn(group):
        group = group.copy()
        group['Turn'] = np.nan
        for i in range(1, len(group) - 1):
            A = (
                group.iloc[i]['Longitude'] - group.iloc[i - 1]['Longitude'],
                group.iloc[i]['Latitude'] - group.iloc[i - 1]['Latitude']
            )
            B = (
                group.iloc[i + 1]['Longitude'] - group.iloc[i]['Longitude'],
                group.iloc[i + 1]['Latitude'] - group.iloc[i]['Latitude']
            )

            mag_A = np.sqrt(A[0]**2 + A[1]**2)
            mag_B = np.sqrt(B[0]**2 + B[1]**2)

            dot_product = A[0]*B[0] + A[1]*B[1]
            
            # In case division by zero
            if mag_A == 0 or mag_B == 0:
                Turn = 0
            else:
                cos_Turn = dot_product / (mag_A * mag_B)
                cos_Turn = max(min(cos_Turn, 1), -1) 
                Turn = np.arccos(cos_Turn) * (180 / np.pi)

            group.iloc[i, group.columns.get_loc('Turn')] = Turn
        return group
    
    @staticmethod
    def _remove_first_last(group):
        if len(group) > 2:
            return group.iloc[1:-1]
        else:
            return group.iloc[0:0]

    def process(self, df, syn = False):
        df = df.copy()

        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df = df.sort_values(['user_id','trajectory_id', 'DateTime'])

        # Feature computation
        print("---Calculating displacement feature...")
        df = df.groupby('trajectory_id', group_keys=False).apply(self._calculate_displacement)
        
        print("---Calculating speed feature...")
        df = df.groupby('trajectory_id', group_keys=False).apply(self._calculate_speed)
        df['Speed'] = df['Speed'].fillna(0)

        print("---Calculating acceleration feature...")
        df = df.groupby('trajectory_id', group_keys=False).apply(self._calculate_acceleration)
        df['Acceleration'] = df['Acceleration'].fillna(0)

        print("---Calculating jerk feature...")
        df = df.groupby('trajectory_id', group_keys=False).apply(self._calculate_jerk)
        df['Jerk'] = df['Jerk'].fillna(0)

        print("---Calculating turn feature...")
        df = df.groupby('trajectory_id', group_keys=False).apply(self._calculate_turn)

        # Delete the first and last point for each trajectory because of feature calculation
        df = df.groupby('trajectory_id', group_keys=False).apply(self._remove_first_last)

        # Physical filtering
        df = df[df['Speed'].abs() <= self.max_speed]
        df = df[df['Acceleration'].abs() <= self.max_acc]
        df = df[df['Jerk'].abs() <= self.max_jerk]

        cols = ['user_id',*(['syn'] if syn else []),'trajectory_id', 'DateTime', 'Latitude', 
                'Longitude', 'Altitude', 'Displacement', 'Speed', 'Acceleration', 'Jerk', 'Turn', 'label'
        ]
        df = df[cols]

        return df.reset_index(drop=True)

def timeseries_dataset(df, time_window_size, group_cols='trajectory_id'):
    """
    Build time-series dataset using past time stamp steps.
    Current row corresponds to t0 (last step in window).

    Returns
    -------
    - df_out : (pandas.DataFrame) Original df with concatenated temporal features
    """

    df = df.sort_values(["user_id", "trajectory_id", "DateTime"])
    if time_window_size < 1:
        raise ValueError("Time window size must be >= 1")

    features = ['Speed', 'Acceleration', 'Jerk', 'Turn']

    for feat in tqdm(features, desc="-----Adding time window of previous motion features..."):
        df[f"{feat}_t0"] = df[feat]

        # past (t-1 ... t-tau)
        for t in range(1, time_window_size):
            df[f"{feat}_t-{t}"] = (
                df.groupby(group_cols)[feat]
                  .shift(t)
            )

    return df.reset_index(drop=True).dropna()

def add_one_hot(df, label_col="label"):

    labels=("bike", "bus", "driving", "train", "walk")
    df = df.copy()
    df[label_col] = pd.Categorical(df[label_col], categories=labels)
    df = pd.concat([df, pd.get_dummies(df[label_col], prefix=label_col, dtype=int)],axis=1)

    return df

def add_sub_user_id(df, target=25000, user_col="user_id", sub_user_col="sub_user_id", shuffle=False, random_state=42):
    """
    Add a globally unique sub-user ID so that each sub-user
    has approximately `target` observations.

    """

    df_out = df.copy()

    # Optional shuffle within each user
    if shuffle:
        df_out = (
            df_out.groupby(user_col, group_keys=False)
                  .apply(lambda x: x.sample(frac=1, random_state=random_state))
                  .reset_index(drop=True)
        )

    # Local sub-user index within each original user
    df_out["_local_sub"] = (
        df_out.groupby(user_col)
              .cumcount()
              .floordiv(target)
    )

    # Compute global offsets for uniqueness
    user_offsets = (
        df_out.groupby(user_col)["_local_sub"]
              .max()
              .add(1)          # number of sub-users per user
              .cumsum()
              .shift(fill_value=0)
    )

    # Global unique sub-user ID (start from 1)
    df_out[sub_user_col] = (
        df_out[user_col].map(user_offsets)
        + df_out["_local_sub"]
        + 1
    )

    # Cleanup
    df_out.drop(columns="_local_sub", inplace=True)

    return df_out

def postprocess(df,y="y_pred",traj_col="trajectory_id",s=9,thd=0.7,max_iter=10):
    """
    Iterative temporal smoothing within each trajectory.

    Parameters
    ----------
    - y : (str) Column name of predicted labels
    - traj_col : (str) Trajectory identifier
    - s : (int) Number of points before and after (window size = 2s+1)

    Returns
    ----------
    - df_out : (pd.DataFrame) With smoothed labels in `y_post`
    """

    threshold = math.ceil(thd * (2*s + 1))

    df_out = df.copy()

    def smooth_one_trajectory(trajectory):
        trajectory = trajectory.copy()
        n = len(trajectory)

        for _ in range(max_iter):
            changed = False
            new_trajectory = trajectory.copy()

            for i in range(n):
                left = max(0, i - s)
                right = min(n, i + s + 1)

                window = trajectory[left:right]
                counts = Counter(window)

                label_max, cnt_max = counts.most_common(1)[0]

                if cnt_max >= threshold and label_max != trajectory.iloc[i]:
                    new_trajectory.iloc[i] = label_max
                    changed = True

            if not changed:
                break

        return new_trajectory

    # Apply per trajectory
    df_out["y_post"] = df_out.groupby(traj_col, group_keys=False)[y].apply(smooth_one_trajectory).values

    acc_post = accuracy_score(df_out["label"], df_out["y_post"])
    print(f"\nAfter post-processing, the test accuracy is {acc_post:.4f}")

    return df_out, acc_post

def generate_synthetic_users(df, n_syn=1,lat_noise=0.0001,lon_noise=0.0001,time_shift_seconds=7200,random_state=42):
    """
    Generate synthetic users by perturbing their multiple trajectories.
    
    Expected columns:
    ['user_id','trajectory_id','DateTime','latitude','longitude','label']
    """

    df_syn_all = []
    users = df["user_id"].unique()
    rng = np.random.default_rng(random_state)

    for user in users:
        user_df = df[df["user_id"] == user]

        # Get this user's trajectory list
        traj_ids = user_df["trajectory_id"].unique()

        for s in range(n_syn):

            syn_user_records = []   # collect all trajectories for this synthetic user

            for traj in traj_ids:

                traj_df = user_df[user_df["trajectory_id"] == traj].copy()

                # 1. Apply lat/lon Gaussian noise 
                traj_df["Latitude"] += rng.normal(0, lat_noise, len(traj_df))
                traj_df["Longitude"] += rng.normal(0, lon_noise, len(traj_df))

                # 2. Shift timestamps (per trajectory, but preserves ordering)
                shift = rng.integers(0, time_shift_seconds)
                traj_df["DateTime"] = pd.to_datetime(traj_df["DateTime"])
                traj_df["DateTime"] += pd.to_timedelta(shift, "s")

                syn_user_records.append(traj_df)

            # Combine all trajectories for this synthetic user
            syn_user_df = pd.concat(syn_user_records)

            # 3. Assign synthetic user ID
            syn_user_df["user_id"] = user
            syn_user_df["syn"] = s+1   # synthetic user index

            df_syn_all.append(syn_user_df)

    # Combine all synthetic users
    df_syn_all = pd.concat(df_syn_all, ignore_index=True)
    return df_syn_all

def split_data(df, train_frac=0.8, shuffle=True, random_state=42):
    """
    Selects a user's data and splits into train/test sets.

    Return
    ----------
    - df_train (pd.DataFrame): Training subset.
    - df_test (pd.DataFrame): Testing subset.
    """
    df_local = df.copy()
    df_local = df_local.reset_index().rename(columns={'index': 'orig_idx'})
    
    # Shuffle if requested
    if shuffle:
        df_local = df_local.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    num_each = len(df_local)
    nTrain = int(train_frac * num_each)
    nTest  = num_each - nTrain
    
    # Split
    df_train = df_local.iloc[:nTrain].reset_index(drop=True)
    df_test  = df_local.iloc[nTrain:nTrain+nTest].reset_index(drop=True)
    
    return df_train, df_test

def forward_chaining_split(df_real_local, df_syn_local, n_splits=3, train_start_frac=0.4):
    """
    Forward chaining split for real and synthetic data simultaneously.
    
    Returns:
        List of tuples:
        (df_real_train, df_real_test,
         df_syn_train,  df_syn_test)
    """
    df_real_local = df_real_local.copy().reset_index().rename(columns={'index': 'orig_idx'})
    df_syn_local  = df_syn_local.copy().reset_index().rename(columns={'index': 'orig_idx'})

    n_real = len(df_real_local)
    n_syn  = len(df_syn_local)

    splits = []

    # Precompute test lengths
    test_len_real = math.floor(n_real * (1 - train_start_frac) / n_splits)
    test_len_syn  = math.floor(n_syn  * (1 - train_start_frac) / n_splits)

    start_train_real = math.floor(n_real * train_start_frac)
    start_train_syn  = math.floor(n_syn  * train_start_frac)

    for i in range(n_splits):

        train_end_real = start_train_real + i * test_len_real
        train_end_syn  = start_train_syn  + i * test_len_syn

        # Stop if exceeding
        if train_end_real + test_len_real > n_real:
            break
        if train_end_syn + test_len_syn > n_syn:
            break

        df_real_train = df_real_local.iloc[:train_end_real].reset_index(drop=True)
        df_real_test  = df_real_local.iloc[train_end_real:train_end_real + test_len_real].reset_index(drop=True)

        df_syn_train  = df_syn_local.iloc[:train_end_syn].reset_index(drop=True)
        df_syn_test   = df_syn_local.iloc[train_end_syn:train_end_syn + test_len_syn].reset_index(drop=True)

        splits.append((
            df_real_train, df_real_test,
            df_syn_train, df_syn_test
        ))

    return splits