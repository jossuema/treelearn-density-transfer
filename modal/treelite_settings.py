"""The TreeLite3D settings scored in this study, exactly as they were run.

TreeLite3D (Rizaldy et al., 2026) groups points whose predicted centres (each point
moved by its predicted offset) lie within cluster_thresh * voxel_size of each other
(voxel_size is 0.05 m), keeps the proposals
with more than cluster_propose_points points and drops the clusters below
cluster_min_points. Its released values are 1, 100 and 50.

Each value below is the --options string that was passed to its tester (tools/test.py),
copied from the logs of the sweep of 19 September 2026, with TreeLite3D at commit
COMMIT. A setting tN keeps the released proposal and cluster sizes; tN_pM sets the
proposal size to M and, in every case, the minimum cluster size to M / 2.

The released setting is t1. The setting chosen over the 22 plots, and also by every
leave-one-plot-out fold, is t4_p30.
"""

# TreeLite3D's repository at the time of the runs; run_treelite.py pins the same commit.
COMMIT = "4035bde43b86b0b08199739f5640b761f2f99b3a"

RELEASED = "t1"
CHOSEN = "t4_p30"

SETTINGS = {
    # clustering radius only, released sizes (proposals > 100 points, clusters >= 50)
    "t1": "model.cluster_thresh=1",
    "t2": "model.cluster_thresh=2",
    "t3": "model.cluster_thresh=3",
    "t4": "model.cluster_thresh=4",
    "t5": "model.cluster_thresh=5",
    "t6": "model.cluster_thresh=6",
    "t8": "model.cluster_thresh=8",
    "t10": "model.cluster_thresh=10",
    # radius and sizes
    "t3_p12": "model.cluster_thresh=3 model.cluster_propose_points=12 model.cluster_min_points=6",
    "t4_p12": "model.cluster_thresh=4 model.cluster_propose_points=12 model.cluster_min_points=6",
    "t5_p12": "model.cluster_thresh=5 model.cluster_propose_points=12 model.cluster_min_points=6",
    "t6_p12": "model.cluster_thresh=6 model.cluster_propose_points=12 model.cluster_min_points=6",
    "t4_p20": "model.cluster_thresh=4 model.cluster_propose_points=20 model.cluster_min_points=10",
    "t5_p20": "model.cluster_thresh=5 model.cluster_propose_points=20 model.cluster_min_points=10",
    "t6_p20": "model.cluster_thresh=6 model.cluster_propose_points=20 model.cluster_min_points=10",
    "t3_p30": "model.cluster_thresh=3 model.cluster_propose_points=30 model.cluster_min_points=15",
    "t4_p30": "model.cluster_thresh=4 model.cluster_propose_points=30 model.cluster_min_points=15",
    "t5_p30": "model.cluster_thresh=5 model.cluster_propose_points=30 model.cluster_min_points=15",
    "t6_p30": "model.cluster_thresh=6 model.cluster_propose_points=30 model.cluster_min_points=15",
    "t8_p30": "model.cluster_thresh=8 model.cluster_propose_points=30 model.cluster_min_points=15",
    "t4_p50": "model.cluster_thresh=4 model.cluster_propose_points=50 model.cluster_min_points=25",
    "t5_p50": "model.cluster_thresh=5 model.cluster_propose_points=50 model.cluster_min_points=25",
    "t6_p50": "model.cluster_thresh=6 model.cluster_propose_points=50 model.cluster_min_points=25",
}
