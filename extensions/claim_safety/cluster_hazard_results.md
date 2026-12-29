# Cluster-handling simulations (nominal coverage 0.95). Note: in the main table the heavy-tailed LARGE-cluster row uses a noisy truth estimate; quote the precise re-check below.

```
                                                scenario   G  mean_n  true_case_rate  cluster_rate  naive  asplit_floor  asplit_ceil  one_per_cluster  cluster_level
                       independent harms (no clustering) 150     750          0.0100        0.0489  0.976         1.000        1.000            1.000          0.981
                        vulnerable clusters, v=2%, r=50% 150     750          0.0102        0.0192  0.819         1.000        1.000            1.000          1.000
                      vulnerable clusters, v=0.5%, r=50% 300    1500          0.0025        0.0047  0.747         1.000        1.000            1.000          1.000
                     harm grows with conversation length 150    1500          0.0129        0.0345  0.739         1.000        1.000            1.000          0.970
                       rare + long-conversation clusters 300    2998          0.0050        0.0077  0.653         1.000        1.000            1.000          1.000
                     harm concentrated in SMALL clusters 200    1822          0.0098        0.0757  0.948         1.000        1.000            0.984          0.970
harm concentrated in LARGE clusters (heavy-tailed sizes) 300    2737          0.0208        0.0216  0.567         0.756        0.856            1.000          0.955
```

```
true per-case rate 0.02056; true cluster-level rate 0.02131
seed 1: naive=0.568  deflate_k_down=0.854  deflate_k_up=0.948  cluster_level=0.956
seed 2: naive=0.570  deflate_k_down=0.858  deflate_k_up=0.950  cluster_level=0.956
seed 3: naive=0.566  deflate_k_down=0.854  deflate_k_up=0.946  cluster_level=0.953
```
