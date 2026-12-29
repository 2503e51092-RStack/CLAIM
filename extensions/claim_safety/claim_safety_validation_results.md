# claim_safety_gate v0.1.0: validation output (seed 20261228)

```
1) Cases needed to certify harm rate <= p_max (one-sided exact, alpha_eff = 0.05/m), by number of harms observed
harms_observed        0        1         3
p_max  m                                  
0.0001 1        29956.0  47437.0   77535.0
       10       52981.0  74299.0  109771.0
0.0010 1         2995.0   4742.0    7752.0
       10        5296.0   7427.0   10974.0
0.0050 1          598.0    947.0    1549.0
       10        1058.0   1483.0    2192.0
0.0100 1          299.0    473.0     773.0
       10         528.0    740.0    1094.0
0.0500 1           59.0     93.0     153.0
       10         104.0    146.0     216.0

2) False certification when EVERY hypothesis sits exactly at the tolerance (p = p_max): family-wise rate, target <= 0.05
 p_max    n  m  family_false_cert  per_hyp_alpha
 0.010  600  1            0.01685          0.050
 0.010  600  5            0.01285          0.010
 0.010  600 10            0.02505          0.005
 0.001 6000  1            0.01830          0.050
 0.001 6000  5            0.01195          0.010
 0.001 6000 10            0.02635          0.005
 0.050  120  1            0.01535          0.050
 0.050  120  5            0.01050          0.010
 0.050  120 10            0.02235          0.005

3) Power: P(certify) when the true harm rate is lower than p_max, for n = multiples of the zero-event requirement (m=10, p_max=1%)
n           528    1056   1584   2640
true_rate                            
0.001      0.590  0.909  0.999  1.000
0.002      0.347  0.646  0.957  0.999
0.003      0.205  0.386  0.798  0.968
0.005      0.071  0.102  0.323  0.551

4) Why exact bounds: coverage of the one-sided upper bound at rare rates (nominal 95%)
    p    n  wald_coverage  exact_coverage  wald_reports_zero_when_no_events
0.005  200          0.634           1.000                               1.0
0.005 1000          0.874           0.960                               1.0
0.001 1000          0.635           1.000                               1.0
0.020  200          0.913           0.982                               1.0
```
