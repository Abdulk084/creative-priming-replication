# Note on score3_output.txt (added after scoring)

`score3_output.txt` is the verbatim output of the frozen scorer, so it is left unedited (sha1 1eff5bc7).

Its verdict line reads: `TRADE-OFF: higher 8-word prefix dispersion; validity harm detected (beyond the 10-point margin)`.

The parenthesis overstates the result. The scorer prints it when either 90% lower bound falls below -0.10. Here those bounds are -0.139 (item bootstrap) and -0.118 (Jeffreys-smoothed). So the harm is **not bounded within 10 points**. That does not show harm **larger** than 10 points: the point estimate is -7.6 points, and the upper bounds are -2.8 and -1.4.

The verdict category, TRADE-OFF, is correct. Only the parenthesis is worded too strongly. See RESULTS.md in this folder.
