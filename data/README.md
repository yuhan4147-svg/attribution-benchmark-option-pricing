# Data

Experiments 7, 9 and 10 use two public daily series from FRED (Federal Reserve Bank of St. Louis).
They are not redistributed here because the underlying index data are subject to their providers' terms
(S&P Dow Jones Indices for the S&P 500, Cboe for the VIX). Download them yourself:

1. https://fred.stlouisfed.org/series/SP500  -> "Download" -> CSV -> save as `data/SP500.csv`
2. https://fred.stlouisfed.org/series/VIXCLS  -> "Download" -> CSV -> save as `data/VIXCLS.csv`

The paper uses observations from 15 November 2021 to 12 November 2026 (1,254 trading days after merging the two
series and dropping holidays). FRED shows roughly the most recent ten years of the S&P 500 series, so a download made
later will cover a different window and give slightly different numbers.
