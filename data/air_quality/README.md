# A1 Dataset — Beijing Multi-Site Air-Quality Data

**Status:** acquired and integrity-verified by `scripts/download_air_quality.py`.

## Source and attribution

| Field | Value |
|---|---|
| Dataset | Beijing Multi-Site Air-Quality Data (UCI ML Repository id 501) |
| Official page | https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data |
| Acquisition route | local_archive_import |
| Acquired (UTC) | 2026-12-14T18:21:12+00:00 |
| Citation | S. Chen. Beijing Multi-Site Air-Quality Data [Dataset]. UCI Machine Learning Repository, 2019. https://doi.org/10.24432/C5RK5G |
| Related paper | Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S.X. (2017). Cautionary Tales on Air-Quality Improvement in Beijing. Proceedings of the Royal Society A, 473(2205), 20170457. |
| Data origin | Air-quality data from the Beijing Municipal Environmental Monitoring Center; meteorological data matched to the nearest China Meteorological Administration weather station. |
| License | CC BY 4.0 |
| License verification | CONFIRMED BY CENTRAL ENGINEERING REVIEW against the official UCI dataset page https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data (disposition A1-CP04-R1). The official page is unreachable from this sandbox (network restricted), so this session records central's independent confirmation instead of claiming a first-hand fetch; before that confirmation the same statement had been corroborated by multiple independent third-party copies of the dataset documentation. |

## Integrity

| Field | Value |
|---|---|
| Archive | `PRSA2017_Data_20130301-20170228.zip` |
| Archive size | 7,959,991 bytes |
| Archive SHA-256 | `d1b9261c54132f04c374f762f1e5e512af19f95c95fd6bfa1e8ac7e927e3b0b8` |
| Files | 12 CSV files |
| Records | 420,768 (expected 420,768) |
| Stations | 12 |
| Timestamp range | 2013-03-01 00:00:00 → 2017-02-28 23:00:00 (hourly, Beijing local time, UTC+8) |
| Verification | ALL CHECKS PASSED |

### Per-file checksums

| File | Station | Rows | SHA-256 |
|---|---|---|---|
| PRSA_Data_Aotizhongxin_20130301-20170228.csv | Aotizhongxin | 35,064 | `a94fbcfc71708b6ffdc033360163d91efb7f675e496f6b5860929aa96b96351b` |
| PRSA_Data_Changping_20130301-20170228.csv | Changping | 35,064 | `a2e21402a6d95fb7043f87959e6e3dcbecb957aac356a6f8028a85b047c772e7` |
| PRSA_Data_Dingling_20130301-20170228.csv | Dingling | 35,064 | `3d8dff81f18a80d9f455876a785642bffe1e9b9924ec1e6b7ce8cca790432eeb` |
| PRSA_Data_Dongsi_20130301-20170228.csv | Dongsi | 35,064 | `9c0020214425e5ee2a64d42f97a1f632e1d8f6b53ad50edd85a686cc7999f27e` |
| PRSA_Data_Guanyuan_20130301-20170228.csv | Guanyuan | 35,064 | `59390fee3b032597b387491f5230e7edb90a8558e30217ebd6d9befbe669fbf9` |
| PRSA_Data_Gucheng_20130301-20170228.csv | Gucheng | 35,064 | `10ae48801ea55869fee56a48b885fb1127859c130551888d71673f34216ba951` |
| PRSA_Data_Huairou_20130301-20170228.csv | Huairou | 35,064 | `812dcbe848b3ba2c2d25731064797bff803c46eb0c602156a1fa044df136dc26` |
| PRSA_Data_Nongzhanguan_20130301-20170228.csv | Nongzhanguan | 35,064 | `572cf87b65ef543cd55d3a711b28474def224a46b0ec3fc8add8aaf13b67a487` |
| PRSA_Data_Shunyi_20130301-20170228.csv | Shunyi | 35,064 | `520b59e4ead3b0cfe7f1ed673e30275de8441e999db6f413d5172d2277b8c15a` |
| PRSA_Data_Tiantan_20130301-20170228.csv | Tiantan | 35,064 | `0743e34799cf1ee36195b73321b91baa5625276532e7263c588f68cdef3b4daa` |
| PRSA_Data_Wanliu_20130301-20170228.csv | Wanliu | 35,064 | `0b1a6d754a07f0def2f55434ddfa3870dcd0063b7f766a6f66b6c11bb05a377a` |
| PRSA_Data_Wanshouxigong_20130301-20170228.csv | Wanshouxigong | 35,064 | `ab1d6a356d6997a45f6d657ad47de1e05a4a08d4a7015b38a329a90665ab74d0` |

## Layout

- `raw/` — extracted CSV payload (git-ignored, ~31 MB). Reproduce with
  `python scripts/download_air_quality.py`.
- `manifest.json` — machine-readable provenance, checksums and verification checks.
- This file — human-readable provenance record.

## Units (verified from the official UCI attribute description)

`PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3` in µg/m³; `TEMP` in °C; `PRES` in hPa;
`DEWP` in °C; `RAIN` in mm; `wd` wind direction (categorical); `WSPM` in m/s.
