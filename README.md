# Experiment code for MONTY

This folder contains the code of the experiments, the figures, and the tables of the article on MONTY, which reconstructs all readings of a sensor network from one message per hour that names a single sensor. It contains no data, trained networks, or results. The scripts below create all of them from public data.

## Folders

| Path | Content |
|---|---|
| `monty/` | Data preparation, method, compared methods, training, and experiments |
| `monty/filters.json` | Constants of the four filters |
| `figures/` | Evaluation (`evaluate.py`, `export_figure_data.py`) and one script for each figure |
| `tables/` | LaTeX rows of the tables and the numbers in the text |
| `run_all.sh` | All commands in the order of execution |
| `work/` | Created by the scripts: `work/cache` for the public files and intermediate files, `work/results` for the results |

`monty/paths.py` defines all folders relative to this README. To use another place for `work/`, set the variable `MONTY_WORK` to its path.

## Environment

- Linux or macOS with Python 3.13. A GPU is not needed.
- 16 GB of main memory and about 25 GB of disk space.
- `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

The versions in `requirements.txt` are those of the experiments. With other versions of PyTorch or on another processor, the trained networks and the errors can differ slightly. The first run of a script also compiles the filters with Numba, which takes about a minute.

The figures use the typeface Inter, which is not included. If the static TrueType files `Inter-Regular.ttf`, `Inter-Italic.ttf`, `Inter-Bold.ttf`, and `Inter-BoldItalic.ttf` from <https://rsms.me/inter/> are put into `figures/`, the scripts use them. Otherwise, the figures are drawn with DejaVu Sans.

## Input data

`monty/get_data.py` downloads all files (about 6 GB) into `work/cache`. If a download is not possible, get the files from the sources and put them into `work/cache` under the names of the table. Existing files are not downloaded again. If a server limits the number of requests and the script stops, start it again after a few minutes.

| Data and use | Source | Files in `work/cache` | Format that the scripts read |
|---|---|---|---|
| PM2.5 of low-cost sensors in European cities, design and test | V. Salamalikis, P. Schneider, N. Castell, <https://doi.org/10.5281/zenodo.24678450> | `pm/<country>.zip` for 22 countries, `pm/Sensor_Information.csv` | One CSV file per sensor with `hour_timestamp` and `raw_pm2.5`. `Sensor_Information.csv` with `sensor_name`, `lon`, `lat` |
| Road speed, METR-LA (design) and PEMS-BAY (test) | S. Kwak, <https://doi.org/10.5281/zenodo.5724362> | `METR-LA.csv`, `PEMS-BAY.csv` | Time in the first column, one column per detector, values every 5 min in mph, 0 for missing |
| Coordinates of the detectors | Y. Li et al., repository `liyaguang/DCRNN` on GitHub, folder `data/sensor_graph` | `metr_loc.csv`, `bay_loc.csv` | Number of the detector, latitude, longitude |
| Electric power of 370 customers, design and test | A. Trindade, <https://doi.org/10.24432/C58C86> | `uci321.zip` | Text file with semicolons and decimal commas, one column per customer, values every 15 min |
| Air temperature in the streets of Freiburg, design | M. Plein et al., <https://doi.org/10.5281/zenodo.12732565> | `freiburg.csv` | Time, station, variable, value, and type of the value, of which `Ta_deg_C` is used |
| Air temperature in Novi Sad, test | S. Savić et al., <https://doi.org/10.5281/zenodo.7738094> | `novisad.zip` | Hourly values with `date`, `time`, and one column per station |
| Air temperature of citizen weather stations, May to July 2026, test | M. Reyniers, <https://doi.org/10.5281/zenodo.24711881> | `wow_2026_05.csv.gz`, `wow_2026_06.csv.gz`, `wow_2026_07.csv.gz` | `site_id`, `dateutc`, `tempf`, `longitude`, `latitude` |
| Air temperature in hospital rooms, test | M. Sulzer et al., <https://doi.org/10.5281/zenodo.15356528> | `hosp_Ti.csv` | Time in the first column, one column per room, `NA` for missing |

The licenses and the citations of the data are given on the pages of the sources.

For PM2.5, the scripts read the column `raw_pm2.5`, i.e., the concentrations without the correction of the provider. They neither read the quality codes in `raw_qc` nor remove values because of them.

## Networks and periods

A period consists of 14 commissioning days, in which all readings are known, and 60 operating days with one message per hour. The networks for the design and for the test are separate. All periods are drawn with fixed random seeds by `build_episodes.py`, `build_subsets.py`, and `build_long.py`.

| File in `work/cache` | Content | Use |
|---|---|---|
| `pretrain.pkl` | 401 periods of the 12 design networks | training of the gating network and of the neural methods with other networks |
| `design.pkl` | 49 periods of the 12 design networks | constants of the filters, resting time, truncated Kalman filter |
| `design_sub.pkl` | 14 of these 49 periods | constant weights of the estimators, treatment of lost messages, first comparison of further messages |
| `test.pkl` | 77 periods of the 31 test networks | comparison with 20 methods, messages, parts of the method |
| `test_sub.pkl` | 40 of these 77 periods | other operating conditions |
| `test_size.pkl` | Networks for nested subsets, of which the four with 160 sensors in Sofia are evaluated | number of sensors |
| `test_long.pkl` | Periods with 180 operating days | long operation |

`build_pm.py` and `build_wow.py` also cut out cities and regions with too few sensors. They do not provide a period and are left out automatically.

A period is one dictionary: `X` contains the readings (hours, sensors) in the unit of the analysis, `D` the number of commissioning hours, `t0` the first hour, `names` the sensors, `pos` their coordinates in km or `None`, and `domain` and `net` the kind and the name of the network.

## Commands

```
bash run_all.sh                         # all stages
WORKERS=4 bash run_all.sh conditions    # one stage with four processes
```

| Stage | Content | Output in `work/` |
|---|---|---|
| `data` | download, sensor networks, design and test periods | `cache/*.pkl` |
| `training` | search of the filter constants, inputs and training of the gating networks | `cache/inputs_*.pkl`, `cache/gate_*.pt` |
| `main` | MONTY and the 20 compared methods with both kinds of messages, evaluation without interpolated values | `cache/monty_test/`, `cache/classical_*/`, `cache/neural_*/`, `cache/truncated/` |
| `conditions` | several readings, lost messages, short commissioning, faults, network size, long operation | `cache/monty_*.jsonl`, `cache/compared_*.jsonl` |
| `messages` | rules of the gateway, length and precision of the messages | `cache/*.csv`, `cache/*.jsonl` |
| `parts` | information in one message, accuracy of the truncation, parts of the method | `cache/truncation.json`, `results/theory.json` |
| `results` | errors, figures, tables | `results/metrics.csv`, `results/figures/*.pdf`, `results/tables/*.tex`, `results/tables/*.json` |

The stages build on each other and must run in this order. The complete sequence takes roughly half a day with two processes. `WORKERS` can be at most 10. If it is changed between two runs, the files `cache/*_[0-9].jsonl` of the first run must be deleted, because the evaluation reads all of them. Each script can also be started alone from its folder, and its first lines describe its arguments.

`tune.py` runs a random search of 45 settings in the design periods and writes them with their errors to `cache/tune_1.jsonl`. The constants in `filters.json` were set on the basis of such a search. They do not coincide with one of its settings, and `tune.py` does not change them.

## Models

No trained model is downloaded. The gating network is defined in `monty/gating.py` and trained by `train_gating.py` with 3000 steps, three times with the seeds 0, 1, and 2 for MONTY and once with the seed 0 for each variant. The compared neural methods are defined in `monty/nets.py`, where `W` is the number of hours of the input and `d` the width. They are trained in the first 80% of the commissioning phase of each test network with up to 500 steps (`run_neural.py`, `run_compared.py`). For the training with other networks, `run_pretrained.py` uses 8000 steps for GRIN and ImputeFormer and 12000 steps for KITS and iTransformer, followed by up to 300 steps in the test network. `run_all.sh` contains all these settings.

## Errors and averages

- The error of a period is the RMSE of all sensors and operating hours divided by the RMSE of the daily profile. The named sensors count with an error of zero.
- Averages are geometric means, first for the periods of a domain and then for the five domains with equal weight. The average of the error of the maximum is arithmetic.
- The 95% intervals come from 2000 bootstrap samples, for which the networks of a domain and the periods of a network are drawn with replacement.
- The Wilcoxon signed-rank tests use the networks as units, and their p-values are adjusted by the method of Holm for the 20 compared methods.

`figures/evaluate.py` computes the errors of all methods, and `figures/export_figure_data.py` the averages, intervals, and tests.

## Names in the code

| Code | Article |
|---|---|
| `steady`, `trusting`, `wary`, `still` | balanced, high-trust, low-trust filter, and filter without memory |
| `rest`, `max`, `robin` | resting rule, maximum rule, round robin |
| `both` | maximum and rest of 2 h |
| `mix` | MONTY with maximum |
| `Clients A`, `Clients B` | design half and test half of the electricity customers |
| `WOW R1` to `WOW R3` | regions of the citizen weather stations |

## Tables

`tables/make_tables.py` writes the rows of each table to `work/results/tables/<name>.tex` and further numbers to `numbers.json`. `tables/text_numbers.py` writes the numbers in the text that do not belong to a table to `text_numbers.json`.

| Table | File |
|---|---|
| II, III | `messages`, `domains` |
| S2, S3 | `nets`, `design` |
| S5 to S9 | `full`, `same`, `more`, `rmse`, `measured` |
| S10 | `numbers.json` (`gs`, `gl`, `ss`, `sl`, `ns`, `nl`, `is`, `il`) |
| S11 to S13 | `rules`, `rest`, `dominance` |
| S14 to S17 | `bias`, `length`, `quant`, `airtime` |
| S18 | `numbers.json` (`rst0`, `rst20`, `tod0`, `tod20`) |
| S19 to S23 | `lodot`, `cond`, `fault`, `joint`, `spikes` |
| S24 to S28 | `size`, `long`, `cov`, `uses`, `abl` |
| S29 | `numbers.json` (`gnone`, `galone`, `gone`, `gep`, `gmce`) |

Table I summarizes `nets`. Tables S1 and S4 list the settings in `monty/filters.json` and `monty/nets.py`. The periods and the sensors of the test networks are written to `sensors.tex`.

## Third-party methods

The compared neural methods in `monty/nets.py` are compact implementations of the published architectures for the messages of this study and not the code of their authors.
