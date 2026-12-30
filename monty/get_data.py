"""Download the public raw files into work/cache (about 6 GB). Coordinates of the traffic detectors come from the DCRNN repository."""

from paths import CACHE
import os, time, urllib.request

C = CACHE
os.makedirs(C + "/pm", exist_ok=True)
Z = "https://zenodo.org/records/"
G = "https://raw.githubusercontent.com/liyaguang/DCRNN/master/data/sensor_graph/"
J = [
    (Z + f"24678450/files/{c}.zip?download=1", f"pm/{c}.zip")
    for c in "MKD CHE LTU BEL FRA XKO BIH SRB SVK CZE HUN ROU GRC AUT GBR ITA SWE IRL ESP BGR POL NLD".split()
] + [(Z + "24678450/files/Sensor_Information.csv?download=1", "pm/Sensor_Information.csv")]
J += [(Z + f"5724362/files/{f}.csv?download=1", f + ".csv") for f in ("PEMS-BAY", "METR-LA")] + [
    (G + "graph_sensor_locations.csv", "metr_loc.csv"),
    (G + "graph_sensor_locations_bay.csv", "bay_loc.csv"),
    ("https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip", "uci321.zip"),
]
J += [(Z + f"15356528/files/{f}?download=1", "hosp_" + f) for f in ("Ti.csv",)] + [
    (
        Z + "12732565/files/Freiburg_AWS_20220901_20230831_gap_filled_data_ta_rh_Plein_et_al.csv?download=1",
        "freiburg.csv",
    ),
    (Z + "7738094/files/NSUNET_Ta%20dataset_and_site%20metadata.zip?download=1", "novisad.zip"),
]
J += [
    (Z + f"24711881/files/observations_{m}_public.csv.gz?download=1", f"wow_{m}.csv.gz")
    for m in ("2026_05", "2026_06", "2026_07")
]
for u, f in J:
    p = f"{C}/{f}"
    if os.path.exists(p):
        continue
    urllib.request.urlretrieve(u, p + ".part")
    os.rename(p + ".part", p)
    print(f, round(os.path.getsize(p) / 1e6, 1), "MB", flush=True)
