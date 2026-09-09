import pandas as pd

raw = pd.read_parquet("data/team_stats_weekly.parquet")

kc_2025 = raw[(raw["team"] == "KC") & (raw["season"] == 2025) & (raw["season_type"] == "REG")].sort_values("week")
kc_2025["off_epa_raw"] = kc_2025["passing_epa"] + kc_2025["rushing_epa"]

print("KC 2025 season, week by week:")
print(kc_2025[["week", "off_epa_raw"]])
print("\nLast 8 games average:", kc_2025["off_epa_raw"].tail(8).mean())

den_2025 = raw[(raw["team"] == "DEN") & (raw["season"] == 2025) & (raw["season_type"] == "REG")].sort_values("week")
den_2025["off_epa_raw"] = den_2025["passing_epa"] + den_2025["rushing_epa"]

print("\nDEN 2025 season, week by week:")
print(den_2025[["week", "off_epa_raw"]])
print("\nLast 8 games average:", den_2025["off_epa_raw"].tail(8).mean())