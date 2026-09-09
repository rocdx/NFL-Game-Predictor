import nflreadpy as nfl
sched = nfl.load_schedules(seasons=[2026]).to_pandas()
print(sched.shape)
print(sched.head())