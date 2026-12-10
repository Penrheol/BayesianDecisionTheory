from datetime import datetime
from ditwah_cal_trajectory_v2 import build_ditwah_cal_surface_v2, tier_crossing_dates

surfaces = build_ditwah_cal_surface_v2(verbose=False)
landfall = datetime(2025, 11, 27)

districts = ["Ratnapura", "Kegalle", "Kurunegala", "Trincomalee"]
print(f"{'District':<14}{'T1 crossing (lead)':<26}{'T2 crossing (lead)':<26}{'Gap (days T2 earlier)':<10}")
for d in districts:
    c = tier_crossing_dates(surfaces[d], landfall)
    t1 = c["T1_Hazard"]
    t2 = c["T2_Impact"]
    t1_str = f"{t1[0].strftime('%d %b')} ({t1[1]}d)" if t1 else "none"
    t2_str = f"{t2[0].strftime('%d %b')} ({t2[1]}d)" if t2 else "none"
    gap = (t2[1] - t1[1]) if (t1 and t2) else None
    print(f"{d:<14}{t1_str:<26}{t2_str:<26}{gap}")
