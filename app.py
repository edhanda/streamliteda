# app.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from io import StringIO

# =========================================================
# Page config
# =========================================================
st.set_page_config(page_title="AWS EC2 & S3 – EDA + Optimization", layout="wide")

# =========================================================
# File paths (your original uploads)
# =========================================================
EC2_PATH = "aws_resources_compute.csv"
S3_PATH  = "aws_resources_S3.csv"

# =========================================================
# Assumptions / constants for savings calcs (tweak as needed)
# =========================================================
HOURS_PER_MONTH = 730               # rough month
EC2_RIGHTSIZE_DISCOUNT = 0.50       # next-smaller ~50% cheaper
EC2_OFFHOURS_RATIO = 0.65           # % time you can shut down (nights/weekends)
EC2_SP_DISCOUNT = 0.30              # typical Savings Plans/RI discount for steady usage

# S3 per-GB-month price assumptions (USD)
S3_PRICE_STANDARD     = 0.023
S3_PRICE_STANDARD_IA  = 0.0125
S3_PRICE_GLACIER      = 0.004

# =========================================================
# Utilities
# =========================================================
def read_csv_flex(path):
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")

def parse_dates(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

def coerce_numeric(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def iqr_clip(series, factor=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return series.clip(lower, upper)

def _safe_cols(df, cols):
    return [c for c in cols if c in df.columns]

def to_csv_bytes(df):
    csv_buf = StringIO()
    df.to_csv(csv_buf, index=False)
    return csv_buf.getvalue().encode()

# =========================================================
# Normalizers (map flexible column names, coerce types, light clean)
# =========================================================
def normalize_ec2(df):
    d = df.copy()
    colmap = {}
    # Cost per hour
    for c in ["CostPerHourUSD", "HourlyCostUSD", "CostUSD"]:
        if c in d.columns:
            colmap[c] = "CostPerHourUSD"; break
    # CPUUtilization
    for c in ["CPUUtilization", "CPU_Utilization", "CPU"]:
        if c in d.columns:
            colmap[c] = "CPUUtilization"; break
    # Memory
    for c in ["MemoryUtilization", "Memory"]:
        if c in d.columns:
            colmap[c] = "MemoryUtilization"; break
    # Network in/out
    for c in ["NetworkIn_Bps", "NetworkIn"]:
        if c in d.columns:
            colmap[c] = "NetworkIn_Bps"; break
    for c in ["NetworkOut_Bps", "NetworkOut"]:
        if c in d.columns:
            colmap[c] = "NetworkOut_Bps"; break
    # State
    for c in ["State", "InstanceState"]:
        if c in d.columns:
            colmap[c] = "State"; break
    # InstanceId
    for c in ["InstanceId", "ResourceId"]:
        if c in d.columns:
            colmap[c] = "InstanceId"; break
    # InstanceType
    for c in ["InstanceType", "Type"]:
        if c in d.columns:
            colmap[c] = "InstanceType"; break
    # Region via AZ if needed
    if "Region" not in d.columns and "AvailabilityZone" in d.columns:
        d["Region"] = d["AvailabilityZone"].astype(str).str[:-1]
    # Launch time
    for c in ["LaunchTime", "Launchtime", "CreatedDate"]:
        if c in d.columns:
            colmap[c] = "LaunchTime"; break

    if colmap:
        d = d.rename(columns=colmap)

    d = parse_dates(d, ["LaunchTime"])
    d = coerce_numeric(d, ["CPUUtilization","MemoryUtilization","NetworkIn_Bps","NetworkOut_Bps","CostPerHourUSD"])

    # fill
    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].fillna(d[c].median())
        elif pd.api.types.is_datetime64_any_dtype(d[c]):
            pass
        else:
            d[c] = d[c].fillna("Unknown")

    if "CPUUtilization" in d.columns:
        d["CPUUtilization"] = d["CPUUtilization"].clip(0, 100)

    for col in ["CPUUtilization","NetworkIn_Bps","NetworkOut_Bps","CostPerHourUSD"]:
        if col in d.columns and d[col].notna().sum():
            d[col] = iqr_clip(d[col])

    return d

def normalize_s3(dfin):
    d = dfin.copy()
    colmap = {}
    for c in ["BucketName", "ResourceId"]:
        if c in d.columns:
            colmap[c] = "BucketName"; break
    for c in ["MonthlyCostUSD", "CostUSD"]:
        if c in d.columns:
            colmap[c] = "MonthlyCostUSD"; break
    for c in ["CreatedDate", "CreationDate"]:
        if c in d.columns:
            colmap[c] = "CreatedDate"; break
    if colmap:
        d = d.rename(columns=colmap)

    d = parse_dates(d, ["CreatedDate"])
    d = coerce_numeric(d, ["ObjectCount","TotalSizeGB","MonthlyCostUSD"])

    for c in d.columns:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].fillna(d[c].median())
        elif pd.api.types.is_datetime64_any_dtype(d[c]):
            pass
        else:
            d[c] = d[c].fillna("Unknown")

    for col in ["TotalSizeGB","MonthlyCostUSD","ObjectCount"]:
        if col in d.columns and d[col].notna().sum():
            d[col] = iqr_clip(d[col])

    return d

# =========================================================
# Recommendations (concise text)
# =========================================================
def ec2_recommendations(df):
    recs = []
    if df.empty:
        return ["No EC2 data in current filter.", "Adjust filters to see recommendations."]

    has_cost = "CostPerHourUSD" in df.columns and df["CostPerHourUSD"].notna().any()
    has_cpu_col = "CPUUtilization" in df.columns
    cpu_available = has_cpu_col and df["CPUUtilization"].notna().any()

    if cpu_available and has_cost:
        low = df[df["CPUUtilization"] <= 15]
        if not low.empty:
            est_save = (low["CostPerHourUSD"] * EC2_RIGHTSIZE_DISCOUNT * HOURS_PER_MONTH).sum()
            recs.append(f"Rightsize or schedule off {len(low)} low-util instances (≤15% CPU). Est save ≈ ${est_save:,.0f}/mo.")
    if not recs and has_cost:
        top_cost = df.sort_values("CostPerHourUSD", ascending=False).head(3)
        if not top_cost.empty:
            if cpu_available:
                recs.append("Review top-cost instances vs observed CPU; enforce off-hours schedules.")
            else:
                recs.append("Review top-cost instances for rightsizing/off-hours (CPU data unavailable).")

    if has_cost:
        total_hr_cost = df["CostPerHourUSD"].sum()
        if total_hr_cost >= 5:
            est_month = total_hr_cost * HOURS_PER_MONTH
            recs.append(f"Consider Savings Plans/RIs; filtered spend ≈ ${est_month:,.0f}/mo (20–40% typical savings).")
    if cpu_available and len(recs) < 2:
        hot = df[df["CPUUtilization"] >= 75]
        if not hot.empty:
            recs.append(f"{len(hot)} instance(s) ≥75% CPU. Consider larger/optimized types or load balancing.")
    if len(recs) == 1:
        recs.append("Tag non-prod and auto-stop outside business hours.")
    if not recs:
        recs = ["Utilization/cost look balanced in view.", "Add CloudWatch alarms for idle (<10%) and hot (>80%)."]
    return recs[:2]

def s3_recommendations(df):
    recs = []
    if df.empty:
        return ["No S3 data in current filter.", "Adjust filters to see recommendations."]

    has_size = "TotalSizeGB" in df.columns and df["TotalSizeGB"].notna().any()
    has_sc   = "StorageClass" in df.columns
    has_cd   = "CreatedDate" in df.columns and df["CreatedDate"].notna().any()
    has_cost = "MonthlyCostUSD" in df.columns and df["MonthlyCostUSD"].notna().any()
    has_ver  = "VersioningEnabled" in df.columns
    has_cnt  = "ObjectCount" in df.columns

    if has_size and has_sc:
        dtmp = df.copy()
        if has_cd:
            old_mask = (pd.to_datetime("today") - dtmp["CreatedDate"]).dt.days >= 90
            dtmp = dtmp[old_mask.fillna(False)]
        std_old_large = dtmp[(dtmp["StorageClass"].astype(str).str.upper() == "STANDARD") & (dtmp["TotalSizeGB"] >= 100)]
        if not std_old_large.empty:
            recs.append(f"Transition ~{std_old_large['TotalSizeGB'].sum():,.0f} GB of old STANDARD data to IA/Glacier via lifecycle.")

    if has_ver and (df["VersioningEnabled"].astype(str).str.lower().isin(["true","yes","1"])).mean() >= 0.3:
        recs.append("Enable non-current version expiration (keep last N; expire after 30–90 days).")
    elif has_cnt and has_size:
        avg_obj_mb = (df["TotalSizeGB"]*1024 / df["ObjectCount"].replace(0, np.nan)).median()
        if pd.notna(avg_obj_mb) and avg_obj_mb < 1:
            recs.append("Many small objects (<1MB). Combine/compress to reduce overhead.")
    if len(recs) == 1:
        recs.append("Use Intelligent-Tiering for unpredictable access patterns.")
    if not recs:
        recs = ["Storage class/size mix looks reasonable.", "Review lifecycle policies quarterly."]
    return recs[:2]

# =========================================================
# Data-driven opportunity tables ($ estimates)
# =========================================================
def ec2_opportunities(df):
    rightsizing_df = pd.DataFrame()
    offhours_df = pd.DataFrame()
    totals = {"rs_monthly_savings": 0.0, "off_monthly_savings": 0.0, "hourly_spend": 0.0}
    notes = []

    if df.empty: 
        return rightsizing_df, offhours_df, totals, notes

    has_cost = "CostPerHourUSD" in df.columns and df["CostPerHourUSD"].notna().any()
    has_cpu  = "CPUUtilization" in df.columns and df["CPUUtilization"].notna().any()

    if has_cost:
        totals["hourly_spend"] = float(df["CostPerHourUSD"].fillna(0).sum())

    # Rightsizing: CPU <= 15%
    if has_cpu and has_cost:
        low = df[df["CPUUtilization"] <= 15].copy()
        if not low.empty:
            low["EstMonthlySavingsUSD"] = low["CostPerHourUSD"] * EC2_RIGHTSIZE_DISCOUNT * HOURS_PER_MONTH
            cols = _safe_cols(low, ["InstanceId","InstanceType","Region","CPUUtilization","CostPerHourUSD","EstMonthlySavingsUSD"])
            rightsizing_df = low[cols].sort_values("EstMonthlySavingsUSD", ascending=False)
            totals["rs_monthly_savings"] = float(rightsizing_df["EstMonthlySavingsUSD"].sum())
            notes.append(f"{len(rightsizing_df)} instance(s) ≤15% CPU → rightsizing candidates.")

    # Off-hours: prefer <=30% CPU if available, else all
    if has_cost:
        sched = df.copy()
        if has_cpu:
            sched = sched[sched["CPUUtilization"] <= 30].copy() if not df.empty else df.copy()
        if not sched.empty:
            sched["EstMonthlySavingsUSD"] = sched["CostPerHourUSD"] * EC2_OFFHOURS_RATIO * HOURS_PER_MONTH
            cols = _safe_cols(sched, ["InstanceId","InstanceType","Region","CPUUtilization","CostPerHourUSD","EstMonthlySavingsUSD"])
            offhours_df = sched[cols].sort_values("EstMonthlySavingsUSD", ascending=False)
            totals["off_monthly_savings"] = float(offhours_df["EstMonthlySavingsUSD"].sum())
            notes.append(f"{len(offhours_df)} instance(s) suitable for off-hours schedules.")

    return rightsizing_df, offhours_df, totals, notes

def s3_opportunities(df):
    lifecycle_df = pd.DataFrame()
    top_cost_df  = pd.DataFrame()
    totals = {"lc_monthly_savings": 0.0}
    notes = []

    if df.empty:
        return lifecycle_df, top_cost_df, totals, notes

    has_size = "TotalSizeGB" in df.columns and df["TotalSizeGB"].notna().any()
    has_class= "StorageClass" in df.columns
    has_cd   = "CreatedDate" in df.columns and df["CreatedDate"].notna().any()
    has_cost = "MonthlyCostUSD" in df.columns and df["MonthlyCostUSD"].notna().any()

    # Lifecycle: old + large + STANDARD
    if has_size and has_class:
        candidates = df.copy()
        if has_cd:
            age_days = (pd.to_datetime("today") - candidates["CreatedDate"]).dt.days
            candidates = candidates[age_days >= 90]
        candidates = candidates[(candidates["StorageClass"].astype(str).str.upper() == "STANDARD") &
                                (candidates["TotalSizeGB"] >= 50)].copy()
        if not candidates.empty:
            candidates["TargetClass"] = np.where(candidates["TotalSizeGB"] >= 500, "GLACIER", "STANDARD_IA")
            def _s3_diff(row):
                if row["TargetClass"] == "GLACIER":
                    return (S3_PRICE_STANDARD - S3_PRICE_GLACIER) * row["TotalSizeGB"]
                else:
                    return (S3_PRICE_STANDARD - S3_PRICE_STANDARD_IA) * row["TotalSizeGB"]
            candidates["EstMonthlySavingsUSD"] = candidates.apply(_s3_diff, axis=1)
            cols = _safe_cols(candidates, ["BucketName","Region","StorageClass","TargetClass","TotalSizeGB","EstMonthlySavingsUSD"])
            lifecycle_df = candidates[cols].sort_values("EstMonthlySavingsUSD", ascending=False)
            totals["lc_monthly_savings"] = float(lifecycle_df["EstMonthlySavingsUSD"].sum())
            notes.append(f"{len(lifecycle_df)} bucket(s) old+large on STANDARD → lifecycle candidates.")

    if has_cost:
        top_cost_df = df.sort_values("MonthlyCostUSD", ascending=False).head(5)[_safe_cols(df, ["BucketName","Region","MonthlyCostUSD","TotalSizeGB","StorageClass"])]

    return lifecycle_df, top_cost_df, totals, notes

# =========================================================
# Load data
# =========================================================
@st.cache_data
def load_data():
    ec2_raw = read_csv_flex(EC2_PATH)
    s3_raw  = read_csv_flex(S3_PATH)
    ec2 = normalize_ec2(ec2_raw)
    s3  = normalize_s3(s3_raw)
    return ec2_raw, s3_raw, ec2, s3

ec2_raw, s3_raw, ec2, s3 = load_data()

# =========================================================
# Header / KPIs
# =========================================================
st.title("AWS EC2 & S3 – EDA + Data-Driven Optimization")

# quick KPIs
k1, k2, k3, k4 = st.columns(4)
if "CostPerHourUSD" in ec2.columns:
    k1.metric("EC2 total $/hr (all)", f"${ec2['CostPerHourUSD'].sum():,.2f}/hr")
else:
    k1.metric("EC2 total $/hr (all)", "n/a")
if "InstanceId" in ec2.columns:
    k2.metric("EC2 instances", f"{len(ec2):,}")
else:
    k2.metric("EC2 instances", f"{len(ec2):,}")
if "TotalSizeGB" in s3.columns:
    k3.metric("S3 total storage (all)", f"{s3['TotalSizeGB'].sum():,.0f} GB")
else:
    k3.metric("S3 total storage (all)", "n/a")
k4.metric("S3 buckets", f"{len(s3):,}")

# =========================================================
# Sidebar – filter panel
# =========================================================
with st.sidebar:
    st.header("Filters")

    def _num_minmax(df, col, default=(0.0, 0.0)):
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            c = df[col].dropna()
            if len(c):
                return float(np.floor(c.min())), float(np.ceil(c.max()))
        return default

    def _date_minmax(df, col):
        if col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col]):
            c = df[col].dropna()
            if len(c):
                return c.min().date(), c.max().date()
        return None, None

    # ---- EC2 ----
    st.subheader("EC2")
    ec2_regions = sorted(ec2["Region"].dropna().astype(str).unique().tolist()) if "Region" in ec2.columns else []
    sel_ec2_regions = st.multiselect("Regions", options=ec2_regions, default=ec2_regions)

    ec2_types = sorted(ec2["InstanceType"].dropna().astype(str).unique().tolist()) if "InstanceType" in ec2.columns else []
    sel_ec2_types = st.multiselect("Instance type", options=ec2_types, default=ec2_types)

    ec2_states = sorted(ec2["State"].dropna().astype(str).unique().tolist()) if "State" in ec2.columns else []
    sel_ec2_states = st.multiselect("State", options=ec2_states, default=ec2_states)

    cpu_lo, cpu_hi = _num_minmax(ec2, "CPUUtilization", (0.0, 100.0))
    sel_cpu = st.slider("CPU utilization (%)", min_value=0.0, max_value=100.0,
                        value=(cpu_lo, cpu_hi), step=1.0)

    cost_lo, cost_hi = _num_minmax(ec2, "CostPerHourUSD", (0.0, 10.0))
    sel_cost = st.slider("Cost per hour (USD)", min_value=float(0.0), max_value=float(max(cost_hi, 0.01)),
                         value=(float(cost_lo), float(cost_hi if cost_hi > 0 else 0.01)), step=0.01)

    lt_start, lt_end = _date_minmax(ec2, "LaunchTime")
    if lt_start and lt_end:
        sel_lt = st.date_input("Launch time (range)", value=(lt_start, lt_end))
    else:
        sel_lt = None

    ec2_tag_query = st.text_input("Search in Tags / InstanceId (optional)")

    st.divider()

    # ---- S3 ----
    st.subheader("S3")
    s3_regions = sorted(s3["Region"].dropna().astype(str).unique().tolist()) if "Region" in s3.columns else []
    sel_s3_regions = st.multiselect("Regions", options=s3_regions, default=s3_regions)

    s3_classes = sorted(s3["StorageClass"].dropna().astype(str).unique().tolist()) if "StorageClass" in s3.columns else []
    sel_s3_classes = st.multiselect("Storage class", options=s3_classes, default=s3_classes)

    ver_mode = st.selectbox("Versioning", ["Any", "Enabled", "Disabled"])
    enc_mode = st.selectbox("Encryption", ["Any", "Enabled", "Disabled"])

    size_lo, size_hi = _num_minmax(s3, "TotalSizeGB", (0.0, 10000.0))
    sel_size = st.slider("Total size (GB)", min_value=float(0.0), max_value=float(max(size_hi, 1.0)),
                         value=(float(size_lo), float(size_hi if size_hi > 0 else 1.0)), step=1.0)

    mcost_lo, mcost_hi = _num_minmax(s3, "MonthlyCostUSD", (0.0, 1000.0))
    sel_mcost = st.slider("Monthly cost (USD)", min_value=float(0.0), max_value=float(max(mcost_hi, 1.0)),
                          value=(float(mcost_lo), float(mcost_hi if mcost_hi > 0 else 1.0)), step=1.0)

    cd_start, cd_end = _date_minmax(s3, "CreatedDate")
    if cd_start and cd_end:
        sel_cd = st.date_input("Created date (range)", value=(cd_start, cd_end))
    else:
        sel_cd = None

    s3_name_query = st.text_input("Search BucketName / Tags (optional)")

# =========================================================
# Apply filters
# =========================================================
ec2_f = ec2.copy()
if "Region" in ec2_f.columns and sel_ec2_regions:
    ec2_f = ec2_f[ec2_f["Region"].astype(str).isin(sel_ec2_regions)]
if "InstanceType" in ec2_f.columns and sel_ec2_types:
    ec2_f = ec2_f[ec2_f["InstanceType"].astype(str).isin(sel_ec2_types)]
if "State" in ec2_f.columns and sel_ec2_states:
    ec2_f = ec2_f[ec2_f["State"].astype(str).isin(sel_ec2_states)]
if "CPUUtilization" in ec2_f.columns:
    ec2_f = ec2_f[(ec2_f["CPUUtilization"] >= sel_cpu[0]) & (ec2_f["CPUUtilization"] <= sel_cpu[1])]
if "CostPerHourUSD" in ec2_f.columns:
    ec2_f = ec2_f[(ec2_f["CostPerHourUSD"] >= sel_cost[0]) & (ec2_f["CostPerHourUSD"] <= sel_cost[1])]
if sel_lt and "LaunchTime" in ec2_f.columns and pd.api.types.is_datetime64_any_dtype(ec2_f["LaunchTime"]):
    start_dt = pd.to_datetime(sel_lt[0])
    end_dt   = pd.to_datetime(sel_lt[1]) + pd.Timedelta(days=1)
    ec2_f = ec2_f[(ec2_f["LaunchTime"] >= start_dt) & (ec2_f["LaunchTime"] < end_dt)]
if ec2_tag_query:
    q = ec2_tag_query.lower()
    cols_to_search = [c for c in ["Tags","InstanceId"] if c in ec2_f.columns]
    if cols_to_search:
        mask = False
        for c in cols_to_search:
            mask = mask | ec2_f[c].astype(str).str.lower().str.contains(q, na=False)
        ec2_f = ec2_f[mask]

s3_f = s3.copy()
if "Region" in s3_f.columns and sel_s3_regions:
    s3_f = s3_f[s3_f["Region"].astype(str).isin(sel_s3_regions)]
if "StorageClass" in s3_f.columns and sel_s3_classes:
    s3_f = s3_f[s3_f["StorageClass"].astype(str).isin(sel_s3_classes)]
if "VersioningEnabled" in s3_f.columns and ver_mode != "Any":
    v = s3_f["VersioningEnabled"].astype(str).str.lower()
    want = (ver_mode == "Enabled")
    s3_f = s3_f[(v.isin(["true","1","yes"]) == want)]
if "Encryption" in s3_f.columns and enc_mode != "Any":
    e = s3_f["Encryption"].astype(str).str.lower()
    if enc_mode == "Enabled":
        s3_f = s3_f[~e.isin(["none","false","no","nan","unknown",""])]
    else:
        s3_f = s3_f[e.isin(["none","false","no","nan","unknown",""])]
if "TotalSizeGB" in s3_f.columns:
    s3_f = s3_f[(s3_f["TotalSizeGB"] >= sel_size[0]) & (s3_f["TotalSizeGB"] <= sel_size[1])]
if "MonthlyCostUSD" in s3_f.columns:
    s3_f = s3_f[(s3_f["MonthlyCostUSD"] >= sel_mcost[0]) & (s3_f["MonthlyCostUSD"] <= sel_mcost[1])]
if sel_cd and "CreatedDate" in s3_f.columns and pd.api.types.is_datetime64_any_dtype(s3_f["CreatedDate"]):
    start_dt = pd.to_datetime(sel_cd[0])
    end_dt   = pd.to_datetime(sel_cd[1]) + pd.Timedelta(days=1)
    s3_f = s3_f[(s3_f["CreatedDate"] >= start_dt) & (s3_f["CreatedDate"] < end_dt)]
if s3_name_query:
    q = s3_name_query.lower()
    cols_to_search = [c for c in ["BucketName","Tags"] if c in s3_f.columns]
    if cols_to_search:
        mask = False
        for c in cols_to_search:
            mask = mask | s3_f[c].astype(str).str.lower().str.contains(q, na=False)
        s3_f = s3_f[mask]

# =========================================================
# Tabs
# =========================================================
tab1, tab2 = st.tabs(["EC2", "S3"])

# ----------------- EC2 -----------------
with tab1:
    st.subheader("EC2 – Required Analyses")

    # Top-5 most expensive instances (table)
    if "CostPerHourUSD" in ec2_f.columns:
        top5 = ec2_f.sort_values("CostPerHourUSD", ascending=False).head(5)[
            _safe_cols(ec2_f, ["InstanceId","InstanceType","Region","CostPerHourUSD","CPUUtilization","State"])
        ]
        st.markdown("**Top 5 most expensive instances**")
        st.dataframe(top5, use_container_width=True)

        # Horizontal bar chart
        top5_plot = ec2_f.sort_values("CostPerHourUSD", ascending=False).head(5).copy()
        labels = (top5_plot["InstanceId"].astype(str) + " • " + top5_plot["InstanceType"].astype(str)) \
                 if "InstanceId" in top5_plot.columns and "InstanceType" in top5_plot.columns \
                 else top5_plot.index.astype(str)

        fig_top5 = plt.figure()
        plt.barh(labels, top5_plot["CostPerHourUSD"])
        plt.title("Top 5 Most Expensive EC2 Instances ($/hr)")
        plt.xlabel("CostPerHourUSD")
        plt.ylabel("")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig_top5)
    else:
        st.info("No 'CostPerHourUSD' (or equivalent) column found.")

    # Average cost per region
    if set(["Region","CostPerHourUSD"]).issubset(ec2_f.columns):
        avg_cost = ec2_f.groupby("Region", dropna=False)["CostPerHourUSD"].mean().reset_index().sort_values("CostPerHourUSD", ascending=False)
        st.markdown("**Average EC2 cost per region**")
        st.dataframe(avg_cost, use_container_width=True)

    # Histogram CPU
    if "CPUUtilization" in ec2_f.columns and ec2_f["CPUUtilization"].notna().sum() > 0:
        fig1 = plt.figure()
        ec2_f["CPUUtilization"].plot(kind="hist", bins=20, title="EC2 CPU Utilization (%) – Histogram")
        plt.xlabel("CPUUtilization (%)")
        plt.ylabel("Frequency")
        st.pyplot(fig1)

    # Scatter CPU vs Cost
    if set(["CPUUtilization","CostPerHourUSD"]).issubset(ec2_f.columns):
        fig2 = plt.figure()
        plt.scatter(ec2_f["CPUUtilization"], ec2_f["CostPerHourUSD"])
        plt.title("EC2: CPU Utilization vs CostPerHourUSD")
        plt.xlabel("CPUUtilization (%)")
        plt.ylabel("CostPerHourUSD")
        st.pyplot(fig2)

    st.divider()

    # Dynamic recommendations (short)
    st.markdown("### EC2 – Optimization Suggestions")
    for i, rec in enumerate(ec2_recommendations(ec2_f), 1):
        st.markdown(f"- **{i}. {rec}**")

    # Data-driven opportunities (tables + KPIs)
    st.markdown("### EC2 – Optimization Opportunities (Data-Driven)")
    rs_df, off_df, ec2_totals, ec2_notes = ec2_opportunities(ec2_f)

    c1, c2, c3 = st.columns(3)
    c1.metric("EC2 hourly spend (view)", f"${ec2_totals['hourly_spend']:,.2f}/hr")
    c2.metric("Rightsizing savings (est.)", f"${ec2_totals['rs_monthly_savings']:,.0f}/mo")
    c3.metric("Off-hours savings (est.)", f"${ec2_totals['off_monthly_savings']:,.0f}/mo")

    if ec2_notes:
        st.write("• " + "\n• ".join(ec2_notes))

    if not rs_df.empty:
        st.markdown("**Rightsizing candidates (≤15% CPU)**")
        st.dataframe(rs_df.head(10), use_container_width=True)
        st.download_button("Download rightsizing candidates (CSV)", data=to_csv_bytes(rs_df),
                           file_name="ec2_rightsizing_candidates.csv", mime="text/csv")
    if not off_df.empty:
        st.markdown("**Off-hours schedule candidates**")
        st.dataframe(off_df.head(10), use_container_width=True)
        st.download_button("Download off-hours candidates (CSV)", data=to_csv_bytes(off_df),
                           file_name="ec2_offhours_candidates.csv", mime="text/csv")

# ----------------- S3 -----------------
with tab2:
    st.subheader("S3 – Required Analyses")

    # Top-5 largest buckets (table)
    if "TotalSizeGB" in s3_f.columns:
        top5b = s3_f.sort_values("TotalSizeGB", ascending=False).head(5)[
            _safe_cols(s3_f, ["BucketName","Region","StorageClass","TotalSizeGB","MonthlyCostUSD","VersioningEnabled"])
        ]
        st.markdown("**Top 5 largest buckets**")
        st.dataframe(top5b, use_container_width=True)

        # Chart: Top 5 Largest (GB)
        top5_size_plot = s3_f.sort_values("TotalSizeGB", ascending=False).head(5).copy()
        labels = top5_size_plot["BucketName"].astype(str) if "BucketName" in top5_size_plot.columns else top5_size_plot.index.astype(str)
        fig_s3_top5_size = plt.figure()
        plt.barh(labels, top5_size_plot["TotalSizeGB"])
        plt.title("Top 5 Largest S3 Buckets (GB)")
        plt.xlabel("TotalSizeGB")
        plt.ylabel("")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig_s3_top5_size)

        # Optional: Top 5 by Monthly Cost
        if "MonthlyCostUSD" in s3_f.columns:
            top5_cost_plot = s3_f.sort_values("MonthlyCostUSD", ascending=False).head(5).copy()
            labels2 = top5_cost_plot["BucketName"].astype(str) if "BucketName" in top5_cost_plot.columns else top5_cost_plot.index.astype(str)
            fig_s3_top5_cost = plt.figure()
            plt.barh(labels2, top5_cost_plot["MonthlyCostUSD"])
            plt.title("Top 5 Most Expensive S3 Buckets ($/mo)")
            plt.xlabel("MonthlyCostUSD")
            plt.ylabel("")
            plt.gca().invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig_s3_top5_cost)

    # Total storage per region (table + bar)
    if set(["Region","TotalSizeGB"]).issubset(s3_f.columns):
        total_region = s3_f.groupby("Region", dropna=False)["TotalSizeGB"].sum().reset_index().sort_values("TotalSizeGB", ascending=False)
        st.markdown("**Total S3 storage per region (GB)**")
        st.dataframe(total_region, use_container_width=True)

        fig3 = plt.figure()
        plt.bar(total_region["Region"].astype(str), total_region["TotalSizeGB"])
        plt.title("S3: Total Storage (GB) by Region")
        plt.xlabel("Region")
        plt.ylabel("TotalSizeGB")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        st.pyplot(fig3)

    # Scatter: cost vs storage
    if set(["TotalSizeGB","MonthlyCostUSD"]).issubset(s3_f.columns):
        fig4 = plt.figure()
        plt.scatter(s3_f["TotalSizeGB"], s3_f["MonthlyCostUSD"])
        plt.title("S3: Cost vs Storage")
        plt.xlabel("TotalSizeGB")
        plt.ylabel("MonthlyCostUSD")
        st.pyplot(fig4)

    st.divider()

    # Dynamic recommendations (short)
    st.markdown("### S3 – Optimization Suggestions")
    for i, rec in enumerate(s3_recommendations(s3_f), 1):
        st.markdown(f"- **{i}. {rec}**")

    # Data-driven opportunities (tables + KPIs)
    st.markdown("### S3 – Optimization Opportunities (Data-Driven)")
    lc_df, audit_df, s3_totals, s3_notes = s3_opportunities(s3_f)

    c1, c2 = st.columns(2)
    c1.metric("Lifecycle savings (est.)", f"${s3_totals['lc_monthly_savings']:,.0f}/mo")
    if not audit_df.empty and "MonthlyCostUSD" in audit_df.columns:
        top_val = float(audit_df["MonthlyCostUSD"].head(1).values[0])
        c2.metric("Top bucket monthly cost", f"${top_val:,.0f}/mo")

    if s3_notes:
        st.write("• " + "\n• ".join(s3_notes))

    if not lc_df.empty:
        st.markdown("**Lifecycle transition candidates (STANDARD → IA/Glacier)**")
        st.dataframe(lc_df.head(10), use_container_width=True)
        st.download_button("Download lifecycle candidates (CSV)", data=to_csv_bytes(lc_df),
                           file_name="s3_lifecycle_candidates.csv", mime="text/csv")

    if not audit_df.empty:
        st.markdown("**Highest-cost buckets to audit**")
        st.dataframe(audit_df, use_container_width=True)
        st.download_button("Download high-cost buckets (CSV)", data=to_csv_bytes(audit_df),
                           file_name="s3_high_cost_buckets.csv", mime="text/csv")
