import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
N_SAMPLES   = 6000
COST_PRICE  = 70        
PRICE_MIN   = 75        
PRICE_MAX   = 160       
N_SWEEP     = 150       

CHANNELS = ["General Trade", "Modern Trade", "E-Commerce", "Wholesale"]
REGIONS  = ["North", "South", "East", "West"]
SKUS     = ["SKU_A (250ml)", "SKU_B (500ml)", "SKU_C (1L)"]

CHANNEL_ELASTICITY = {
    "General Trade": -1.8,
    "Modern Trade":  -1.5,
    "E-Commerce":    -2.2,
    "Wholesale":     -1.2,
}

REGION_MULTIPLIER = {"North": 1.10, "South": 1.00, "East": 0.90, "West": 1.05}

SKU_BASE_DEMAND = {
    "SKU_A (250ml)": 600,
    "SKU_B (500ml)": 450,
    "SKU_C (1L)":    300,
}

print("=" * 60)
print("  FMCG DYNAMIC PRICING ENGINE — XGBoost")
print("=" * 60)
print(f"\n[1/5] Generating {N_SAMPLES} synthetic sales records...")

sku_col      = np.random.choice(SKUS, N_SAMPLES)
channel_col  = np.random.choice(CHANNELS, N_SAMPLES)
region_col   = np.random.choice(REGIONS, N_SAMPLES)
month_col    = np.random.randint(1, 13, N_SAMPLES)
our_price    = np.random.uniform(PRICE_MIN + 5, PRICE_MAX - 10, N_SAMPLES)
comp_price   = our_price + np.random.uniform(-20, 25, N_SAMPLES)   # competitor ±₹20
inventory    = np.random.randint(50, 1200, N_SAMPLES)
is_festive   = np.random.choice([0, 1], N_SAMPLES, p=[0.78, 0.22])
promo_active = np.random.choice([0, 1], N_SAMPLES, p=[0.70, 0.30])
weekday      = np.random.randint(0, 7, N_SAMPLES)  # 0=Mon … 6=Sun


def simulate_demand(i):
    base  = SKU_BASE_DEMAND[sku_col[i]]
    elas  = CHANNEL_ELASTICITY[channel_col[i]]
    rmult = REGION_MULTIPLIER[region_col[i]]

    price_effect = elas * (our_price[i] - 100) / 100

    comp_effect = 0.4 * (comp_price[i] - our_price[i]) / 100

    inv_effect = 0.08 * np.log1p(inventory[i])

    festive_boost = 0.30 * is_festive[i]
    promo_boost   = 0.18 * promo_active[i]
    weekend_boost = 0.05 if weekday[i] >= 5 else 0

    demand = base * (1 + price_effect + comp_effect + inv_effect
                     + festive_boost + promo_boost + weekend_boost) * rmult
    noise  = np.random.normal(0, 25)
    return max(10, demand + noise)


sales_volume = np.array([simulate_demand(i) for i in range(N_SAMPLES)])

df = pd.DataFrame({
    "sku":            sku_col,
    "channel":        channel_col,
    "region":         region_col,
    "month":          month_col,
    "weekday":        weekday,
    "our_price":      our_price,
    "competitor_price": comp_price,
    "inventory_level":  inventory,
    "is_festive":     is_festive,
    "promo_active":   promo_active,
    "sales_volume":   sales_volume,
})

print(f"   Records generated : {len(df):,}")
print(f"   Avg sales volume  : {df['sales_volume'].mean():.1f} units")
print(f"   Price range       : ₹{df['our_price'].min():.1f} – ₹{df['our_price'].max():.1f}")

print("\n[2/5] Engineering features...")

df["price_gap"]      = df["competitor_price"] - df["our_price"]   # +ve = we're cheaper
df["price_ratio"]    = df["our_price"] / df["competitor_price"]
df["price_discount"] = (df["competitor_price"] - df["our_price"]) / df["competitor_price"]
df["is_peak_season"] = df["month"].apply(lambda m: 1 if m in [10, 11, 12, 1] else 0)
df["inv_log"]        = np.log1p(df["inventory_level"])
df["is_weekend"]     = (df["weekday"] >= 5).astype(int)

for col, categories in [("channel", CHANNELS), ("region", REGIONS), ("sku", SKUS)]:
    mapping = {v: i for i, v in enumerate(sorted(categories))}
    df[f"{col}_enc"] = df[col].map(mapping)

FEATURES = [
    "our_price", "competitor_price", "price_gap", "price_ratio", "price_discount",
    "inventory_level", "inv_log",
    "month", "weekday", "is_festive", "promo_active", "is_peak_season", "is_weekend",
    "channel_enc", "region_enc", "sku_enc",
]

X = df[FEATURES]
y = df["sales_volume"]
print(f"   Features used : {len(FEATURES)}")

print("\n[3/5] Training XGBoost demand model...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = xgb.XGBRegressor(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.04,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.05,
    reg_lambda=1.0,
    random_state=42,
    verbosity=0,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False,
)

y_pred = model.predict(X_test)
mae    = mean_absolute_error(y_test, y_pred)
r2     = r2_score(y_test, y_pred)
mape   = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"   MAE  : {mae:.2f} units")
print(f"   MAPE : {mape:.2f}%")
print(f"   R²   : {r2:.4f}")

print("\n[4/5] Computing optimal prices...")

CH_MAP  = {v: i for i, v in enumerate(sorted(CHANNELS))}
RG_MAP  = {v: i for i, v in enumerate(sorted(REGIONS))}
SK_MAP  = {v: i for i, v in enumerate(sorted(SKUS))}


def find_optimal_price(channel, region, sku, competitor_price,
                        inventory_level, month, is_festive, promo_active,
                        cost_price=COST_PRICE,
                        price_min=PRICE_MIN, price_max=PRICE_MAX,
                        n_points=N_SWEEP):
    """
    Sweeps price range, predicts demand at each price using the XGBoost model,
    and returns a DataFrame of (price, volume, revenue, margin) along with
    optimal indices for revenue and margin.
    """
    prices   = np.linspace(price_min, price_max, n_points)
    is_peak  = 1 if month in [10, 11, 12, 1] else 0
    is_wkend = 0  

    rows = pd.DataFrame({
        "our_price":        prices,
        "competitor_price": competitor_price,
        "price_gap":        competitor_price - prices,
        "price_ratio":      prices / competitor_price,
        "price_discount":   (competitor_price - prices) / competitor_price,
        "inventory_level":  inventory_level,
        "inv_log":          np.log1p(inventory_level),
        "month":            month,
        "weekday":          3,           
        "is_festive":       is_festive,
        "promo_active":     promo_active,
        "is_peak_season":   is_peak,
        "is_weekend":       is_wkend,
        "channel_enc":      CH_MAP[channel],
        "region_enc":       RG_MAP[region],
        "sku_enc":          SK_MAP[sku],
    })[FEATURES]

    volumes  = model.predict(rows).clip(0)
    revenues = prices * volumes
    margins  = (prices - cost_price) * volumes

    results = pd.DataFrame({
        "price":   prices,
        "volume":  volumes,
        "revenue": revenues,
        "margin":  margins,
    })

    opt_rev_idx = results["revenue"].idxmax()
    opt_mar_idx = results["margin"].idxmax()

    return results, opt_rev_idx, opt_mar_idx

scenarios = [
    ("General Trade",  "North",  "SKU_A (250ml)", 120,  500,  10,    1,    0),
    ("Modern Trade",   "South",  "SKU_B (500ml)", 115,  350,   6,    0,    1),
    ("E-Commerce",     "West",   "SKU_C (1L)",    140,  900,  11,    1,    1),
    ("Wholesale",      "East",   "SKU_A (250ml)", 100,  200,   3,    0,    0),
    ("General Trade",  "South",  "SKU_C (1L)",    130,  600,   8,    0,    1),
    ("E-Commerce",     "North",  "SKU_B (500ml)", 125,  750,  12,    1,    1),
]

print(f"\n{'='*72}")
print("  DYNAMIC PRICING RECOMMENDATIONS")
print(f"{'='*72}")
header = f"{'SKU':<18} {'Channel':<16} {'Reg':<6} {'Comp ₹':>7} {'Opt ₹':>7} {'Vol':>6} {'Rev ₹':>10} {'Margin ₹':>10}"
print(header)
print("-" * 72)

all_curves = []
for ch, rg, sku, comp, inv, mon, fest, promo in scenarios:
    res, ri, mi = find_optimal_price(ch, rg, sku, comp, inv, mon, fest, promo)
    opt = res.iloc[ri]
    print(
        f"{sku:<18} {ch:<16} {rg:<6} "
        f"₹{comp:>5.0f}  ₹{opt['price']:>5.1f}  "
        f"{opt['volume']:>5.0f}  ₹{opt['revenue']:>9,.0f}  ₹{opt['margin']:>9,.0f}"
    )
    all_curves.append((ch, rg, sku, comp, res, ri, mi))

print("=" * 72)

print("\n[5/5] Generating visualizations...")

COLOR_REV  = "#2563EB"   
COLOR_MAR  = "#16A34A"   
COLOR_VOL  = "#D97706"   
COLOR_OPT  = "#DC2626"   
BG         = "#F8FAFC"
GRID_COLOR = "#E2E8F0"

fig = plt.figure(figsize=(18, 14), facecolor=BG)
fig.suptitle(
    "FMCG Dynamic Pricing Engine — XGBoost",
    fontsize=17, fontweight="bold", y=0.98, color="#1E293B"
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

ax1 = fig.add_subplot(gs[0, :2])
ch, rg, sku, comp, res, ri, mi = all_curves[1]   
ax2_twin = ax1.twinx()
l1, = ax1.plot(res["price"], res["revenue"] / 1000, color=COLOR_REV, lw=2.2, label="Revenue (₹K)")
l2, = ax2_twin.plot(res["price"], res["margin"] / 1000, color=COLOR_MAR, lw=2.2, ls="--", label="Margin (₹K)")
ax1.axvline(res.iloc[ri]["price"], color=COLOR_OPT, ls=":", lw=1.8, label=f"Opt Price ₹{res.iloc[ri]['price']:.1f}")
ax1.axvline(comp, color="#64748B", ls=":", lw=1.5, label=f"Comp Price ₹{comp}")
ax1.set_facecolor(BG)
ax1.set_title(f"Revenue & Margin Curve — {ch}, {rg}", fontweight="bold")
ax1.set_xlabel("Our Price (₹)")
ax1.set_ylabel("Revenue (₹ Thousands)", color=COLOR_REV)
ax2_twin.set_ylabel("Margin (₹ Thousands)", color=COLOR_MAR)
lines = [l1, l2] + ax1.get_lines()[1:]
ax1.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")
ax1.grid(color=GRID_COLOR, linestyle="-")

ax3 = fig.add_subplot(gs[0, 2])
ch, rg, sku, comp, res, ri, mi = all_curves[0]   # General Trade North
ax3.plot(res["price"], res["volume"], color=COLOR_VOL, lw=2)
ax3.axvline(res.iloc[ri]["price"], color=COLOR_OPT, ls=":", lw=1.8)
ax3.set_facecolor(BG)
ax3.set_title(f"Demand Curve\n{ch}, {rg}", fontweight="bold", fontsize=9)
ax3.set_xlabel("Price (₹)")
ax3.set_ylabel("Volume (units)")
ax3.grid(color=GRID_COLOR)

ax4 = fig.add_subplot(gs[1, :])
fi = (
    pd.Series(model.feature_importances_, index=FEATURES)
    .sort_values(ascending=True)
)
colors_fi = [COLOR_REV if "price" in f else COLOR_MAR if "inv" in f
             else COLOR_VOL if f in ("channel_enc", "region_enc", "sku_enc")
             else "#94A3B8" for f in fi.index]
bars = ax4.barh(fi.index, fi.values, color=colors_fi, edgecolor="white", height=0.65)
ax4.set_facecolor(BG)
ax4.set_title("Feature Importance (XGBoost)", fontweight="bold")
ax4.set_xlabel("Importance Score")
ax4.grid(axis="x", color=GRID_COLOR)
for bar, val in zip(bars, fi.values):
    ax4.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
             f"{val:.3f}", va="center", fontsize=7.5, color="#374151")

ax5 = fig.add_subplot(gs[2, 0])
sample = np.random.choice(len(y_test), 300, replace=False)
ax5.scatter(np.array(y_test)[sample], y_pred[sample],
            alpha=0.4, color="#7C3AED", s=18, edgecolors="none")
mn, mx = y_test.min(), y_test.max()
ax5.plot([mn, mx], [mn, mx], "r--", lw=1.5)
ax5.set_facecolor(BG)
ax5.set_title(f"Actual vs Predicted\nR²={r2:.4f}  MAE={mae:.1f}", fontweight="bold", fontsize=9)
ax5.set_xlabel("Actual Volume")
ax5.set_ylabel("Predicted Volume")
ax5.grid(color=GRID_COLOR)

ax6 = fig.add_subplot(gs[2, 1:])
heatmap_data = np.zeros((len(CHANNELS), len(REGIONS)))
for ci, ch in enumerate(CHANNELS):
    for ri_idx, rg in enumerate(REGIONS):
        r, oi, _ = find_optimal_price(
            ch, rg, "SKU_B (500ml)", 115, 400, 6, 0, 0
        )
        heatmap_data[ci, ri_idx] = r.iloc[oi]["price"]

hm = ax6.imshow(heatmap_data, cmap="YlGn", aspect="auto")
ax6.set_xticks(range(len(REGIONS)))
ax6.set_yticks(range(len(CHANNELS)))
ax6.set_xticklabels(REGIONS, fontsize=9)
ax6.set_yticklabels([c.replace(" ", "\n") for c in CHANNELS], fontsize=8)
for ci in range(len(CHANNELS)):
    for ri_idx in range(len(REGIONS)):
        ax6.text(ri_idx, ci, f"₹{heatmap_data[ci, ri_idx]:.0f}",
                 ha="center", va="center", fontsize=9, fontweight="bold", color="#1E293B")
plt.colorbar(hm, ax=ax6, label="Optimal Price (₹)")
ax6.set_title("Optimal Price Heatmap\nSKU_B | No Promo | Month 6", fontweight="bold", fontsize=9)

output_path = "/mnt/user-data/outputs/dynamic_pricing_engine.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=BG)
print(f"\n✅ Visualization saved.")
print("\n" + "=" * 60)
print("  DONE — Dynamic Pricing Engine complete!")
print("=" * 60)