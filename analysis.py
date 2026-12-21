#Import Libraries and Setup

import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns
import numpy as np
import plotly.graph_objects as go
from flask import Flask, render_template, request
import json




#Create Output Folder
os.makedirs("output", exist_ok=True)

#Load Dataset
df_time = pd.read_csv("only_road_accidents_data3.csv")   # for prediction
df = pd.read_csv("only_road_accidents_data_month2.csv", encoding="latin1")  # for charts

#Specify Columns....calculate average accidents per state for each time slot.
time_cols = [
    "0-3 hrs. (Night)", 
    "3-6 hrs. (Night)", 
    "6-9 hrs (Day)",
    "9-12 hrs (Day)", 
    "12-15 hrs (Day)", 
    "15-18 hrs (Day)",
    "18-21 hrs (Night)", 
    "21-24 hrs (Night)"
]



print("File loaded successfully!")
print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nYour column names are:")
for i, col in enumerate(df.columns):
    print(f"  [{i}] {col}")
print("\nFirst 3 rows:")
print(df.head(3).to_string())


month_cols = ["JANUARY","FEBRUARY","MARCH","APRIL","MAY","JUNE",
              "JULY","AUGUST","SEPTEMBER","OCTOBER","NOVEMBER","DECEMBER"]
month_data = df[month_cols].sum()

df["TOTAL_ACCIDENTS"] = df[month_cols].sum(axis=1)
ACCIDENT_COL = "TOTAL_ACCIDENTS"

STATE_COL    = "STATE/UT"             # column with state / region names
YEAR_COL     = "YEAR"              # column with year
DEATH_COL    = "Persons Killed"    # column with number of deaths
INJURY_COL   = "Persons Injured"   # column with number of injuries


# CHARTS








# ── Chart 1: Top 10 States by Total Accidents ─────────────────────────────────
top_states = df.groupby(STATE_COL)[ACCIDENT_COL].sum().nlargest(10) 
print(df.columns) 
print(df.head()) 
print(top_states) 
#finding the percentage 
total_acc = df[ACCIDENT_COL].sum()
top_states_percent = (top_states / total_acc) * 100

plt.style.use("dark_background")

plt.figure(figsize=(10,6))

ax = top_states_percent.plot(
    kind="bar",
    color="#006F8B",
    edgecolor="white"
)
# Titles & labels
plt.title("Top 10 States by Total Accidents", fontsize=16, fontweight="bold", pad=15)
plt.ylabel("Percentage (%)", fontsize=12, labelpad=15)
plt.xlabel("State", fontsize=12, labelpad=10)


# Axis styling
plt.xticks(rotation=35, ha="right", fontsize=10)
plt.yticks(fontsize=10)

# Grid (subtle)
plt.grid(axis="y", linestyle="--", alpha=0.3) #alpha is transapracy / optacity 

# Background tweak (optional but nice)
ax.set_facecolor("#0a0a0a")

# Add values on top of bars (add percentage values on bars )
for i, v in enumerate(top_states_percent):
    ax.text(i, v, f"{v:.1f}%", ha='center', va='bottom', fontsize=9, color="white")

# Layout fix
plt.tight_layout()
plt.subplots_adjust(left=0.15)
ax.text(
    1.02, 0.5,
    "Percentage Guide\n\n"
    "12%+  : Very High\n"
    "8–12% : High\n"
    "5–8%  : Moderate\n"
    "2–5%  : Low\n"
    "<2%   : Very Low",
    transform=ax.transAxes,
    fontsize=9,
    verticalalignment='center',
    bbox=dict(boxstyle='round', facecolor='black', alpha=0.6),
    color="white"
)

plt.savefig("output/chart1_top_states.png", dpi=300)

##plt.show()
plt.close()

print("\nSaved: chart1_top_states.png")







# ── Chart 2: Accidents Per Year ───────────────────────────────────────────────
yearly_acc = df.groupby(YEAR_COL)[ACCIDENT_COL].sum()

plt.style.use("dark_background")

plt.figure(figsize=(10,6))

ax = yearly_acc.plot(
    kind="line",
    marker="o",
    linewidth=2,
    color="#046A73"   # deep red line
)

#  Titles & labels
plt.title("Total Accidents Per Year", fontsize=16, fontweight="bold", pad=15)
plt.xlabel("Year", fontsize=12, labelpad=10)
plt.ylabel("Total Accidents", fontsize=12, labelpad=15)

#  Axis styling
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

# Grid (subtle)
plt.grid(axis="y", linestyle="--", alpha=0.3)

# Background
ax.set_facecolor("#0a0a0a")

# Add values on points
for x, y in zip(yearly_acc.index, yearly_acc.values):
    ax.text(x, y, str(int(y)), fontsize=9, ha='center', va='bottom', color="white")

# Layout fix
plt.tight_layout()
plt.subplots_adjust(left=0.15)

plt.savefig("output/chart2_accidents_per_year.png", dpi=300)
##plt.show()
plt.close()

print("Saved: chart2_accidents_per_year.png")







# ── heatmap ──────────────────────────────────────────────────
heatmap_data = df.groupby(STATE_COL)[month_cols].sum()
#already predefined 
plt.style.use("dark_background")

plt.figure(figsize=(12,8))

sns.heatmap(
    heatmap_data,
    cmap="Reds",
    linewidths=0.3,
    linecolor="#222",
    #add labels as accidents
    cbar_kws={'label': 'Accidents'}
)

plt.title("Seasonal Accident Risk (State vs Month)", fontsize=16, pad=15)
plt.xlabel("Month", labelpad=10)
plt.ylabel("State", labelpad=10)

plt.tight_layout()
plt.savefig("output/chart6_heatmap.png", dpi=300)
#plt.show()
plt.close()




# ── Chart 4: Accident Wheel Seasonal ──────────────────────────────
angles = np.linspace(0, 2*np.pi, len(month_data), endpoint=False)

total_acc = month_data.sum()
month_percent = (month_data / total_acc) * 1000
values = month_percent.values

# close the circle ..draw the circle
angles = np.concatenate((angles, [angles[0]]))
values = np.concatenate((values, [values[0]]))
import matplotlib.pyplot as plt
#predefined dark theme
plt.style.use("dark_background")

fig = plt.figure(figsize=(8,8))

#Make this plot circular (polar coordinates), not x-y grid.
ax = fig.add_subplot(111, polar=True)

ax.plot(angles, values, color="#005A8B", linewidth=2)
ax.fill(angles, values, color="#00768B", alpha=0.3)

for angle, val in zip(angles[:-1], month_percent.values):
    ax.text(angle, val + 0.5, f"{val:.1f}%", 
            ha='center', va='center', fontsize=10,fontweight='bold', color="white")

# labels
ax.set_xticks(angles[:-1])
ax.set_xticklabels(month_cols, fontsize=10, fontweight='bold', color="#e6ded6")
#adds breathing space
ax.tick_params(axis='x', pad=15)



plt.savefig("output/chart_season_wheel.png", dpi=300)
plt.show()
plt.close()




'''heatmap_data1 = df.groupby('A & N Islands')['JANUARY'].sum()

plt.figure()
heatmap_data1.plot(kind="bar")



plt.xlabel("Age")
plt.ylabel("Sales")

plt.savefig("output/riskchart.png")
plt.show() '''



#PREDICTION APP ---- TIME RISK PREDICTION
# create output folder
os.makedirs("output", exist_ok=True)
# group by state → average across years. (Calculate State Averages)
state_avg = df_time.groupby("STATE/UT")[time_cols].mean()

# total average
total_avg = state_avg.mean().mean()

# convert to dictionary (creating the risk dictionary)
data = {}

for state in state_avg.index:
    data[state] = {}
    for col in time_cols:
        val = state_avg.loc[state, col]
        risk = (val / total_avg) * 100
        data[state][col] = round(risk, 2)

# save to JSON (Saves the risk dictionary into a JSON file.)
with open("output/risk_data.json", "w") as f:
    json.dump(data, f, indent=4)





    

# Find max and min months
max_month = month_data.idxmax()
max_value = month_data.max()

min_month = month_data.idxmin()
min_value = month_data.min()

# Save to JSON
import json

data = {
    "highest_month": max_month,
    "highest_value": int(max_value),
    "lowest_month": min_month,
    "lowest_value": int(min_value)
}

with open("output/month_stats.json", "w") as f:
    json.dump(data, f)







