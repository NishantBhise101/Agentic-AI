#API endpoints added

import io
import re
import math
from typing import Tuple

import pandas as pd
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from ortools.sat.python import cp_model


# FastAPI app

app = FastAPI(title="Planning Agent API")


# Helpers

def norm_col(c: str) -> str:
    c = str(c).strip().replace("\n", " ").replace("\r", " ")
    c = re.sub(r"\s+", " ", c)
    return c.lower()


def pick_col(df: pd.DataFrame, candidates):
    col_map = {norm_col(c): c for c in df.columns}
    for cand in candidates:
        if norm_col(cand) in col_map:
            return col_map[norm_col(cand)]
    return None



# Planner

def generate_plan_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:

    logs = []
    logs.append("Planning started")

    part_col = pick_col(df, ["Part_No", "Part No"])
    machine_col = pick_col(df, ["Machine_Mapped", "Machine Mapped"])
    demand_col = pick_col(df, ["JaP_Monthly_Plan", "JaP Monthly Plan"])

    if None in (part_col, machine_col, demand_col):
        raise ValueError("Required columns missing")

    day_columns = [c for c in df.columns if c not in (part_col, machine_col, demand_col)]
    num_days = len(day_columns)

    MAX_DELAY = 2

    cust_req = {}
    for i, row in df.iterrows():
        for d, col in enumerate(day_columns):
            try:
                val = int(float(row[col]))
            except Exception:
                val = 0
            cust_req[(i, d)] = max(0, val)

    deadline_index = {}
    for i, row in df.iterrows():
        last_day = max(
            (d for d in range(num_days) if cust_req[(i, d)] > 0),
            default=num_days - 1,
        )
        deadline_index[i] = last_day

    logs.append("Deadline detection complete")

    WEEKDAY_CAP = 42500
    SUNDAY_CAP = 30000

    day_caps = [
        SUNDAY_CAP if (hasattr(c, "weekday") and c.weekday() == 6) else WEEKDAY_CAP
        for c in day_columns
    ]

    total_demand = float(df[demand_col].sum())
    avg = total_demand / num_days
    avg_low = math.floor(avg * 0.80)
    avg_high = math.ceil(avg * 1.20)

    model = cp_model.CpModel()

    ODD_THRESHOLD = 1200

    mult = {}
    rem_on_day = {}
    has_rem = {}

    odd_choice = {}
    odd_700_choice = {}
    odd_rem_choice = {}

    row_batch = {}

    obj_terms = []

    for i, row in df.iterrows():

        machine = str(row[machine_col]).strip()
        demand = int(row[demand_col])

        batch = 1000 if machine == "OPCON" else 700
        row_batch[i] = batch

        if demand < ODD_THRESHOLD:

            if machine == "OPCON" or demand <= 700:

                for d in range(num_days):
                    odd_choice[(i, d)] = model.NewBoolVar(f"odd_{i}_{d}")

                model.Add(sum(odd_choice[(i, d)] for d in range(num_days)) == 1)

            else:

                for d in range(num_days):
                    odd_700_choice[(i, d)] = model.NewBoolVar(f"odd700_{i}_{d}")
                    odd_rem_choice[(i, d)] = model.NewBoolVar(f"oddrem_{i}_{d}")

                model.Add(sum(odd_700_choice[(i, d)] for d in range(num_days)) == 1)
                model.Add(sum(odd_rem_choice[(i, d)] for d in range(num_days)) == 1)

        else:

            max_mult = demand // batch + 30
            remainder_val = demand % batch

            for d in range(num_days):

                mult[(i, d)] = model.NewIntVar(0, max_mult, f"m_{i}_{d}")
                has_rem[(i, d)] = model.NewBoolVar(f"hr_{i}_{d}")

                rem_on_day[(i, d)] = model.NewIntVar(0, remainder_val, f"rem_{i}_{d}")

                model.Add(rem_on_day[(i, d)] == remainder_val * has_rem[(i, d)])

            if remainder_val == 0:

                for d in range(num_days):
                    model.Add(has_rem[(i, d)] == 0)

            else:

                model.Add(sum(has_rem[(i, d)] for d in range(num_days)) == 1)

            full_batches_needed = (demand - remainder_val) // batch

            model.Add(sum(mult[(i, d)] for d in range(num_days)) == full_batches_needed)

            max_mult_i = model.NewIntVar(0, max_mult, f"maxmult_{i}")

            for d in range(num_days):
                model.Add(max_mult_i >= mult[(i, d)])

            obj_terms.append(1000 * max_mult_i)

            for d in range(num_days):
                obj_terms.append(-5 * (d + 1) * has_rem[(i, d)])

    max_odd_day = model.NewIntVar(0, len(df) * 2, "max_odd_day")

    for d in range(num_days):

        pieces = []

        for i, row in df.iterrows():

            demand = int(row[demand_col])
            machine = str(row[machine_col]).strip()

            if demand < ODD_THRESHOLD:

                if machine == "OPCON" or demand <= 700:
                    pieces.append(odd_choice[(i, d)])

                else:
                    pieces.append(odd_700_choice[(i, d)])
                    pieces.append(odd_rem_choice[(i, d)])

        if pieces:
            model.Add(max_odd_day >= sum(pieces))

    obj_terms.append(50 * max_odd_day)

    def prod_expr(i, demand, machine, batch, d):

        if demand < ODD_THRESHOLD:

            if machine == "OPCON" or demand <= 700:
                return demand * odd_choice[(i, d)]

            else:
                return (
                    700 * odd_700_choice[(i, d)]
                    + (demand - 700) * odd_rem_choice[(i, d)]
                )

        else:

            return mult[(i, d)] * batch + rem_on_day[(i, d)]

    for i, row in df.iterrows():

        demand = int(row[demand_col])
        machine = str(row[machine_col]).strip()
        batch = row_batch[i]

        cum_req = 0

        for d in range(num_days):

            cum_req += cust_req[(i, d)]

            if cum_req == 0:
                continue

            prod_end = min(d + MAX_DELAY, num_days - 1)

            prod_terms = [
                prod_expr(i, demand, machine, batch, d2)
                for d2 in range(prod_end + 1)
            ]

            model.Add(sum(prod_terms) >= cum_req)

    for d in range(num_days):

        daily = sum(
            prod_expr(
                i,
                int(row[demand_col]),
                str(row[machine_col]).strip(),
                row_batch[i],
                d,
            )
            for i, row in df.iterrows()
        )

        model.Add(daily <= day_caps[d])
        model.Add(daily >= avg_low)
        model.Add(daily <= avg_high)

    model.Minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60
    solver.parameters.num_search_workers = 8

    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError("No feasible solution found")

    out_df = df.copy()

    for i, row in out_df.iterrows():

        demand = int(row[demand_col])
        machine = str(row[machine_col]).strip()
        batch = row_batch[i]

        for d in range(num_days):

            if demand < ODD_THRESHOLD:

                if machine == "OPCON" or demand <= 700:
                    qty = demand * solver.Value(odd_choice[(i, d)])

                else:
                    qty = (
                        700 * solver.Value(odd_700_choice[(i, d)])
                        + (demand - 700) * solver.Value(odd_rem_choice[(i, d)])
                    )

            else:

                qty = (
                    solver.Value(mult[(i, d)]) * batch
                    + solver.Value(rem_on_day[(i, d)])
                )

            out_df.at[i, day_columns[d]] = int(qty)

    return out_df, "Planning completed"



# Excel Export

def df_to_excel_bytes(df: pd.DataFrame):

    buf = io.BytesIO()

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Planned")

    return buf.getvalue()

# -----------------------------
# Agent Logic
# -----------------------------

from datetime import datetime

IGNORE_COLS = [
    "Part_No",
    "Part No",
    "Machine_Mapped",
    "Machine Mapped",
    "JaP_Monthly_Plan",
    "JaP Monthly Plan",
]

def get_day_columns(df):
    return [c for c in df.columns if c not in IGNORE_COLS]


def observe_backlog(planned_df, live_df):
    day_cols = get_day_columns(planned_df)

    # detect last date with live production
    last_live_date = None

    for col in day_cols:
        if col in live_df.columns:
            if live_df[col].fillna(0).sum() > 0:
                try:
                    last_live_date = pd.to_datetime(col).date()
                except:
                    continue

    if last_live_date is None:
        raise ValueError("No live production data found")

    planned_total = 0
    live_total = 0

    for col in day_cols:

        try:
            day = pd.to_datetime(col).date()
        except:
            continue

        if day <= last_live_date:

            planned_total += planned_df[col].fillna(0).sum()

            if col in live_df.columns:
                live_total += live_df[col].fillna(0).sum()

    backlog = planned_total - live_total

    return float(planned_total), float(live_total), float(backlog), last_live_date

def choose_strategy(backlog):

    if backlog > 2000:
        return "backlog_recovery"

    if backlog > 100:
        return "reoptimize"

    if backlog < -2000:
        return "reduce_future_production"

    if backlog < -100:
        return "adjust_plan"

    return "no_action"

def partwise_backlog(planned_df, live_df, last_live_date):

    part_col = pick_col(planned_df, ["Part_No", "Part No"])
    day_cols = get_day_columns(planned_df)

    results = []

    for i, row in planned_df.iterrows():

        part = row[part_col]

        planned_sum = 0
        live_sum = 0

        for col in day_cols:

            try:
                day = pd.to_datetime(col).date()
            except:
                continue

            if day <= last_live_date:

                planned_val = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(planned_val):
                    planned_val = 0

                planned_sum += planned_val

                if col in live_df.columns:

                    live_val = pd.to_numeric(live_df.loc[i, col], errors="coerce")

                    if pd.isna(live_val):
                        live_val = 0

                    live_sum += live_val

        diff = planned_sum - live_sum

        results.append({
            "part": part,
            "planned": float(planned_sum),
            "live": float(live_sum),
            "difference": float(diff)
        })

    return results

def daywise_deviation(planned_df, live_df, last_live_date):

    day_cols = get_day_columns(planned_df)

    results = []

    for col in day_cols:

        try:
            day = pd.to_datetime(col).date()
        except:
            continue

        if day <= last_live_date:

            planned_total = pd.to_numeric(planned_df[col], errors="coerce").fillna(0).sum()

            live_total = 0

            if col in live_df.columns:
                live_total = pd.to_numeric(live_df[col], errors="coerce").fillna(0).sum()

            diff = planned_total - live_total

            results.append({
                "date": str(day),
                "planned": float(planned_total),
                "live": float(live_total),
                "difference": float(diff)
            })

    return results

# REST API endpoint

@app.post("/generate-plan")
async def generate_plan(file: UploadFile = File(...)):

    contents = await file.read()

    df = pd.read_excel(io.BytesIO(contents))

    out_df, logs = generate_plan_df(df)

    excel_bytes = df_to_excel_bytes(out_df)

    return StreamingResponse(
        io.BytesIO(excel_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": "attachment; filename=Planning_Agent_Plan.xlsx"
        },
    )

@app.post("/agent/monitor")
async def monitor_agent(
    planned_file: UploadFile = File(...),
    live_file: UploadFile = File(...)
):

    planned_df = pd.read_excel(io.BytesIO(await planned_file.read()))
    live_df = pd.read_excel(io.BytesIO(await live_file.read()))

    planned_total, live_total, backlog, last_live_date = observe_backlog(planned_df, live_df)

    strategy = choose_strategy(backlog)

    part_data = partwise_backlog(planned_df, live_df, last_live_date)

    day_data = daywise_deviation(planned_df, live_df, last_live_date)

    return {
        "live_data_upto": str(last_live_date),
        "planned_till_that_date": planned_total,
        "live_till_that_date": live_total,
        "difference": backlog,
        "strategy": strategy,
        "partwise_analysis": part_data,
        "daywise_analysis": day_data
    }

@app.post("/agent/run")
async def run_agent(
    planned_file: UploadFile = File(...),
    live_file: UploadFile = File(...)
):

    planned_df = pd.read_excel(io.BytesIO(await planned_file.read()))
    live_df = pd.read_excel(io.BytesIO(await live_file.read()))

    # planned_total, live_total, backlog = observe_backlog(planned_df, live_df)
    planned_total, live_total, backlog, last_live_date = observe_backlog(planned_df, live_df)

    strategy = choose_strategy(backlog)

    if strategy == "no_action":

        return {
            "message": "Production aligned with plan",
            "planned_till_today": planned_total,
            "live_till_today": live_total,
            "backlog": backlog
        }

    # Agent calls optimizer
    new_plan_df, logs = generate_plan_df(planned_df)

    excel_bytes = df_to_excel_bytes(new_plan_df)

    return StreamingResponse(
        io.BytesIO(excel_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": "attachment; filename=Agent_New_Plan.xlsx"
        },
    )