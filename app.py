import json
import math
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

# ==============================================================================
# PAGE CONFIG & SAFETY BANNER
# ==============================================================================
st.set_page_config(
    page_title="Career Venture Lab | PSY-4 (AP Statistics)",
    page_icon="📊",
    layout="wide",
)

st.warning(
    "SIMULATION & ETHICS NOTICE (PATHWAY PSY-4): Fictional nonclinical educational "
    "venture (Study Habits & Wellness Education Studio). Do NOT diagnose, recommend "
    "clinical treatment, collect personal health data, or claim this simulation proves "
    "clinical effectiveness. All baseline values are fictional teaching assumptions."
)


# ==============================================================================
# MONEY & DETERMINISTIC MATH HELPERS
# ==============================================================================
def to_cents(dollars: float | Decimal | str) -> int:
    d = Decimal(str(dollars)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(d * 100)


def from_cents(cents: int) -> float:
    return float(Decimal(cents) / Decimal(100))


def fmt_usd(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    abs_c = abs(cents)
    return f"{sign}${abs_c // 100:,}.{abs_c % 100:02d}"


def generate_psy_experiment(seed: int = 2027) -> pd.DataFrame:
    """Shared handbook synthetic experiment generator (p. 72) for PSY-4."""
    rng = np.random.default_rng(seed)
    group = np.array(["A"] * 40 + ["B"] * 40)
    success = np.r_[
        rng.permutation([1] * 12 + [0] * 28),
        rng.permutation([1] * 20 + [0] * 20),
    ]
    df = pd.DataFrame(
        {
            "prospect_id": [f"P{i:03d}" for i in range(1, 81)],
            "message": group,
            "enrolled_in_workshop": success,
        }
    )
    return df.iloc[rng.permutation(80)].reset_index(drop=True)


# ==============================================================================
# INITIAL STATE & SCHEMA
# ==============================================================================
def get_default_state() -> dict:
    return {
        "team_id": "TEAM-PSY-01",
        "course": "AP Statistics",
        "pathway_id": "PSY-4",
        "business_name": "Study Habits & Wellness Education Studio",
        "snapshot_id": "SNAP-001",
        "state_version": 1,
        "simulation_date": "2027-01-31",
        "base_period": "Monthly",
        "working_days": 20,
        "currency": "USD",
        "selected_skill": "Experimental Design & Inference for Proportions",
        "selected_level": "Foundation",
        "random_seed": 2027,
        # Startup balances (PSY package p. 88)
        "funding": {
            "owner_contribution_cents": 500000,   # $5,000.00
            "equipment_assets_cents": 70000,      # $700.00
            "pre_opening_expense_cents": 130000,  # $1,300.00
            "opening_inventory_cents": 0,         # $0.00
            "opening_cash_cents": 300000,         # $3,000.00
            "retained_earnings_cents": -130000,   # -$1,300.00
            "loan_principal_cents": 0,
        },
        # Current cash & cumulative balances
        "current_cash_cents": 300000,
        "current_debt_cents": 0,
        # Operational & pricing parameters (PSY package p. 88)
        "params": {
            "base_price_cents": 3000,  # $30.00
            "D0": 70,                  # requested seats/month
            "staff_hours": 25.0,       # productive hours/month
            "hours_per_unit": 0.5,     # productive hours/seat
            "program_seats": 50,       # monthly venue seat cap
            "completion_rate": 0.80,   # quality metric [0, 1]
            "satisfaction_mean": 4.2,  # supplied survey summary [1, 5]
        },
        # Editable cost lines (PSY package p. 88)
        "variable_costs_cents": {
            "facilitator_delivery": 300,  # $3.00
            "materials": 200,             # $2.00
            "survey_processing": 100,     # $1.00
        },
        "fixed_costs_cents": {
            "venue": 20000,          # $200.00
            "software": 10000,       # $100.00
            "accessibility": 15000,  # $150.00
            "admin": 10000,          # $100.00
        },
        "ledger": [],
        "processed_run_ids": [],
        "campaigns": [],
        "decisions": [],
        "assumptions": [
            "Nonclinical educational workshops only (Study-strategy workshop, time-management seminar, stress-awareness education).",
            "Revenue is recognized upon program seat delivery; noncompletion does not trigger automatic refund.",
            "Baseline tax, depreciation, and loan interest are disabled (not modeled) unless explicitly enabled.",
            "All starter figures are fictional teaching defaults.",
        ],
    }


if "biz_state" not in st.session_state:
    st.session_state.biz_state = get_default_state()
state = st.session_state.biz_state


# ==============================================================================
# DETERMINISTIC MONTHLY SIMULATION ENGINE (PSY PACKAGE p. 89)
# ==============================================================================
def simulate_period(
    sim_date: str,
    requested: int,
    ad_cost_cents: int,
    run_id: str,
    capacity_override: int | None = None,
    refund_cents: int = 0,
    loan_cash_cents: int = 0,
    principal_repay_cents: int = 0,
    interest_cents: int = 0,
    additional_capex_cents: int = 0,
) -> tuple[bool, str]:
    if run_id in state["processed_run_ids"]:
        return False, f"Duplicate run_id '{run_id}' rejected. No transactions created."

    p = state["params"]
    if capacity_override is not None:
        derived_cap = int(capacity_override)
        mode_label = "FIXTURE_OVERRIDE"
    else:
        staff_cap = math.floor(p["staff_hours"] / p["hours_per_unit"])
        derived_cap = min(staff_cap, int(p["program_seats"]))
        mode_label = "NORMAL_DERIVED"

    sold = min(int(requested), derived_cap)
    unserved_demand = max(0, int(requested) - sold)
    completed = math.floor(sold * float(p["completion_rate"]))

    unit_var_cents = sum(state["variable_costs_cents"].values())
    fixed_exp_cents = sum(state["fixed_costs_cents"].values())

    revenue_cents = sold * p["base_price_cents"] - refund_cents
    variable_exp_cents = sold * unit_var_cents
    operating_profit_cents = (
        revenue_cents - variable_exp_cents - fixed_exp_cents - ad_cost_cents
    )
    net_profit_cents = operating_profit_cents - interest_cents

    opening_cash = state["current_cash_cents"]
    closing_cash = (
        opening_cash
        + revenue_cents
        - variable_exp_cents
        - fixed_exp_cents
        - ad_cost_cents
        - interest_cents
        - principal_repay_cents
        - additional_capex_cents
        + loan_cash_cents
    )

    entry = {
        "run_id": run_id,
        "date": sim_date,
        "mode": mode_label,
        "requested": int(requested),
        "capacity": derived_cap,
        "sold": sold,
        "unserved_demand": unserved_demand,
        "completed": completed,
        "completion_rate": p["completion_rate"],
        "satisfaction_mean": p["satisfaction_mean"],
        "unit_price_cents": p["base_price_cents"],
        "revenue_cents": revenue_cents,
        "variable_exp_cents": variable_exp_cents,
        "fixed_exp_cents": fixed_exp_cents,
        "ad_cost_cents": ad_cost_cents,
        "interest_cents": interest_cents,
        "total_operating_exp_cents": variable_exp_cents + fixed_exp_cents + ad_cost_cents,
        "operating_profit_cents": operating_profit_cents,
        "net_profit_cents": net_profit_cents,
        "opening_cash_cents": opening_cash,
        "closing_cash_cents": closing_cash,
        "state_version": state["state_version"],
    }

    state["ledger"].append(entry)
    state["processed_run_ids"].append(run_id)
    state["current_cash_cents"] = closing_cash
    state["current_debt_cents"] += loan_cash_cents - principal_repay_cents
    state["state_version"] += 1
    state["snapshot_id"] = f"SNAP-{state['state_version']:03d}"

    return True, f"Recorded run '{run_id}' ({mode_label}). Advanced to v{state['state_version']}."


# ==============================================================================
# SIDEBAR: PERSISTENT RECORD, SAVE/LOAD JSON, VERSION & TEAM VALIDATION
# ==============================================================================
with st.sidebar:
    st.header("System State & Persistence")
    st.markdown(
        f"**Team ID:** `{state['team_id']}`  \n"
        f"**Pathway:** `{state['pathway_id']}` ({state['course']})  \n"
        f"**State Version:** `v{state['state_version']}`  \n"
        f"**Snapshot ID:** `{state['snapshot_id']}`  \n"
        f"**Current Cash:** `{fmt_usd(state['current_cash_cents'])}`"
    )

    if state["current_cash_cents"] < 60000:
        st.error("⚠️ CASH ALERT: Spendable cash is below $600.00 threshold!")

    st.divider()
    st.subheader("Export Snapshot (JSON)")
    snapshot_json = json.dumps(state, indent=2)
    st.download_button(
        label="Download State JSON",
        data=snapshot_json,
        file_name=f"{state['team_id']}_v{state['state_version']}.json",
        mime="application/json",
    )

    st.subheader("Restore / Validate Import")
    uploaded_json = st.file_uploader("Upload Snapshot JSON", type=["json"])
    if uploaded_json is not None:
        try:
            incoming = json.load(uploaded_json)
            if incoming.get("team_id") != state["team_id"]:
                st.error(
                    f"REJECTED: Team ID mismatch (Expected '{state['team_id']}', got '{incoming.get('team_id')}')."
                )
            elif incoming.get("pathway_id") != "PSY-4":
                st.error("REJECTED: Pathway ID must be 'PSY-4'.")
            elif incoming.get("state_version", 0) < state["state_version"]:
                st.error(
                    f"REJECTED STALE VERSION: Incoming v{incoming.get('state_version')} is older than current v{state['state_version']}."
                )
            else:
                if st.button("Confirm Restore Snapshot"):
                    st.session_state.biz_state = incoming
                    st.success("Snapshot restored and reconciled.")
                    st.rerun()
        except Exception as e:
            st.error(f"Invalid JSON file: {e}")

    st.divider()
    if st.button("Reset to Post-Startup Baseline ($3,000 Cash)"):
        st.session_state.biz_state = get_default_state()
        st.rerun()


# ==============================================================================
# MAIN NAVIGATION TABS (STAGE 1 CORE + AP STATS PANEL)
# ==============================================================================
st.title("Study Habits & Wellness Education Studio (`PSY-4`)")
st.caption("Career Venture Lab • Stage 1 Core Dashboard • AP Statistics Pathway")

tabs = st.tabs(
    [
        "1. Overview & System Map",
        "2. Inputs, Capital & Simulation",
        "3. Math Skills & Challenge Level (AP Stats)",
        "4. Ledger & Reconciled Reports",
        "5. Acceptance Tests & Verification",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: OVERVIEW & SYSTEM MAP
# ------------------------------------------------------------------------------
with tabs[0]:
    col1, col2, col3, col4 = st.columns(4)
    unit_var = sum(state["variable_costs_cents"].values())
    fixed_tot = sum(state["fixed_costs_cents"].values())
    derived_cap = min(
        math.floor(state["params"]["staff_hours"] / state["params"]["hours_per_unit"]),
        state["params"]["program_seats"],
    )

    col1.metric("Post-Startup / Current Cash", fmt_usd(state["current_cash_cents"]))
    col2.metric("Monthly Seat Capacity", f"{derived_cap} seats")
    col3.metric(
        "Unit Price / Variable Cost",
        f"{fmt_usd(state['params']['base_price_cents'])} / {fmt_usd(unit_var)}",
    )
    col4.metric("Monthly Fixed Cost", fmt_usd(fixed_tot))

    st.subheader("Departmental System Map & Feedback Loop")
    st.info(
        "Data Flow: `[Marketing Studio (Manual Draft/Approval)]` ➔ Campaign Cost & Reach ➔ "
        "`[Demand & Operations Engine (Deterministic)]` ➔ Capacity Cap (`min(staff_hrs/0.5, seats)`) ➔ "
        "`[Ledger & Cash Reconciliation]` ➔ Completion (`0.80`) & Satisfaction (`4.2/5`) ➔ "
        "`[Independent Student Reviewer & AP Stats Panel]` (Feedback loop to next round assumptions)."
    )

    st.markdown("### Active Business Offerings (Nonclinical Educational Programs)")
    st.table(
        pd.DataFrame(
            [
                {
                    "Offering": "Study-Strategy Workshop (Primary Acceptance Model)",
                    "Unit": "Program Seat",
                    "Base Price": fmt_usd(state["params"]["base_price_cents"]),
                },
                {
                    "Offering": "Time-Management Seminar (Future Allocation)",
                    "Unit": "Program Seat",
                    "Base Price": fmt_usd(state["params"]["base_price_cents"]),
                },
                {
                    "Offering": "General Stress-Awareness Education (Future Allocation)",
                    "Unit": "Program Seat",
                    "Base Price": fmt_usd(state["params"]["base_price_cents"]),
                },
            ]
        )
    )

# ------------------------------------------------------------------------------
# TAB 2: INPUTS, CAPITAL & SIMULATION RUNNER
# ------------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Startup Financing & Opening Balance Reconciliation")
    f_data = state["funding"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Item": "Owner Contribution (Equity)",
                    "Amount": fmt_usd(f_data["owner_contribution_cents"]),
                    "Accounting Classification": "Paid-In Equity",
                },
                {
                    "Item": "Equipment Assets",
                    "Amount": fmt_usd(f_data["equipment_assets_cents"]),
                    "Accounting Classification": "Non-Current Asset",
                },
                {
                    "Item": "Pre-Opening Expense",
                    "Amount": fmt_usd(f_data["pre_opening_expense_cents"]),
                    "Accounting Classification": "Retained Earnings (-)",
                },
                {
                    "Item": "Post-Startup Spendable Cash",
                    "Amount": fmt_usd(f_data["opening_cash_cents"]),
                    "Accounting Classification": "Current Asset (Cash)",
                },
            ]
        ),
        use_container_width=True,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Operational & Cost Parameters")
        new_price = st.number_input(
            "Program Seat Price ($)",
            min_value=1.0,
            value=from_cents(state["params"]["base_price_cents"]),
            step=1.0,
        )
        new_d0 = st.number_input(
            "Baseline Requested Demand (D0 seats/mo)",
            min_value=0,
            value=int(state["params"]["D0"]),
            step=1,
        )
        new_staff_hrs = st.number_input(
            "Facilitator Staff Hours / Month",
            min_value=0.0,
            value=float(state["params"]["staff_hours"]),
            step=1.0,
        )
        new_hrs_unit = st.number_input(
            "Hours per Seat",
            min_value=0.1,
            value=float(state["params"]["hours_per_unit"]),
            step=0.1,
        )
        new_seats = st.number_input(
            "Monthly Program Seat Cap",
            min_value=0,
            value=int(state["params"]["program_seats"]),
            step=1,
        )
        new_comp = st.slider(
            "Completion Rate (Quality Metric)",
            0.0,
            1.0,
            float(state["params"]["completion_rate"]),
            0.05,
        )

        if st.button("Save Parameter Updates"):
            state["params"]["base_price_cents"] = to_cents(new_price)
            state["params"]["D0"] = int(new_d0)
            state["params"]["staff_hours"] = float(new_staff_hrs)
            state["params"]["hours_per_unit"] = float(new_hrs_unit)
            state["params"]["program_seats"] = int(new_seats)
            state["params"]["completion_rate"] = float(new_comp)
            st.success("Parameters updated (no ledger transactions created).")
            st.rerun()

    with c_right:
        st.subheader("Advance Simulation (One Period Step)")
        with st.form("advance_sim_form"):
            sim_date = st.text_input("Period End Date (YYYY-MM-DD)", value="2027-01-31")
            run_id = st.text_input("Unique Run ID", value=f"RUN-{state['state_version']:03d}")
            req_units = st.number_input(
                "Requested Seats This Month",
                min_value=0,
                value=int(state["params"]["D0"]),
                step=1,
            )
            ad_spend = st.number_input(
                "Approved Own-Business Campaign Expense ($)",
                min_value=0.0,
                value=0.0,
                step=10.0,
            )
            loan_in = st.number_input(
                "New Loan Proceeds ($ - Cash & Debt only)",
                min_value=0.0,
                value=0.0,
                step=50.0,
            )
            submitted = st.form_submit_button("Approve & Advance Simulation Once")

        if submitted:
            ok, msg = simulate_period(
                sim_date=sim_date,
                requested=int(req_units),
                ad_cost_cents=to_cents(ad_spend),
                run_id=run_id.strip(),
                loan_cash_cents=to_cents(loan_in),
            )
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

# ------------------------------------------------------------------------------
# TAB 3: MATH SKILLS & CHALLENGE LEVEL PANEL (AP STATISTICS ADAPTER p. 71)
# ------------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Persistent Math Skills & Challenge Level Panel — AP Statistics (`PSY-4`)")
    level = st.radio(
        "Select Teacher-Approved Challenge Level:",
        ["Foundation", "Applied", "Advanced"],
        index=["Foundation", "Applied", "Advanced"].index(state["selected_level"]),
        horizontal=True,
    )
    state["selected_level"] = level

    exp_df = generate_psy_experiment(seed=state["random_seed"])
    n_a = int((exp_df["message"] == "A").sum())
    n_b = int((exp_df["message"] == "B").sum())
    x_a = int(exp_df.loc[exp_df["message"] == "A", "enrolled_in_workshop"].sum())
    x_b = int(exp_df.loc[exp_df["message"] == "B", "enrolled_in_workshop"].sum())
    p_a = x_a / n_a
    p_b = x_b / n_b
    diff = p_b - p_a

    st.markdown(
        f"**Course:** AP Statistics | **Pathway:** PSY-4 | **Active Level:** `{level}`  \n"
        "**Business Question:** Does Invitation Message B produce a higher workshop enrollment proportion than Message A?  \n"
        "**Disclosure:** `experiment.csv` (seed = `2027`) is a synthetic randomized experiment for statistical skill training."
    )

    if level == "Foundation":
        st.markdown("#### Foundation Task: Study Design, Exploratory Display & Summary Statistics")
        st.markdown(
            "- **Experimental Units:** 80 fictional prospective program participants (`P001`–`P080`).\n"
            "- **Explanatory Variable:** Invitation Message (`A` vs. `B`, randomly assigned, 40 per group).\n"
            "- **Response Variable:** Enrolled in Study-Strategy Workshop (`1 = Yes`, `0 = No`)."
        )
        summary_tbl = pd.DataFrame(
            [
                {
                    "Group": "Message A",
                    "n": n_a,
                    "Successes (Enrolled)": x_a,
                    "Failures": n_a - x_a,
                    "Sample Proportion (p̂)": f"{p_a:.3f}",
                },
                {
                    "Group": "Message B",
                    "n": n_b,
                    "Successes (Enrolled)": x_b,
                    "Failures": n_b - x_b,
                    "Sample Proportion (p̂)": f"{p_b:.3f}",
                },
                {
                    "Group": "Difference (B - A)",
                    "n": 80,
                    "Successes (Enrolled)": x_b - x_a,
                    "Failures": "-",
                    "Sample Proportion (p̂)": f"{diff:+.3f}",
                },
            ]
        )
        st.table(summary_tbl)

        fig = px.bar(
            summary_tbl.iloc[:2],
            x="Group",
            y="Successes (Enrolled)",
            text="Sample Proportion (p̂)",
            title="Synthetic Randomized Invitation Experiment: Workshop Enrollments (n = 80)",
            range_y=[0, 40],
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "Transfer Check (Individual Defense): Because treatments were randomly assigned to volunteers, "
            "a statistically significant difference supports cause-and-effect for similar prospective students, "
            "but does not generalize to populations outside the volunteer pool."
        )

    elif level == "Applied":
        st.markdown(
            "#### Applied Task: Two-Proportion $z$-Interval & Two-Sided Pooled $z$-Test ($H_0: p_B = p_A$)"
        )
        p_pool = (x_a + x_b) / (n_a + n_b)
        st.markdown(
            "**Conditions Check:**  \n"
            f"1. **Random Assignment:** Subjects were randomly assigned to Message A ($n_A=40$) and Message B ($n_B=40$).  \n"
            f"2. **Large Counts (Confidence Interval):** $n_A\\hat{{p}}_A = {x_a} \\ge 10$, $n_A(1-\\hat{{p}}_A) = {n_a - x_a} \\ge 10$, "
            f"$n_B\\hat{{p}}_B = {x_b} \\ge 10$, $n_B(1-\\hat{{p}}_B) = {n_b - x_b} \\ge 10$.  \n"
            f"3. **Pooled Large Counts (Significance Test):** $\\hat{{p}}_C = \\frac{{{x_a}+{x_b}}}{{{n_a}+{n_b}}} = {p_pool:.3f}$, "
            "with all expected counts $\\ge 10$."
        )

        se_unpooled = math.sqrt((p_a * (1 - p_a) / n_a) + (p_b * (1 - p_b) / n_b))
        z_star = stats.norm.ppf(0.975)
        ci_low = diff - z_star * se_unpooled
        ci_high = diff + z_star * se_unpooled

        se_pooled = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
        z_stat = diff / se_pooled
        p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Point Estimate (p̂B - p̂A)", f"{diff:.4f}")
        m2.metric(f"95% CI (Unpooled SE = {se_unpooled:.4f})", f"[{ci_low:.4f}, {ci_high:.4f}]")
        m3.metric("Pooled z-Statistic", f"{z_stat:.4f}")
        m4.metric("Two-Sided p-value", f"{p_val:.4f}")

        st.warning(
            "AP Interpretation Reminder: At $\\alpha = 0.05$, $p = 0.0679 > 0.05$, so we fail to reject $H_0$. "
            "Do NOT claim $H_0$ is 'proven' or 'accepted.' Notice also that the 95% CI $[-0.0102, 0.4102]$ includes $0$."
        )

    else:
        st.markdown("#### Advanced Task: Sample-Size / Power Sensitivity & Conversion Economics")
        sim_n = st.slider(
            "Simulated Sample Size per Group (n_A = n_B)",
            min_value=40,
            max_value=300,
            value=80,
            step=10,
        )
        true_lift = st.slider(
            "Assumed True Enrollment Lift (p_B - p_A)",
            min_value=0.05,
            max_value=0.35,
            value=0.20,
            step=0.01,
        )

        rng_adv = np.random.default_rng(2027)
        sims = 2000
        sim_xa = rng_adv.binomial(sim_n, 0.30, size=sims)
        sim_xb = rng_adv.binomial(sim_n, min(0.99, 0.30 + true_lift), size=sims)
        p_c = (sim_xa + sim_xb) / (2 * sim_n)
        valid = (p_c > 0) & (p_c < 1)
        z_sims = np.zeros(sims)
        z_sims[valid] = ((sim_xb[valid] / sim_n) - (sim_xa[valid] / sim_n)) / np.sqrt(
            p_c[valid] * (1 - p_c[valid]) * (2 / sim_n)
        )
        est_power = float(np.mean(np.abs(z_sims) >= 1.96))

        st.metric(
            f"Estimated Power at α = 0.05 (n = {sim_n}/group, true lift = {true_lift:.2f})",
            f"{est_power:.1%}",
        )
        st.caption(
            "Distinction: A 95% confidence interval estimates the plausible range for the parameter difference (p_B - p_A), "
            "whereas a monthly sales forecast band reflects operational demand and seat capacity constraints."
        )

    with st.expander("View Raw Synthetic Dataset (`experiment.csv`, seed = 2027)"):
        st.dataframe(exp_df, use_container_width=True)
        st.download_button(
            "Download experiment.csv",
            data=exp_df.to_csv(index=False),
            file_name="experiment.csv",
            mime="text/csv",
        )

# ------------------------------------------------------------------------------
# TAB 4: LEDGER & RECONCILED REPORTS
# ------------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Dated Event Ledger & Linked Profit/Loss Visual")
    if not state["ledger"]:
        st.info("No transactions recorded yet. Advance a period in Tab 2 or run the fixture test in Tab 5.")
    else:
        df_led = pd.DataFrame(state["ledger"])
        disp_df = pd.DataFrame(
            {
                "Run ID": df_led["run_id"],
                "Date": df_led["date"],
                "Mode": df_led["mode"],
                "Requested": df_led["requested"],
                "Capacity": df_led["capacity"],
                "Sold": df_led["sold"],
                "Completed (Quality)": df_led["completed"],
                "Revenue": df_led["revenue_cents"].apply(fmt_usd),
                "Total Expense": df_led["total_operating_exp_cents"].apply(fmt_usd),
                "Operating Profit": df_led["operating_profit_cents"].apply(fmt_usd),
                "Closing Cash": df_led["closing_cash_cents"].apply(fmt_usd),
            }
        )
        st.dataframe(disp_df, use_container_width=True)

        fig_pl = go.Figure()
        fig_pl.add_trace(
            go.Bar(x=df_led["date"], y=df_led["revenue_cents"] / 100.0, name="Revenue ($)")
        )
        fig_pl.add_trace(
            go.Bar(
                x=df_led["date"],
                y=df_led["total_operating_exp_cents"] / 100.0,
                name="Total Expense ($)",
            )
        )
        fig_pl.add_trace(
            go.Scatter(
                x=df_led["date"],
                y=df_led["operating_profit_cents"] / 100.0,
                mode="lines+markers",
                name="Operating Profit ($)",
            )
        )
        fig_pl.add_hline(y=0, line_dash="dash", line_color="black", annotation_text="Break-Even ($0)")
        fig_pl.update_layout(
            title=f"Reconciled Revenue, Expense & Operating Profit ({state['snapshot_id']} | v{state['state_version']})",
            xaxis_title="Period End Date",
            yaxis_title="USD ($)",
            barmode="group",
        )
        st.plotly_chart(fig_pl, use_container_width=True)

        st.download_button(
            "Export Ledger CSV",
            data=disp_df.to_csv(index=False),
            file_name=f"{state['team_id']}_ledger_v{state['state_version']}.csv",
            mime="text/csv",
        )

# ------------------------------------------------------------------------------
# TAB 5: ACCEPTANCE TESTS & VERIFICATION (PSY PACKAGE p. 90)
# ------------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Stage 1 Automated Acceptance Tests (`PSY-4`)")
    st.markdown(
        "Verifies the exact `PSY` package fixture (`monthly_fixture.csv` on p. 90), zero-sales check, "
        "completion quality check (`completion_rate = 0.5`), duplicate `run_id` rejection, and `experiment.csv`."
    )

    if st.button("Run Stage 1 Verification Suite"):
        backup = json.loads(json.dumps(state))
        results = []

        # Test 1: Zero sales
        st.session_state.biz_state = get_default_state()
        state = st.session_state.biz_state
        simulate_period("2027-01-31", requested=0, ad_cost_cents=0, run_id="TEST-ZERO")
        r0 = state["ledger"][-1]
        results.append(
            {
                "Test": "Zero Sales Check",
                "Expected": "Rev $0.00, Var $0.00, Profit -$550.00",
                "Actual": f"Rev {fmt_usd(r0['revenue_cents'])}, Var {fmt_usd(r0['variable_exp_cents'])}, Profit {fmt_usd(r0['operating_profit_cents'])}",
                "Status": "PASS"
                if (r0["revenue_cents"] == 0 and r0["operating_profit_cents"] == -55000)
                else "FAIL",
            }
        )

        # Test 2: 3-Month PSY Fixture Replay (p. 90)
        st.session_state.biz_state = get_default_state()
        state = st.session_state.biz_state
        fixture_rows = [
            ("2027-01-31", 70, 50, 0, "FIX-2027-01"),
            ("2027-02-28", 77, 50, 10000, "FIX-2027-02"),
            ("2027-03-31", 63, 37, 0, "FIX-2027-03"),
        ]
        for dt, req, cap_ov, ad_c, rid in fixture_rows:
            simulate_period(dt, req, ad_c, rid, capacity_override=cap_ov)
        m1, m2, m3 = state["ledger"]
        fix_pass = (
            (m1["sold"] == 50 and m1["closing_cash_cents"] == 365000)
            and (m2["sold"] == 50 and m2["closing_cash_cents"] == 420000)
            and (m3["sold"] == 37 and m3["closing_cash_cents"] == 453800)
        )
        results.append(
            {
                "Test": "3-Month Fixture Replay (p. 90)",
                "Expected": "Jan Cash $3,650.00 | Feb Cash $4,200.00 | Mar Cash $4,538.00",
                "Actual": f"Jan Cash {fmt_usd(m1['closing_cash_cents'])} | Feb Cash {fmt_usd(m2['closing_cash_cents'])} | Mar Cash {fmt_usd(m3['closing_cash_cents'])}",
                "Status": "PASS" if fix_pass else "FAIL",
            }
        )

        # Test 3: Duplicate run_id protection
        ok_dup, _ = simulate_period("2027-03-31", 63, 0, "FIX-2027-03", capacity_override=37)
        results.append(
            {
                "Test": "Duplicate run_id Rejection",
                "Expected": "Rejected (False), ledger length stays 3",
                "Actual": f"Accepted={ok_dup}, ledger length={len(state['ledger'])}",
                "Status": "PASS" if (not ok_dup and len(state["ledger"]) == 3) else "FAIL",
            }
        )

        # Test 4: Business-specific completion rate test (p. 90)
        st.session_state.biz_state = get_default_state()
        state = st.session_state.biz_state
        state["params"]["completion_rate"] = 0.50
        simulate_period("2027-01-31", 70, 0, "TEST-COMP")
        rc = state["ledger"][-1]
        results.append(
            {
                "Test": "PSY Completion Rate = 0.50 Test",
                "Expected": "Sold 50, Completed 25, Rev $1,500.00, Profit $650.00",
                "Actual": f"Sold {rc['sold']}, Completed {rc['completed']}, Rev {fmt_usd(rc['revenue_cents'])}, Profit {fmt_usd(rc['operating_profit_cents'])}",
                "Status": "PASS"
                if (
                    rc["sold"] == 50
                    and rc["completed"] == 25
                    and rc["operating_profit_cents"] == 65000
                )
                else "FAIL",
            }
        )

        # Test 5: AP Stats Synthetic Experiment Fixture (p. 71)
        df_exp_test = generate_psy_experiment(2027)
        xa_t = int(df_exp_test.loc[df_exp_test["message"] == "A", "enrolled_in_workshop"].sum())
        xb_t = int(df_exp_test.loc[df_exp_test["message"] == "B", "enrolled_in_workshop"].sum())
        results.append(
            {
                "Test": "AP Stats experiment.csv (seed=2027)",
                "Expected": "80 rows, A=12/40, B=20/40, diff=0.20",
                "Actual": f"{len(df_exp_test)} rows, A={xa_t}/40, B={xb_t}/40, diff={(xb_t - xa_t)/40:.2f}",
                "Status": "PASS"
                if (len(df_exp_test) == 80 and xa_t == 12 and xb_t == 20)
                else "FAIL",
            }
        )

        # Restore original state
        st.session_state.biz_state = backup
        st.table(pd.DataFrame(results))
