import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import streamlit as st
from src.data_loader import TimetableDataLoader
from src.evaluator import TimetableEvaluator
from src.genetic_algo import GeneticTimetableSolver
from src.simulated_annealing import SimulatedAnnealingSolver
from src.rescheduler import MinimalChangeRescheduler

st.set_page_config(page_title="Bahria University AI Timetable Scheduler", layout="wide")

st.title("Intelligent University Timetable Scheduling System (CCP)")
st.caption("Department of Computer Science — Bahria University, Lahore Campus (Fall 2026 Dataset)")

# Sidebar Configuration
st.sidebar.header("1. Dataset & Solver Settings")
data_dir = st.sidebar.text_input("Dataset Folder Path", value="data")
algo_choice = st.sidebar.selectbox("Select AI Algorithm", ["Genetic Algorithm (GA)", "Simulated Annealing (SA)"])

if algo_choice == "Genetic Algorithm (GA)":
    pop_size = st.sidebar.slider("Population Size", 15, 60, 25)
    generations = st.sidebar.slider("Generations", 20, 150, 50)
    mut_rate = st.sidebar.slider("Mutation Rate", 0.02, 0.30, 0.10)
else:
    max_iter = st.sidebar.slider("Max Iterations", 500, 6000, 2500, step=250)
    init_temp = st.sidebar.slider("Initial Temperature", 100.0, 1000.0, 500.0)
    cooling = st.sidebar.slider("Cooling Rate", 0.980, 0.999, 0.995, format="%.3f")

st.sidebar.header("2. Objective Weights")
w_gap = st.sidebar.number_input("Student Gap Weight", value=10)
w_pref = st.sidebar.number_input("Teacher Preference Weight", value=20)
w_fri = st.sidebar.number_input("Friday Break Weight", value=40)

if st.sidebar.button("Load Dataset", use_container_width=True):
    loader = TimetableDataLoader(data_dir)
    st.session_state["data"] = loader.load_all()
    st.success(f"Loaded {len(st.session_state['data']['offerings'])} offerings across {len(st.session_state['data']['sections'])} sections!")

if "data" not in st.session_state:
    loader = TimetableDataLoader(data_dir)
    st.session_state["data"] = loader.load_all()

data = st.session_state["data"]

with st.expander(f"Data Validation Logs ({len(data['validation_logs'])} Messy Input Issues Auto-Fixed)"):
    for log in data["validation_logs"]:
        st.write(f"- {log}")

weights = {
    "hard": 1000,
    "student_gap": w_gap,
    "consecutive_over3": 25,
    "teacher_pref": w_pref,
    "same_day_split": 30,
    "room_movement": 5,
    "teacher_imbalance": 12,
    "last_slot_theory": 8,
    "friday_break": w_fri,
}
evaluator = TimetableEvaluator(data, weights=weights)

if st.button("Generate Timetable", type="primary"):
    with st.spinner(f"Running {algo_choice}..."):
        if algo_choice == "Genetic Algorithm (GA)":
            solver = GeneticTimetableSolver(evaluator, pop_size=pop_size, generations=generations, mutation_rate=mut_rate)
        else:
            solver = SimulatedAnnealingSolver(evaluator, initial_temp=init_temp, cooling_rate=cooling, max_iterations=max_iter)
        result = solver.solve()
        st.session_state["result"] = result
        st.session_state["active_schedule"] = result["schedule"]
        st.session_state["reschedule_log"] = None

if "result" in st.session_state:
    res = st.session_state["result"]
    active_sched = st.session_state["active_schedule"]
    cur_metrics = evaluator.evaluate(active_sched)

    st.subheader("Optimization Metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Algorithm", res["algorithm"].split()[0])
    c2.metric("Runtime (sec)", f"{res['runtime_sec']} s")
    c3.metric("Hard Violations", cur_metrics["hard_violations"])
    c4.metric("Soft Penalty", cur_metrics["soft_penalty"])

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.write("**Hard Constraint Breakdown:**", cur_metrics["hard_breakdown"])
    with col_b2:
        st.write("**Soft Penalty Breakdown:**", cur_metrics["soft_breakdown"])

    # Convergence Chart
    hist_df = pd.DataFrame(res["history"])
    st.subheader("Convergence Curve (Total Cost vs Iterations)")
    st.line_chart(hist_df.set_index("iteration")["best_cost"])

    # Build Timetable DataFrame
    rows = []
    for ev, (st_idx, rm) in zip(evaluator.events, active_sched):
        start_ts = evaluator.timeslots[st_idx]
        end_ts = evaluator.timeslots[st_idx + ev["duration"] - 1]
        start_time = start_ts["time_range"].split("-")[0]
        end_time = end_ts["time_range"].split("-")[1]
        rows.append({
            "Program": ev["program"],
            "Section": ev["section_id"],
            "Course Code": ev["course_code"],
            "Course Title": ev["course_title"],
            "Type": ev["course_type"],
            "Teacher": ev["teacher_name"],
            "Day": start_ts["day"],
            "Time": f"{start_time}-{end_time}",
            "Room": rm,
            "Duration (hrs)": ev["duration"],
        })
    tt_df = pd.DataFrame(rows)

    # Dynamic Re-scheduling Section (Task 3)
    st.divider()
    st.subheader("Dynamic Re-Scheduling (Minimal-Change Repair)")
    rc1, rc2, rc3 = st.columns([2, 2, 1])
    with rc1:
        closed_room = st.selectbox("Simulate Closed Room", ["None"] + sorted(list(data["rooms"].keys())))
    with rc2:
        unavail_teacher = st.selectbox("Simulate Unavailable Teacher", ["None"] + sorted(list(data["teachers"].keys())))
    with rc3:
        st.write("")
        st.write("")
        do_repair = st.button("Repair Schedule")

    if do_repair:
        r_arg = None if closed_room == "None" else closed_room
        t_arg = None if unavail_teacher == "None" else unavail_teacher
        if r_arg or t_arg:
            repairer = MinimalChangeRescheduler(evaluator)
            rep_out = repairer.reschedule(active_sched, unavailable_teacher=t_arg, closed_room=r_arg)
            st.session_state["active_schedule"] = rep_out["schedule"]
            st.session_state["reschedule_log"] = rep_out
            st.rerun()

    if st.session_state.get("reschedule_log"):
        rlog = st.session_state["reschedule_log"]
        st.success(
            f"Repaired {rlog['affected_count']} affected classes in {rlog['runtime_sec']}s! "
            f"Perturbation Penalty: {rlog['metrics']['perturbation_penalty']}"
        )
        if rlog["moved_events"]:
            st.dataframe(pd.DataFrame(rlog["moved_events"]), use_container_width=True)

    # Views: Section-wise & Teacher-wise
    st.divider()
    tab1, tab2, tab3 = st.tabs(["Section-Wise Timetable", "Teacher-Wise Schedule", "Full Exportable Table"])

    with tab1:
        sec_choice = st.selectbox("Select Section", sorted(tt_df["Section"].unique()))
        sec_view = tt_df[tt_df["Section"] == sec_choice].sort_values(by=["Day", "Time"])
        st.dataframe(sec_view, use_container_width=True)

    with tab2:
        t_choice = st.selectbox("Select Teacher", sorted(tt_df["Teacher"].unique()))
        t_view = tt_df[tt_df["Teacher"] == t_choice].sort_values(by=["Day", "Time"])
        st.dataframe(t_view, use_container_width=True)

    with tab3:
        st.dataframe(tt_df, use_container_width=True)
        csv_bytes = tt_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Timetable CSV", data=csv_bytes, file_name="Generated_Timetable_Fall2026.csv", mime="text/csv")
