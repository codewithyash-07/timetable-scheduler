# Intelligent University Timetable Scheduling System (AI CCP)

**Department of Computer Science — Bahria University, Lahore Campus**  
**Session:** Fall 2026 (`Finalize Timetable Fall 2026`)

## Group Members
- **Yashfa Aslam** (03-168252-017)
- **Zara Bashir** (03-168252-016)
- **Qusain Bakhtiar**

## Project Structure
```text
├── app.py                     # Interactive Streamlit Web Dashboard & Live Re-Scheduler
├── run_experiments.py         # Multi-seed benchmarking, scalability, sensitivity & plot suite
├── parse_timetable.py         # Raw institutional Excel-to-CSV parser
├── requirements.txt           # Python dependencies
├── data/                      # Cleaned & validated institutional CSV dataset
│   ├── course_offerings.csv
│   ├── sections.csv
│   ├── teachers.csv
│   ├── rooms.csv
│   └── timeslots.csv
├── src/                       # Core AI Optimization Modules
│   ├── data_loader.py         # Schema validation & anomaly auto-repair
│   ├── evaluator.py           # Hard constraint & weighted soft objective evaluator
│   ├── genetic_algo.py        # Genetic Algorithm with MRV & swap-relocate repair
│   ├── simulated_annealing.py # Multi-neighborhood Simulated Annealing solver
│   └── rescheduler.py         # Minimal-change dynamic disruption repair engine
└── results/                   # Experimental CSV metrics & high-resolution PNG charts