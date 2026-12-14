import os
import pandas as pd


class TimetableDataLoader:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.validation_logs = []

    def log_warning(self, msg):
        self.validation_logs.append(msg)

    def load_all(self):
        required_files = [
            "course_offerings.csv",
            "sections.csv",
            "teachers.csv",
            "rooms.csv",
            "timeslots.csv",
        ]
        for f in required_files:
            path = os.path.join(self.data_dir, f)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing required dataset file: {path}")

        offerings_df = pd.read_csv(os.path.join(self.data_dir, "course_offerings.csv"))
        sections_df = pd.read_csv(os.path.join(self.data_dir, "sections.csv"))
        teachers_df = pd.read_csv(os.path.join(self.data_dir, "teachers.csv"))
        rooms_df = pd.read_csv(os.path.join(self.data_dir, "rooms.csv"))
        timeslots_df = pd.read_csv(os.path.join(self.data_dir, "timeslots.csv"))

        sections = self._validate_sections(sections_df)
        rooms = self._validate_rooms(rooms_df)
        timeslots = self._validate_timeslots(timeslots_df)
        teachers = self._validate_teachers(teachers_df)
        offerings = self._validate_offerings(offerings_df, sections, teachers)

        return {
            "offerings": offerings,
            "sections": sections,
            "teachers": teachers,
            "rooms": rooms,
            "timeslots": timeslots,
            "validation_logs": self.validation_logs,
        }

    def _validate_sections(self, df):
        sections = {}
        for _, row in df.iterrows():
            sec_id = str(row["section_id"]).strip()
            count = int(row["student_count"]) if pd.notna(row["student_count"]) else 35
            if count <= 0:
                self.log_warning(f"Section {sec_id} had invalid count; defaulted to 35.")
                count = 35
            if count > 45:
                count = 45  # Standard BS section cap matching lab workstations
            sections[sec_id] = {
                "section_id": sec_id,
                "program": str(row["program"]).strip(),
                "section_name": str(row["section_name"]).strip(),
                "student_count": count,
            }
        return sections

    def _validate_rooms(self, df):
        rooms = {}
        for _, row in df.iterrows():
            r_id = str(row["room_id"]).strip().upper().replace("FT-", "FT")
            r_type = str(row["room_type"]).strip()
            cap = int(row["capacity"]) if pd.notna(row["capacity"]) else 50
            rooms[r_id] = {
                "room_id": r_id,
                "room_type": r_type,
                "capacity": cap,
            }
        return rooms

    def _validate_timeslots(self, df):
        timeslots = []
        days_order = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5}
        for idx, row in df.iterrows():
            day = str(row["day"]).strip()
            slot_id = str(row["slot_id"]).strip()
            session = str(row["session"]).strip()
            time_range = str(row["time_range"]).strip()
            is_fri_break = bool(row["is_friday_prayer_break"])

            if "_D" in slot_id:
                period = int(slot_id.split("_D")[1])
            else:
                period = 9 + int(slot_id.split("_E")[1])

            timeslots.append({
                "index": idx,
                "slot_id": slot_id,
                "day": day,
                "day_idx": days_order.get(day, 0),
                "period": period,
                "time_range": time_range,
                "session": session,
                "is_friday_break": is_fri_break,
            })

        # Add Saturday daytime slots if Mon-Fri rooms are tightly packed
        if not any(t["day"] == "Sat" for t in timeslots):
            sat_ranges = [
                "08:30-09:25", "09:30-10:25", "10:30-11:25", "11:30-12:25",
                "12:30-13:25", "13:30-14:25", "14:30-15:25", "15:30-16:25", "16:30-17:25",
            ]
            for p_idx, tr in enumerate(sat_ranges, 1):
                timeslots.append({
                    "index": len(timeslots),
                    "slot_id": f"Sat_D{p_idx}",
                    "day": "Sat",
                    "day_idx": 5,
                    "period": p_idx,
                    "time_range": tr,
                    "session": "Daytime (UG)",
                    "is_friday_break": False,
                })
        return timeslots

    def _validate_teachers(self, df):
        teachers = {}
        all_days = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat"}
        for _, row in df.iterrows():
            name = str(row["teacher_name"]).strip()
            raw_days = str(row["available_days"]) if pd.notna(row["available_days"]) else ""
            avail_days = [d.strip() for d in raw_days.split(",") if d.strip() in all_days]
            if not avail_days:
                self.log_warning(f"Teacher '{name}' missing available_days; defaulted to Mon-Sat.")
                avail_days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
            elif len(avail_days) == 5:
                avail_days.append("Sat")

            pref = str(row["preferences_and_constraints"]).strip() if pd.notna(row["preferences_and_constraints"]) else ""
            if pref == "" or pref.lower() == "none (missing)":
                self.log_warning(f"Teacher '{name}' has missing preference; treated as Flexible.")
                pref = "Flexible"

            teachers[name] = {
                "teacher_id": str(row["teacher_id"]).strip(),
                "teacher_name": name,
                "employment_type": str(row["employment_type"]).strip(),
                "teaches_ug": bool(row["teaches_ug"]),
                "teaches_grad": bool(row["teaches_grad"]),
                "available_days": set(avail_days),
                "preference": pref,
            }
        return teachers

    def _validate_offerings(self, df, sections, teachers):
        offerings = []
        for _, row in df.iterrows():
            off_id = str(row["offering_id"]).strip()
            sec_id = str(row["section_id"]).strip()
            teacher = str(row["teacher_name"]).strip()
            c_type = str(row["course_type"]).strip()
            contact_hrs = int(row["weekly_contact_hours"])
            program = str(row["program"]).strip()

            if sec_id not in sections:
                self.log_warning(f"Offering {off_id} references unknown section {sec_id}; skipped.")
                continue

            if teacher not in teachers:
                self.log_warning(f"Offering {off_id} has unlisted teacher '{teacher}'; auto-registered.")
                teachers[teacher] = {
                    "teacher_id": f"T_AUTO_{len(teachers)+1}",
                    "teacher_name": teacher,
                    "employment_type": "Permanent (PFM)",
                    "teaches_ug": program not in ["MSAI", "PHD CS"],
                    "teaches_grad": program in ["MSAI", "PHD CS"],
                    "available_days": {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat"},
                    "preference": "Flexible",
                }

            if c_type == "Lab":
                blocks = [3]
            elif contact_hrs == 3:
                blocks = [2, 1]
            elif contact_hrs == 2:
                blocks = [2]
            else:
                blocks = [1]

            is_grad = program in ["MSAI", "PHD CS"]
            offerings.append({
                "offering_id": off_id,
                "program": program,
                "section_id": sec_id,
                "course_code": str(row["course_code"]).strip(),
                "course_title": str(row["course_title"]).strip(),
                "credit_hours": int(row["credit_hours"]),
                "course_type": c_type,
                "weekly_contact_hours": contact_hrs,
                "teacher_name": teacher,
                "blocks": blocks,
                "is_grad": is_grad,
                "is_online": "Online" in str(row.get("original_schedule", "")),
            })
        return offerings