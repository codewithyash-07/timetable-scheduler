from collections import defaultdict


class TimetableEvaluator:
    def __init__(self, data, weights=None):
        self.offerings = data["offerings"]
        self.sections = data["sections"]
        self.teachers = data["teachers"]
        self.rooms = data["rooms"]
        self.timeslots = data["timeslots"]

        self.events = []
        for off in self.offerings:
            for b_idx, duration in enumerate(off["blocks"]):
                self.events.append({
                    "event_id": len(self.events),
                    "offering_id": off["offering_id"],
                    "block_idx": b_idx,
                    "duration": duration,
                    "program": off["program"],
                    "section_id": off["section_id"],
                    "course_code": off["course_code"],
                    "course_title": off["course_title"],
                    "course_type": off["course_type"],
                    "teacher_name": off["teacher_name"],
                    "is_grad": off["is_grad"],
                    "is_online": off["is_online"],
                })

        self.valid_starts_ug = {1: [], 2: [], 3: []}
        self.valid_starts_grad = {1: [], 2: [], 3: []}
        self._build_valid_start_slots()

        self.lecture_rooms = [r for r, info in self.rooms.items() if info["room_type"] == "Lecture Hall"]
        self.lab_rooms = [r for r, info in self.rooms.items() if info["room_type"] == "Lab"]

        self.weights = weights or {
            "hard": 1000,
            "student_gap": 10,
            "consecutive_over3": 25,
            "teacher_pref": 20,
            "same_day_split": 30,
            "room_movement": 5,
            "teacher_imbalance": 12,
            "last_slot_theory": 8,
            "friday_break": 40,
        }

    def _build_valid_start_slots(self):
        by_day_session = defaultdict(list)
        for ts in self.timeslots:
            by_day_session[(ts["day"], ts["session"])].append(ts)

        for (day, session), slots in by_day_session.items():
            slots.sort(key=lambda x: x["period"])
            n = len(slots)
            target_dict = self.valid_starts_grad if "Evening" in session else self.valid_starts_ug
            for dur in [1, 2, 3]:
                for i in range(n - dur + 1):
                    if slots[i + dur - 1]["period"] - slots[i]["period"] == dur - 1:
                        target_dict[dur].append(slots[i]["index"])

    def get_valid_starts(self, event):
        return self.valid_starts_grad[event["duration"]] if event["is_grad"] else self.valid_starts_ug[event["duration"]]

    def get_valid_rooms(self, event):
        if event["is_online"] and "ONLINE" in self.rooms:
            return ["ONLINE"]
        if event["course_type"] == "Lab":
            return self.lab_rooms
        return self.lecture_rooms

    def evaluate(self, schedule, baseline_schedule=None, change_weight=15):
        hard_v = {
            "teacher_clash": 0,
            "room_clash": 0,
            "section_clash": 0,
            "room_capacity": 0,
            "room_type": 0,
            "teacher_unavail": 0,
        }
        soft_p = {
            "student_gap": 0,
            "consecutive_over3": 0,
            "teacher_pref": 0,
            "same_day_split": 0,
            "room_movement": 0,
            "teacher_imbalance": 0,
            "last_slot_theory": 0,
            "friday_break": 0,
        }

        teacher_busy = defaultdict(int)
        room_busy = defaultdict(int)
        section_busy = defaultdict(int)

        section_day_periods = defaultdict(list)
        section_day_rooms = defaultdict(set)
        teacher_day_periods = defaultdict(list)
        offering_days = defaultdict(list)

        for ev, (start_idx, room_id) in zip(self.events, schedule):
            dur = ev["duration"]
            sec_id = ev["section_id"]
            teacher = ev["teacher_name"]
            rm_info = self.rooms[room_id]
            sec_size = self.sections[sec_id]["student_count"]
            is_virtual_teacher = teacher in ("ODL Instructor", "TBA")

            if room_id != "ONLINE":
                if ev["course_type"] == "Lab" and rm_info["room_type"] != "Lab":
                    hard_v["room_type"] += 1
                elif ev["course_type"] == "Lecture" and rm_info["room_type"] == "Lab":
                    hard_v["room_type"] += 1
                if rm_info["capacity"] < sec_size:
                    hard_v["room_capacity"] += 1

            first_ts = self.timeslots[start_idx]
            day = first_ts["day"]
            t_info = self.teachers[teacher]

            if not is_virtual_teacher and day not in t_info["available_days"]:
                hard_v["teacher_unavail"] += 1

            offering_days[ev["offering_id"]].append(day)

            for offset in range(dur):
                s_idx = start_idx + offset
                ts = self.timeslots[s_idx]
                p = ts["period"]

                if not is_virtual_teacher:
                    teacher_busy[(teacher, s_idx)] += 1
                    teacher_day_periods[(teacher, day)].append(p)
                if room_id != "ONLINE":
                    room_busy[(room_id, s_idx)] += 1
                section_busy[(sec_id, s_idx)] += 1

                section_day_periods[(sec_id, day)].append(p)
                if room_id != "ONLINE":
                    section_day_rooms[(sec_id, day)].add(room_id)

                if ts["is_friday_break"]:
                    soft_p["friday_break"] += 1

                if ev["course_type"] == "Lecture" and not ev["is_grad"] and p == 9:
                    soft_p["last_slot_theory"] += 1

                pref = t_info["preference"]
                if not is_virtual_teacher:
                    if "No early morning" in pref and p == 1:
                        soft_p["teacher_pref"] += 1
                    elif "No last slot" in pref and p == 9:
                        soft_p["teacher_pref"] += 1
                    elif "Admin duty" in pref and day == "Tue" and p in [4, 5]:
                        soft_p["teacher_pref"] += 1
                    elif "MS/PhD research" in pref and day == "Thu" and p >= 6:
                        soft_p["teacher_pref"] += 1

        for count in teacher_busy.values():
            if count > 1:
                hard_v["teacher_clash"] += count - 1
        for count in room_busy.values():
            if count > 1:
                hard_v["room_clash"] += count - 1
        for count in section_busy.values():
            if count > 1:
                hard_v["section_clash"] += count - 1

        for off_id, d_list in offering_days.items():
            if len(d_list) > len(set(d_list)):
                soft_p["same_day_split"] += len(d_list) - len(set(d_list))

        for (sec_id, day), periods in section_day_periods.items():
            sp = sorted(set(periods))
            if len(sp) > 1:
                span = sp[-1] - sp[0] + 1
                gaps = span - len(sp)
                soft_p["student_gap"] += gaps

                streak = 1
                for i in range(1, len(sp)):
                    if sp[i] == sp[i - 1] + 1:
                        streak += 1
                        if streak > 3:
                            soft_p["consecutive_over3"] += 1
                    else:
                        streak = 1

            rm_count = len(section_day_rooms[(sec_id, day)])
            if rm_count > 1:
                soft_p["room_movement"] += rm_count - 1

        teacher_daily_loads = defaultdict(list)
        for (teacher, day), periods in teacher_day_periods.items():
            sp = sorted(set(periods))
            teacher_daily_loads[teacher].append(len(sp))
            streak = 1
            for i in range(1, len(sp)):
                if sp[i] == sp[i - 1] + 1:
                    streak += 1
                    if streak > 3:
                        soft_p["consecutive_over3"] += 1
                else:
                    streak = 1

        for teacher, loads in teacher_daily_loads.items():
            if max(loads) - min(loads) > 2:
                soft_p["teacher_imbalance"] += (max(loads) - min(loads) - 2)

        perturbation_penalty = 0
        if baseline_schedule is not None:
            for (s1, r1), (s2, r2) in zip(schedule, baseline_schedule):
                if s1 != s2:
                    perturbation_penalty += change_weight
                if r1 != r2:
                    perturbation_penalty += change_weight // 2

        total_hard = sum(hard_v.values())
        weighted_soft = sum(soft_p[k] * self.weights[k] for k in soft_p)
        total_cost = total_hard * self.weights["hard"] + weighted_soft + perturbation_penalty

        return {
            "hard_violations": total_hard,
            "hard_breakdown": hard_v,
            "soft_penalty": weighted_soft,
            "soft_breakdown": soft_p,
            "perturbation_penalty": perturbation_penalty,
            "total_cost": total_cost,
        }