import copy
import time


class MinimalChangeRescheduler:
    def __init__(self, evaluator):
        self.ev = evaluator

    def reschedule(self, current_schedule, unavailable_teacher=None, closed_room=None):
        """
        Repairs an existing timetable when a teacher becomes unavailable on a specific day
        or a room closes, changing as few events as possible.
        """
        t0 = time.time()
        new_sched = list(current_schedule)
        affected_indices = []

        for idx, (start_idx, room_id) in enumerate(new_sched):
            ev = self.ev.events[idx]
            if closed_room and room_id == closed_room:
                affected_indices.append(idx)
            elif unavailable_teacher and ev["teacher_name"] == unavailable_teacher:
                affected_indices.append(idx)

        # Build occupancy map of unaffected events
        t_occ = set()
        r_occ = set()
        s_occ = set()
        affected_set = set(affected_indices)

        for idx, (start_idx, room_id) in enumerate(new_sched):
            if idx in affected_set:
                continue
            ev = self.ev.events[idx]
            is_virtual = ev["teacher_name"] in ("ODL Instructor", "TBA")
            for off in range(ev["duration"]):
                sl = start_idx + off
                if not is_virtual:
                    t_occ.add((ev["teacher_name"], sl))
                s_occ.add((ev["section_id"], sl))
                if room_id != "ONLINE":
                    r_occ.add((room_id, sl))

        moved_events = []
        for idx in affected_indices:
            ev = self.ev.events[idx]
            old_start, old_room = new_sched[idx]
            dur = ev["duration"]
            teacher = ev["teacher_name"]
            sec = ev["section_id"]
            is_virtual = teacher in ("ODL Instructor", "TBA")

            # If only room closed, first try keeping the exact same time slot in another room
            valid_rooms = [r for r in self.ev.get_valid_rooms(ev) if r != closed_room]
            valid_starts = list(self.ev.get_valid_starts(ev))

            # Prioritize keeping original start slot first to minimize disruption
            ordered_starts = [old_start] + [s for s in valid_starts if s != old_start]

            best_choice = (old_start, valid_rooms[0] if valid_rooms else old_room)
            found = False

            for cs in ordered_starts:
                for cr in valid_rooms:
                    clash = False
                    for off in range(dur):
                        sl = cs + off
                        if not is_virtual and (teacher, sl) in t_occ:
                            clash = True
                            break
                        if (sec, sl) in s_occ:
                            clash = True
                            break
                        if cr != "ONLINE" and (cr, sl) in r_occ:
                            clash = True
                            break
                    if not clash:
                        best_choice = (cs, cr)
                        found = True
                        break
                if found:
                    break

            new_sched[idx] = best_choice
            ns, nr = best_choice
            for off in range(dur):
                sl = ns + off
                if not is_virtual:
                    t_occ.add((teacher, sl))
                s_occ.add((sec, sl))
                if nr != "ONLINE":
                    r_occ.add((nr, sl))

            old_ts = self.ev.timeslots[old_start]
            new_ts = self.ev.timeslots[ns]
            moved_events.append({
                "course": f"{ev['course_code']} ({ev['course_type']})",
                "section": sec,
                "teacher": teacher,
                "old_slot": f"{old_ts['day']} {old_ts['time_range']} [{old_room}]",
                "new_slot": f"{new_ts['day']} {new_ts['time_range']} [{nr}]",
                "slot_changed": old_start != ns,
            })

        metrics = self.ev.evaluate(new_sched, baseline_schedule=current_schedule)
        runtime = round(time.time() - t0, 4)

        return {
            "schedule": new_sched,
            "metrics": metrics,
            "affected_count": len(affected_indices),
            "moved_events": moved_events,
            "runtime_sec": runtime,
        }