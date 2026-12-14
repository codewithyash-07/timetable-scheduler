import math
import random
import time


class SimulatedAnnealingSolver:
    def __init__(
        self,
        evaluator,
        initial_temp=500.0,
        final_temp=1.0,
        cooling_rate=0.995,
        max_iterations=2500,
        seed=42,
    ):
        self.ev = evaluator
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.cooling_rate = cooling_rate
        self.max_iterations = max_iterations
        self.rng = random.Random(seed)

    def _initial_schedule(self):
        schedule = []
        for ev in self.ev.events:
            valid_starts = self.ev.get_valid_starts(ev)
            valid_rooms = self.ev.get_valid_rooms(ev)
            t_avail = self.ev.teachers[ev["teacher_name"]]["available_days"]
            avail_starts = [s for s in valid_starts if self.ev.timeslots[s]["day"] in t_avail] or valid_starts
            schedule.append((self.rng.choice(avail_starts), self.rng.choice(valid_rooms)))
        return schedule

    def _neighbor(self, schedule):
        new_sched = list(schedule)
        n = len(new_sched)
        move_type = self.rng.random()

        if move_type < 0.55:
            # Move 1: Change slot and/or room of a single event
            idx = self.rng.randrange(n)
            ev = self.ev.events[idx]
            valid_starts = self.ev.get_valid_starts(ev)
            valid_rooms = self.ev.get_valid_rooms(ev)
            t_avail = self.ev.teachers[ev["teacher_name"]]["available_days"]
            avail_starts = [s for s in valid_starts if self.ev.timeslots[s]["day"] in t_avail] or valid_starts
            new_sched[idx] = (self.rng.choice(avail_starts), self.rng.choice(valid_rooms))
        elif move_type < 0.85:
            # Move 2: Room-only reassignment (keeps time slot unchanged)
            idx = self.rng.randrange(n)
            ev = self.ev.events[idx]
            valid_rooms = self.ev.get_valid_rooms(ev)
            cur_start, _ = new_sched[idx]
            new_sched[idx] = (cur_start, self.rng.choice(valid_rooms))
        else:
            # Move 3: Swap slots/rooms between two compatible events of same duration & type
            i = self.rng.randrange(n)
            ev_i = self.ev.events[i]
            compatible = [
                j for j in range(n)
                if j != i
                and self.ev.events[j]["duration"] == ev_i["duration"]
                and self.ev.events[j]["course_type"] == ev_i["course_type"]
                and self.ev.events[j]["is_grad"] == ev_i["is_grad"]
                and not ev_i["is_online"]
                and not self.ev.events[j]["is_online"]
            ]
            if compatible:
                j = self.rng.choice(compatible)
                new_sched[i], new_sched[j] = new_sched[j], new_sched[i]

        return new_sched

    def solve(self, initial_schedule=None, baseline_schedule=None):
        t0 = time.time()
        current = list(initial_schedule) if initial_schedule is not None else self._initial_schedule()
        cur_eval = self.ev.evaluate(current, baseline_schedule)
        cur_cost = cur_eval["total_cost"]

        best = list(current)
        best_eval = cur_eval
        best_cost = cur_cost

        temp = self.initial_temp
        history = []

        for step in range(1, self.max_iterations + 1):
            candidate = self._neighbor(current)
            cand_eval = self.ev.evaluate(candidate, baseline_schedule)
            cand_cost = cand_eval["total_cost"]

            delta = cand_cost - cur_cost
            if delta <= 0 or self.rng.random() < math.exp(-delta / max(temp, 1e-6)):
                current = candidate
                cur_eval = cand_eval
                cur_cost = cand_cost

                if cur_cost < best_cost:
                    best = list(current)
                    best_eval = cur_eval
                    best_cost = cur_cost

            temp = max(self.final_temp, temp * self.cooling_rate)

            if step % 25 == 0 or step == 1:
                history.append({
                    "iteration": step,
                    "best_cost": best_cost,
                    "hard_violations": best_eval["hard_violations"],
                    "soft_penalty": best_eval["soft_penalty"],
                    "temperature": round(temp, 2),
                })

        runtime = round(time.time() - t0, 2)
        return {
            "algorithm": "Simulated Annealing (SA)",
            "schedule": best,
            "metrics": best_eval,
            "history": history,
            "runtime_sec": runtime,
        }