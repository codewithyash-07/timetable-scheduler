import random
import time


class GeneticTimetableSolver:
    def __init__(
        self,
        evaluator,
        pop_size=30,
        generations=80,
        crossover_rate=0.8,
        mutation_rate=0.10,
        elitism=2,
        seed=42,
    ):
        self.ev = evaluator
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.rng = random.Random(seed)

        teacher_load = {}
        for e in self.ev.events:
            teacher_load[e["teacher_name"]] = teacher_load.get(e["teacher_name"], 0) + e["duration"]

        self.hard_order = sorted(
            range(len(self.ev.events)),
            key=lambda i: (
                -self.ev.events[i]["duration"],
                self.ev.events[i]["course_type"] != "Lab",
                -teacher_load.get(self.ev.events[i]["teacher_name"], 0),
            ),
        )

    def _random_gene(self, event):
        valid_starts = self.ev.get_valid_starts(event)
        valid_rooms = self.ev.get_valid_rooms(event)
        t_avail = self.ev.teachers[event["teacher_name"]]["available_days"]
        sec_size = self.ev.sections[event["section_id"]]["student_count"]

        avail_starts = [s for s in valid_starts if self.ev.timeslots[s]["day"] in t_avail] or valid_starts
        fit_rooms = [r for r in valid_rooms if self.ev.rooms[r]["capacity"] >= sec_size] or valid_rooms
        return (self.rng.choice(avail_starts), self.rng.choice(fit_rooms))

    def _create_individual(self):
        ind = [self._random_gene(e) for e in self.ev.events]
        return self.repair(ind, deep_swap=True)

    def repair(self, chromosome, deep_swap=False):
        chrom = list(chromosome)
        t_occ = set()
        r_occ = set()
        s_occ = set()

        def is_free(ev_idx, st, rm):
            ev = self.ev.events[ev_idx]
            dur = ev["duration"]
            teacher = ev["teacher_name"]
            sec = ev["section_id"]
            is_virtual = teacher in ("ODL Instructor", "TBA")
            for off in range(dur):
                sl = st + off
                if not is_virtual and (teacher, sl) in t_occ:
                    return False
                if (sec, sl) in s_occ:
                    return False
                if rm != "ONLINE" and (rm, sl) in r_occ:
                    return False
            return True

        def occupy(ev_idx, st, rm, add=True):
            ev = self.ev.events[ev_idx]
            dur = ev["duration"]
            teacher = ev["teacher_name"]
            sec = ev["section_id"]
            is_virtual = teacher in ("ODL Instructor", "TBA")
            fn = set.add if add else set.discard
            for off in range(dur):
                sl = st + off
                if not is_virtual:
                    fn(t_occ, (teacher, sl))
                fn(s_occ, (sec, sl))
                if rm != "ONLINE":
                    fn(r_occ, (rm, sl))

        placed_indices = []
        for idx in self.hard_order:
            ev = self.ev.events[idx]
            start, room = chrom[idx]
            t_avail = self.ev.teachers[ev["teacher_name"]]["available_days"]
            is_virtual = ev["teacher_name"] in ("ODL Instructor", "TBA")

            if is_free(idx, start, room) and (is_virtual or self.ev.timeslots[start]["day"] in t_avail):
                occupy(idx, start, room, True)
                placed_indices.append(idx)
                continue

            all_starts = list(self.ev.get_valid_starts(ev))
            avail_starts = [s for s in all_starts if self.ev.timeslots[s]["day"] in t_avail]
            ordered_starts = avail_starts + [s for s in all_starts if s not in avail_starts]
            all_rooms = list(self.ev.get_valid_rooms(ev))
            self.rng.shuffle(all_rooms)

            placed = False
            for cs in ordered_starts:
                for cr in all_rooms:
                    if is_free(idx, cs, cr):
                        chrom[idx] = (cs, cr)
                        occupy(idx, cs, cr, True)
                        placed_indices.append(idx)
                        placed = True
                        break
                if placed:
                    break

            if not placed and deep_swap:
                for cs in ordered_starts[:25]:
                    for cr in all_rooms:
                        dur = ev["duration"]
                        needed_slots = {cs + off for off in range(dur)}
                        blockers = [
                            p_idx for p_idx in placed_indices
                            if chrom[p_idx][1] == cr
                            and any((chrom[p_idx][0] + o) in needed_slots for o in range(self.ev.events[p_idx]["duration"]))
                        ]
                        if len(blockers) == 1:
                            b_idx = blockers[0]
                            b_st, b_rm = chrom[b_idx]
                            occupy(b_idx, b_st, b_rm, False)
                            if is_free(idx, cs, cr):
                                occupy(idx, cs, cr, True)
                                b_ev = self.ev.events[b_idx]
                                b_moved = False
                                for bs in self.ev.get_valid_starts(b_ev):
                                    for br in self.ev.get_valid_rooms(b_ev):
                                        if is_free(b_idx, bs, br):
                                            chrom[idx] = (cs, cr)
                                            chrom[b_idx] = (bs, br)
                                            occupy(b_idx, bs, br, True)
                                            placed_indices.append(idx)
                                            placed = True
                                            b_moved = True
                                            break
                                    if b_moved:
                                        break
                                if not b_moved:
                                    occupy(idx, cs, cr, False)
                                    occupy(b_idx, b_st, b_rm, True)
                            else:
                                occupy(b_idx, b_st, b_rm, True)
                        if placed:
                            break
                    if placed:
                        break

            if not placed:
                occupy(idx, start, room, True)
                placed_indices.append(idx)

        return chrom

    def _crossover(self, p1, p2):
        if self.rng.random() > self.crossover_rate:
            return list(p1), list(p2)
        c1, c2 = [], []
        for g1, g2 in zip(p1, p2):
            if self.rng.random() < 0.5:
                c1.append(g1)
                c2.append(g2)
            else:
                c1.append(g2)
                c2.append(g1)
        return c1, c2

    def _mutate(self, chrom):
        for i in range(len(chrom)):
            if self.rng.random() < self.mutation_rate:
                chrom[i] = self._random_gene(self.ev.events[i])
        return chrom

    def _tournament_select(self, pop, fitnesses, k=3):
        chosen = self.rng.sample(range(len(pop)), k)
        best_i = min(chosen, key=lambda idx: fitnesses[idx]["total_cost"])
        return pop[best_i]

    def solve(self, baseline_schedule=None):
        t0 = time.time()
        population = [self._create_individual() for _ in range(self.pop_size)]
        evals = [self.ev.evaluate(ind, baseline_schedule) for ind in population]

        history = []
        best_idx = min(range(self.pop_size), key=lambda i: evals[i]["total_cost"])
        best_chrom = list(population[best_idx])
        best_eval = evals[best_idx]

        for gen in range(self.generations):
            ranked = sorted(zip(population, evals), key=lambda x: x[1]["total_cost"])
            new_pop = [list(ranked[i][0]) for i in range(self.elitism)]

            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(population, evals)
                p2 = self._tournament_select(population, evals)
                c1, c2 = self._crossover(p1, p2)
                c1 = self.repair(self._mutate(c1), deep_swap=False)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    c2 = self.repair(self._mutate(c2), deep_swap=False)
                    new_pop.append(c2)

            population = new_pop
            evals = [self.ev.evaluate(ind, baseline_schedule) for ind in population]

            cur_best_idx = min(range(self.pop_size), key=lambda i: evals[i]["total_cost"])
            if evals[cur_best_idx]["total_cost"] < best_eval["total_cost"]:
                best_chrom = list(population[cur_best_idx])
                best_eval = evals[cur_best_idx]

            history.append({
                "iteration": gen + 1,
                "best_cost": best_eval["total_cost"],
                "hard_violations": best_eval["hard_violations"],
                "soft_penalty": best_eval["soft_penalty"],
            })

        best_chrom = self.repair(best_chrom, deep_swap=True)
        best_eval = self.ev.evaluate(best_chrom, baseline_schedule)
        runtime = round(time.time() - t0, 2)
        return {
            "algorithm": "Genetic Algorithm (GA)",
            "schedule": best_chrom,
            "metrics": best_eval,
            "history": history,
            "runtime_sec": runtime,
        }