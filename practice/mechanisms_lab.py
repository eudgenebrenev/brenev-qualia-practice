"""Учебные работы 2–8. Python 3.10+, только стандартная библиотека.

Механизмы намеренно небольшие. Результаты характеризуют созданные задачи,
а не устанавливают квалиа или сознание у программы.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
from statistics import mean

import agent_lab as base


def mse(predictions, targets):
    return mean((p - y) ** 2 for p, y in zip(predictions, targets))


def geometry_lab(seed=1729):
    """Ортогональное преобразование сохраняет евклидовы расстояния."""
    points = [(0.0, 0.0), (1.0, 0.0), (0.0, 2.0), (1.5, 1.0), (-1.0, 0.5)]
    angle = 0.73
    transformed = [(math.cos(angle)*x - math.sin(angle)*y + 4,
                    math.sin(angle)*x + math.cos(angle)*y - 3) for x, y in points]
    stretched = [(2*x, y) for x, y in points]
    pairs = [(i, j) for i in range(len(points)) for j in range(i+1, len(points))]
    def distances(items):
        return [math.dist(items[i], items[j]) for i, j in pairs]
    original, rotated, changed = map(distances, (points, transformed, stretched))
    return {"pairs": pairs, "original_distances": original,
            "rotation_and_translation_distances": rotated,
            "stretched_distances": changed,
            "maximum_invariance_error": max(abs(a-b) for a,b in zip(original,rotated)),
            "interpretation": "Проверка геометрии представлений; координаты не названы переживаниями."}


def mix_once(values):
    return [0.5*values[i] + 0.25*values[(i+1)%3] + 0.25*values[(i+2)%3]
            for i in range(3)]


def recurrence_lab(seed=1729):
    rng = random.Random(seed)
    targets, single, recurrent, unrolled, pooled = [], [], [], [], []
    for _ in range(2000):
        target = rng.choice((-1.0, 1.0))
        inputs = [target + rng.gauss(0, 1.4) for _ in range(3)]
        state = inputs[:]
        for _ in range(4):
            state = mix_once(state)
        feedforward = mix_once(mix_once(mix_once(mix_once(inputs))))
        targets.append(target)
        single.append(inputs[0])
        recurrent.append(state[0])
        unrolled.append(feedforward[0])
        pooled.append(mean(inputs))
    return {"trials": len(targets), "mse_single_channel": mse(single, targets),
            "mse_recurrent_four_steps": mse(recurrent, targets),
            "mse_unrolled_four_layers": mse(unrolled, targets),
            "mse_direct_mean": mse(pooled, targets),
            "max_recurrent_unrolled_difference": max(abs(a-b) for a,b in zip(recurrent, unrolled)),
            "interpretation": "Четыре итерации и четыре развёрнутых слоя выполняют одинаковые операции. Прямое среднее — дополнительная альтернатива, а не равный по затратам контроль."}


def workspace_lab(seed=1729):
    rng = random.Random(seed)
    correct = {name: 0 for name in ("selected_broadcast", "no_broadcast", "random_selection", "direct_access")}
    trials = 3000
    for _ in range(trials):
        color, shape, distractor = [rng.randrange(3) for _ in range(3)]
        messages = {"color": color, "shape": shape, "noise": distractor}
        target = (color + shape) % 3
        chosen = rng.sample(list(messages), 2)
        random_workspace = {name: messages[name] for name in chosen}
        views = {"selected_broadcast": {"color": color, "shape": shape},
                 "no_broadcast": {}, "random_selection": random_workspace,
                 "direct_access": messages}
        for name, view in views.items():
            prediction = (view.get("color", 0) + view.get("shape", 0)) % 3
            correct[name] += prediction == target
    return {"trials": trials, "accuracy": {k:v/trials for k,v in correct.items()},
            "interpretation": "Правило и релевантные каналы заданы конструктором. Проверяется передача содержания; прямой доступ контролирует объяснение через простую доступность информации."}


def identify_source(commands, streams, allowed_lags):
    candidates = []
    for channel in range(2):
        for lag in allowed_lags:
            matches = mean(streams[channel][t] == commands[t-lag]
                           for t in range(3, len(commands)))
            candidates.append((matches, -lag, -channel, channel, lag))
    _, _, _, channel, lag = max(candidates)
    return channel, lag


def source_history_example():
    events = [("A",True),("B",False),("A",True),("B",True)]
    def update(previous, positive):
        prior = 0.5 + 0.8*(previous-0.5)
        likelihood = 0.75 if positive else 0.25
        return prior*likelihood/(prior*likelihood+(1-prior)*(1-likelihood))
    global_memory = 0.5
    source_memory = {}
    generic_memory = {}
    trace = []
    for source, positive in events:
        global_memory = update(global_memory, positive)
        source_memory[source] = update(source_memory.get(source,0.5),positive)
        generic_memory[source] = update(generic_memory.get(source,0.5),positive)
        trace.append({"observed_source_label":source,"supports_common_cause":positive,
                      "M0":update(0.5,positive),"M1":global_memory,
                      "M2":source_memory[source],"M1I":generic_memory[source]})
    return {"events":trace,"retention":0.8,
            "interpretation":"Метка источника наблюдаема и в этом примере безошибочна. Сохранение применяется при обращении к источнику. М2 и общий трекер М1И вычислительно совпадают."}


def source_lab(seed=1729):
    rng = random.Random(seed)
    results = {}
    for delay in (0, 2):
        correct = {k: 0 for k in ("current_alignment", "history_alignment", "generic_tracker", "shuffled_history")}
        future_accuracy = []
        for _ in range(300):
            commands = [rng.randrange(2) for _ in range(163)]
            controlled = rng.randrange(2)
            streams = [[rng.randrange(2) for _ in commands] for _ in range(2)]
            for t in range(3, len(commands)):
                streams[controlled][t] = commands[t-delay] ^ int(rng.random() < 0.12)
            training_commands = commands[:103]
            training_streams = [stream[:103] for stream in streams]
            current = identify_source(training_commands, training_streams, [0])
            history = identify_source(training_commands, training_streams, range(4))
            generic = identify_source(training_commands, training_streams, range(4))
            shuffled = training_commands[:]
            rng.shuffle(shuffled)
            wrong_history = identify_source(shuffled, training_streams, range(4))
            for name, choice in (("current_alignment",current), ("history_alignment",history),
                                 ("generic_tracker",generic), ("shuffled_history",wrong_history)):
                correct[name] += choice[0] == controlled
            channel, selected_lag = history
            future_accuracy.append(mean(streams[channel][t] == commands[t-selected_lag]
                                        for t in range(103,163)))
        results[str(delay)] = {"replicates": 300, "source_identification": {k:v/300 for k,v in correct.items()},
                               "held_out_match_rate": mean(future_accuracy)}
    return {"source_history_example":source_history_example(), "conditions_by_delay": results,
            "interpretation": "Модель истории и общий трекер намеренно идентичны. Называние входов собственными действиями не добавляет механизму специального самоотнесения."}


def internal_access_lab(seed=1729):
    rng = random.Random(seed)
    trials = 2000
    conditions = {name: {"private_monitor":0, "public_observer":0, "disconnected_monitor":0}
                  for name in ("baseline", "sham", "targeted_flip")}
    for _ in range(trials):
        private_bit = rng.randrange(2)
        public_action = rng.randrange(2)
        nuisance_bit = rng.randrange(2)
        for condition, counts in conditions.items():
            state = private_bit ^ int(condition == "targeted_flip")
            nuisance = nuisance_bit ^ int(condition == "sham")
            private_report = state
            observer_report = 0
            disconnected_report = 0
            counts["private_monitor"] += private_report == state
            counts["public_observer"] += observer_report == state
            counts["disconnected_monitor"] += disconnected_report == state
            # Публичное действие и несущественный бит не передаются частному датчику.
            assert public_action in (0,1) and nuisance in (0,1)
    return {"trials":trials, "accuracy": {c:{k:v/trials for k,v in d.items()} for c,d in conditions.items()},
            "interpretation": "Внутренний датчик получает бит явно по проекту. Это эталон причинного доступа, а не обнаруженная способность сложного ИИ и не критерий переживания."}


def revision_lab(seed=1729):
    rng = random.Random(seed)
    thresholds = (-0.5, 0.5)
    records = [(rng.uniform(-1.5,1.5), 0 if t < 600 else 1) for t in range(1200)]
    history = deque(maxlen=30)
    correct = {k: [0,0] for k in ("adaptive", "fixed", "narrative_only")}
    changes = 0
    selected = 0
    previous = 0
    trace = []
    for t,(x, rule) in enumerate(records):
        # Стратегия выбирается по прошлым примерам до получения текущего ответа.
        if history:
            losses = [sum(int(old_x >= threshold) != y for old_x,y in history)
                      for threshold in thresholds]
            selected = min(range(2), key=lambda k:(losses[k], k))
        changes += selected != previous
        previous = selected
        adaptive_prediction = int(x >= thresholds[selected])
        fixed_prediction = int(x >= thresholds[0])
        answer = int(x >= thresholds[rule])
        phase = int(t >= 600)
        for mode,prediction in (("adaptive",adaptive_prediction), ("fixed",fixed_prediction),
                                ("narrative_only",fixed_prediction)):
            correct[mode][phase] += prediction == answer
        if 595 <= t <= 635:
            trace.append({"step":t+1, "selected_strategy_before_answer":selected,
                          "adaptive_prediction":adaptive_prediction, "fixed_prediction":fixed_prediction,
                          "answer_after_prediction":answer})
        history.append((x,answer))
    return {"steps":1200, "memory_window":30, "strategy_changes":changes,
            "accuracy": {k:{"before":v[0]/600,"after":v[1]/600} for k,v in correct.items()},
            "trace_near_switch":trace,
            "interpretation": "Адаптивная версия сравнивает две заранее заданные стратегии. Narrative_only может описывать пересмотр, но её действие остаётся фиксированным. Язык и переживаемая рефлексия не моделируются."}


class Candidate:
    """Составная модель: убеждения, ограниченная передача, монитор, пересмотр."""
    def __init__(self, settings, mode):
        self.settings = settings
        self.mode = mode
        self.model = base.Agent(settings, "full")
        self.workspace = {}
        self.surprises = deque(maxlen=20)
        self.high_hazard_steps = 0
        self.current_hazard = settings.mapping_change_prior

    def begin(self, observation):
        if self.mode != "fixed_revision" and self.surprises:
            self.current_hazard = 0.12 if mean(self.surprises) > 0.35 else self.settings.mapping_change_prior
        else:
            self.current_hazard = self.settings.mapping_change_prior
        self.high_hazard_steps += self.current_hazard > self.settings.mapping_change_prior
        self.model.settings = replace(self.settings, mapping_change_prior=self.current_hazard)
        self.model.begin_step(observation)
        self.broadcast()

    def broadcast(self):
        self.workspace = {} if self.mode == "no_broadcast" else {
            "target_right":self.model.target_right_probability,
            "direct_mapping":self.model.direct_mapping_probability}

    def query(self):
        return self.mode != "no_broadcast" and self.model.should_query()

    def receive_extra(self, observation):
        self.model.receive_extra_observation(observation)
        self.broadcast()

    def decision_and_report(self):
        if self.mode == "direct_access":
            target = self.model.target_right_probability
            mapping = self.model.direct_mapping_probability
        else:
            target = self.workspace.get("target_right",0.5)
            mapping = self.workspace.get("direct_mapping",0.5)
        motor_error = self.settings.action_error_probability
        effect_matches_command = mapping*(1-motor_error)+(1-mapping)*motor_error
        def probability(command):
            effect_right = effect_matches_command if command == 1 else 1-effect_matches_command
            return target*effect_right+(1-target)*(1-effect_right)
        probs = [probability(command) for command in (0,1)]
        command = max(range(2),key=lambda k:(probs[k],-k))
        # Монитор и модуль выбора читают одну опубликованную версию состояния.
        report = {"target_right":target,"direct_mapping":mapping,
                  "predicted_success":probs[command], "revision_hazard":self.current_hazard}
        return command,probs[command],report

    def feedback(self, command, visible_effect):
        mapping = self.model.direct_mapping_probability
        error = self.settings.action_error_probability
        predicted_match = mapping*(1-error)+(1-mapping)*error
        likelihood = predicted_match if command == visible_effect else 1-predicted_match
        self.surprises.append(1-likelihood)
        self.model.observe_effect(command, visible_effect)


def candidate_lab(seed=1729):
    world = base.WorldSettings(steps=1000)
    settings = base.make_agent_settings(world)
    results = {}
    traces = {}
    fingerprints = []
    for mode in ("full", "direct_access", "no_broadcast", "fixed_revision"):
        env = base.Environment(world, seed)
        agent = Candidate(settings, mode)
        trace = []
        for t in range(world.steps):
            agent.begin(env.ordinary_observation())
            if agent.query():
                agent.receive_extra(env.buy_observation())
            command, prediction, report = agent.decision_and_report()
            if 495 <= t <= 520:
                trace.append({"step":t+1,"command":command,**report})
            effect = env.act(command,prediction)
            agent.feedback(command,effect)
        results[mode] = {phase:metric.report(world.query_cost) for phase,metric in env.finished_metrics().items()}
        results[mode]["high_hazard_steps"] = agent.high_hazard_steps
        fingerprints.append(env.scenario_fingerprint())
        traces[mode] = trace
    assert len(set(fingerprints)) == 1
    return {"steps":world.steps,"scenario_sha256":fingerprints[0],"metrics":results,"trace_near_switch":traces,
            "interpretation": "Составной прототип с двумя опубликованными убеждениями, монитором и правилом пересмотра темпа обучения. Direct_access проверяет, требуется ли именно данная организация передачи. Все результаты функциональные."}


LABS = {2:geometry_lab,3:recurrence_lab,4:workspace_lab,5:source_lab,
        6:internal_access_lab,7:revision_lab,8:candidate_lab}


def self_test():
    assert geometry_lab()["maximum_invariance_error"] < 1e-12
    assert recurrence_lab()["max_recurrent_unrolled_difference"] == 0
    ws = workspace_lab()["accuracy"]
    assert ws["selected_broadcast"] == ws["direct_access"] == 1.0
    example = source_history_example()["events"]
    assert math.isclose(example[2]["M1"],0.7105263157894737)
    assert example[2]["M2"] == 0.875
    assert all(row["M2"] == row["M1I"] for row in example)
    assert math.isclose(example[3]["M1"],127/148)
    access = internal_access_lab()["accuracy"]
    assert all(c["private_monitor"] == 1.0 for c in access.values())
    rev = revision_lab()["accuracy"]
    assert rev["fixed"] == rev["narrative_only"]
    candidate = candidate_lab()
    assert candidate["metrics"]["full"] == candidate["metrics"]["direct_access"]
    assert candidate["trace_near_switch"]["full"] == candidate["trace_near_switch"]["direct_access"]
    assert candidate == candidate_lab()
    print("Проверки пройдены: геометрия, развёртывание, передача, доступ, действие, воспроизводимость.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab",type=int,choices=list(LABS),help="Без параметра запускаются работы 2–8")
    parser.add_argument("--seed",type=int,default=1729)
    parser.add_argument("--json",type=Path,default=Path("mechanisms_results.json"))
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    selected = [args.lab] if args.lab else list(LABS)
    report = {"seed":args.seed,"schema_version":1,
              "interpretation":"Учебные механизмы. Показателя наличия сознания нет.",
              "labs":{str(number):LABS[number](args.seed) for number in selected}}
    args.json.parent.mkdir(parents=True,exist_ok=True)
    args.json.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for number in selected:
        print("Работа",number,"завершена.")
    print("JSON:",args.json.resolve())


if __name__ == "__main__":
    main()
