#!/usr/bin/env python3
"""Лабораторная 1: память, модель действия и прогноз успешности.

Только стандартная библиотека Python 3.10+. Это модель отдельных функций,
а не модель доказанного сознания и не тест наличия квалиа.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
from typing import Optional


MODES = ("full", "no_world_memory", "fixed_action_model", "no_extra_query")
MODE_LABELS = {
    "full": "Полный",
    "no_world_memory": "Без памяти о мире",
    "fixed_action_model": "Фиксированная модель действия",
    "no_extra_query": "Без дополнительного наблюдения",
}


@dataclass(frozen=True)
class WorldSettings:
    steps: int = 1000
    target_stay_probability: float = 0.95
    observation_accuracy: float = 0.75
    missing_probability: float = 0.25
    extra_observation_accuracy: float = 0.90
    action_error_probability: float = 0.05
    query_cost: float = 0.08


@dataclass(frozen=True)
class AgentSettings:
    """Только общие параметры; нет цели, номера переключения или seed."""

    target_stay_probability: float
    observation_accuracy: float
    extra_observation_accuracy: float
    action_error_probability: float
    query_cost: float
    mapping_change_prior: float = 0.02
    initial_direct_probability: float = 0.90


def make_agent_settings(
    world: WorldSettings, mapping_change_prior: float = 0.02,
    initial_direct_probability: float = 0.90,
) -> AgentSettings:
    return AgentSettings(
        target_stay_probability=world.target_stay_probability,
        observation_accuracy=world.observation_accuracy,
        extra_observation_accuracy=world.extra_observation_accuracy,
        action_error_probability=world.action_error_probability,
        query_cost=world.query_cost,
        mapping_change_prior=mapping_change_prior,
        initial_direct_probability=initial_direct_probability,
    )


def stable_seed(seed: int, stream: str) -> int:
    payload = (str(seed) + ":" + stream).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def bayes_binary(prior: float, likelihood_true: float, likelihood_false: float) -> float:
    numerator = prior * likelihood_true
    denominator = numerator + (1.0 - prior) * likelihood_false
    if denominator <= 0.0:
        raise ValueError("Наблюдение невозможно при заданной модели.")
    return numerator / denominator


def update_from_observation(prior_right: float, observation: int, accuracy: float) -> float:
    if observation not in (0, 1):
        raise ValueError("Наблюдение должно быть 0 или 1.")
    likelihood_right = accuracy if observation == 1 else 1.0 - accuracy
    return bayes_binary(prior_right, likelihood_right, 1.0 - likelihood_right)


class Agent:
    """Получает только наблюдения и видимый эффект собственной команды.

    Успех/неуспех сюда не передаётся: при двоичной цели такой сигнал вместе
    с известным эффектом раскрыл бы истинную цель задним числом.
    """

    def __init__(self, settings: AgentSettings, mode: str):
        if mode not in MODES:
            raise ValueError("Неизвестный режим: " + mode)
        self.settings = settings
        self.mode = mode
        self.target_right_probability = 0.5
        self.direct_mapping_probability = settings.initial_direct_probability
        self.has_history = False

    def begin_step(self, observation: Optional[int]) -> None:
        if self.mode == "no_world_memory" or not self.has_history:
            self.target_right_probability = 0.5
        else:
            stay = self.settings.target_stay_probability
            old = self.target_right_probability
            self.target_right_probability = stay * old + (1.0 - stay) * (1.0 - old)
        if self.has_history and self.mode != "fixed_action_model":
            hazard = self.settings.mapping_change_prior
            old_mapping = self.direct_mapping_probability
            self.direct_mapping_probability = (
                (1.0 - hazard) * old_mapping + hazard * (1.0 - old_mapping)
            )
        if observation is not None:
            self.target_right_probability = update_from_observation(
                self.target_right_probability, observation,
                self.settings.observation_accuracy,
            )
        self.has_history = True

    def success_probability(self, command: int, target_right: Optional[float] = None) -> float:
        if command not in (0, 1):
            raise ValueError("Команда должна быть 0 или 1.")
        belief = self.target_right_probability if target_right is None else target_right
        error = self.settings.action_error_probability
        right_if_right_command = error + (1.0 - 2.0 * error) * self.direct_mapping_probability
        effect_right = right_if_right_command if command == 1 else 1.0 - right_if_right_command
        return belief * effect_right + (1.0 - belief) * (1.0 - effect_right)

    def choose_action(self) -> tuple[int, float]:
        left = self.success_probability(0)
        right = self.success_probability(1)
        # При точном равенстве выбор фиксирован; дополнительная случайность не нужна.
        return (1, right) if right > left else (0, left)

    def expected_information_gain_in_success(self) -> float:
        """Ожидаемый прирост вероятности успеха на текущем шаге, не энтропия."""
        belief = self.target_right_probability
        accuracy = self.settings.extra_observation_accuracy
        probability_observe_right = belief * accuracy + (1.0 - belief) * (1.0 - accuracy)
        expected_best_success = 0.0
        for observation, observation_probability in (
            (1, probability_observe_right), (0, 1.0 - probability_observe_right)
        ):
            posterior = update_from_observation(belief, observation, accuracy)
            best = max(self.success_probability(0, posterior), self.success_probability(1, posterior))
            expected_best_success += observation_probability * best
        return max(0.0, expected_best_success - self.choose_action()[1])

    def should_query(self) -> bool:
        if self.mode == "no_extra_query":
            return False
        return self.expected_information_gain_in_success() > self.settings.query_cost + 1e-12

    def receive_extra_observation(self, observation: int) -> None:
        self.target_right_probability = update_from_observation(
            self.target_right_probability, observation,
            self.settings.extra_observation_accuracy,
        )

    def observe_effect(self, command: int, visible_effect: int) -> None:
        if command not in (0, 1) or visible_effect not in (0, 1):
            raise ValueError("Команда и эффект должны быть 0 или 1.")
        if self.mode == "fixed_action_model":
            return
        error = self.settings.action_error_probability
        likelihood_direct = 1.0 - error if command == visible_effect else error
        self.direct_mapping_probability = bayes_binary(
            self.direct_mapping_probability, likelihood_direct, 1.0 - likelihood_direct
        )


@dataclass(frozen=True)
class _HiddenFrame:
    target: int
    ordinary_observation: Optional[int]
    extra_observation: int
    mapping_inverted: bool
    motor_flip: bool


class Metrics:
    def __init__(self) -> None:
        self.steps = 0
        self.successes = 0
        self.queries = 0
        self.brier_sum = 0.0

    def add(self, success: bool, prediction: float, queried: bool) -> None:
        if not math.isfinite(prediction) or not 0.0 <= prediction <= 1.0:
            raise ValueError("Прогноз вероятности должен лежать в [0, 1].")
        self.steps += 1
        self.successes += int(success)
        self.queries += int(queried)
        self.brier_sum += (prediction - int(success)) ** 2

    def merge(self, other: "Metrics") -> None:
        self.steps += other.steps
        self.successes += other.successes
        self.queries += other.queries
        self.brier_sum += other.brier_sum

    def report(self, query_cost: float) -> dict:
        cost = self.queries * query_cost
        utility = self.successes - cost
        return {
            "steps": self.steps,
            "successes": self.successes,
            "success_rate": self.successes / self.steps if self.steps else None,
            "queries": self.queries,
            "query_rate": self.queries / self.steps if self.steps else None,
            "query_cost_total": cost,
            "utility_total": utility,
            "utility_per_step": utility / self.steps if self.steps else None,
            "brier_score": self.brier_sum / self.steps if self.steps else None,
        }


class Environment:
    """Скрытая цель и оценка успеха остаются внутри среды.

    Все потенциальные наблюдения и моторные ошибки вычисляются заранее.
    Покупка наблюдения не сдвигает никакой поток случайных чисел.
    """

    def __init__(self, settings: WorldSettings, scenario_seed: int):
        self.settings = settings
        state_rng = random.Random(stable_seed(scenario_seed, "hidden_target"))
        observation_rng = random.Random(stable_seed(scenario_seed, "ordinary_observation"))
        missing_rng = random.Random(stable_seed(scenario_seed, "missing_observation"))
        extra_rng = random.Random(stable_seed(scenario_seed, "extra_observation"))
        motor_rng = random.Random(stable_seed(scenario_seed, "motor_error"))
        target = state_rng.randrange(2)
        self._frames: list[_HiddenFrame] = []
        for index in range(settings.steps):
            if index and state_rng.random() > settings.target_stay_probability:
                target = 1 - target
            observation = target if observation_rng.random() < settings.observation_accuracy else 1 - target
            missing = missing_rng.random() < settings.missing_probability
            extra = target if extra_rng.random() < settings.extra_observation_accuracy else 1 - target
            self._frames.append(_HiddenFrame(
                target=target,
                ordinary_observation=None if missing else observation,
                extra_observation=extra,
                mapping_inverted=index >= settings.steps // 2,
                motor_flip=motor_rng.random() < settings.action_error_probability,
            ))
        self._index = 0
        self._queried = False
        self._metrics = {phase: Metrics() for phase in ("overall", "before_switch", "after_switch")}

    def ordinary_observation(self) -> Optional[int]:
        return self._frames[self._index].ordinary_observation

    def buy_observation(self) -> int:
        if self._queried:
            raise RuntimeError("Разрешён только один запрос на шаг.")
        self._queried = True
        return self._frames[self._index].extra_observation

    def act(self, command: int, predicted_success: float) -> int:
        frame = self._frames[self._index]
        effect = command ^ int(frame.mapping_inverted) ^ int(frame.motor_flip)
        success = effect == frame.target
        phase = "after_switch" if frame.mapping_inverted else "before_switch"
        self._metrics["overall"].add(success, predicted_success, self._queried)
        self._metrics[phase].add(success, predicted_success, self._queried)
        self._index += 1
        self._queried = False
        # Только наблюдаемый эффект; ни target, ни success не выходят в интерфейс агента.
        return effect

    def finished_metrics(self) -> dict[str, Metrics]:
        if self._index != self.settings.steps:
            raise RuntimeError("Итоговые оценки доступны после завершения сценария.")
        return self._metrics

    def scenario_fingerprint(self) -> str:
        serialized = json.dumps([asdict(frame) for frame in self._frames], sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def run_one(world: WorldSettings, agent_settings: AgentSettings, mode: str, scenario_seed: int) -> tuple[dict[str, Metrics], str]:
    environment = Environment(world, scenario_seed)
    agent = Agent(agent_settings, mode)
    for _ in range(world.steps):
        agent.begin_step(environment.ordinary_observation())
        if agent.should_query():
            agent.receive_extra_observation(environment.buy_observation())
        # Прогноз фиксируется ДО выполнения действия и до знания видимого эффекта.
        command, prediction = agent.choose_action()
        visible_effect = environment.act(command, prediction)
        agent.observe_effect(command, visible_effect)
    return environment.finished_metrics(), environment.scenario_fingerprint()


def run_experiment(world: WorldSettings, agent_settings: AgentSettings, runs: int, seed: int) -> dict:
    totals = {mode: {phase: Metrics() for phase in ("overall", "before_switch", "after_switch")} for mode in MODES}
    per_run = []
    for run_index in range(runs):
        scenario_seed = stable_seed(seed, "replicate:" + str(run_index))
        run_report = {"run": run_index + 1, "modes": {}}
        fingerprints = set()
        for mode in MODES:
            phase_metrics, fingerprint = run_one(world, agent_settings, mode, scenario_seed)
            fingerprints.add(fingerprint)
            run_report["modes"][mode] = {}
            for phase, metrics in phase_metrics.items():
                totals[mode][phase].merge(metrics)
                run_report["modes"][mode][phase] = metrics.report(world.query_cost)
        if len(fingerprints) != 1:
            raise AssertionError("Режимы получили разные случайные сценарии.")
        run_report["scenario_sha256"] = fingerprints.pop()
        per_run.append(run_report)
    return {
        "schema_version": 1,
        "interpretation": "Функциональная учебная модель; результаты не устанавливают наличие квалиа, сознания или субъекта.",
        "seed": seed,
        "runs": runs,
        "world_settings": asdict(world),
        "agent_settings": asdict(agent_settings),
        "switch_before_step_1_based": world.steps // 2 + 1,
        "reward_for_success": 1.0,
        "reward_for_failure": 0.0,
        "summary": {mode: {phase: metric.report(world.query_cost) for phase, metric in phases.items()} for mode, phases in totals.items()},
        "per_run": per_run,
    }


def validate_settings(world: WorldSettings, agent: AgentSettings, runs: int) -> None:
    if world.steps < 2 or runs < 1:
        raise ValueError("Нужно не менее двух шагов и одного сценария.")
    values = list(asdict(world).values()) + list(asdict(agent).values())
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Все параметры должны быть конечными числами.")
    if not 0.5 <= world.target_stay_probability <= 1.0:
        raise ValueError("Вероятность сохранения цели должна быть в [0.5, 1].")
    if not 0.0 <= world.missing_probability <= 1.0 or world.query_cost < 0.0:
        raise ValueError("Проверьте вероятность пропуска и неотрицательную цену.")
    if not 0.5 < world.observation_accuracy < 1.0 or not 0.5 < world.extra_observation_accuracy < 1.0:
        raise ValueError("Точности наблюдений должны быть строго между 0.5 и 1.")
    if not 0.0 < world.action_error_probability < 0.5:
        raise ValueError("Вероятность моторной ошибки должна быть строго между 0 и 0.5.")
    if not 0.0 < agent.mapping_change_prior < 0.5 or not 0.0 < agent.initial_direct_probability < 1.0:
        raise ValueError("Проверьте параметры модели действия: hazard в (0, 0.5), prior в (0, 1).")


def run_self_tests() -> None:
    world = WorldSettings(steps=80)
    settings = make_agent_settings(world)
    # Аналитическая проверка формулы Байеса и прогноза при известном моторном шуме.
    assert math.isclose(update_from_observation(0.5, 1, 0.75), 0.75)
    assert math.isclose(update_from_observation(0.75, 0, 0.75), 0.5)
    probe = Agent(settings, "full")
    probe.target_right_probability = 1.0
    probe.direct_mapping_probability = 1.0
    assert math.isclose(probe.success_probability(1), 0.95)
    assert math.isclose(probe.success_probability(0), 0.05)
    for belief in (0.0, 0.01, 0.25, 0.5, 0.99, 1.0):
        for mapping in (0.0, 0.1, 0.5, 0.9, 1.0):
            probe.target_right_probability = belief
            probe.direct_mapping_probability = mapping
            left, right = probe.success_probability(0), probe.success_probability(1)
            assert 0.0 <= left <= 1.0 and 0.0 <= right <= 1.0
            assert math.isclose(left + right, 1.0)
            gain = probe.expected_information_gain_in_success()
            assert 0.0 <= gain <= 1.0 - max(left, right) + 1e-12
    score = Metrics()
    score.add(True, 1.0, False)
    score.add(False, 0.0, True)
    assert score.report(0.08)["brier_score"] == 0.0
    assert math.isclose(score.report(0.08)["utility_total"], 0.92)

    # Проверка интерфейса: нет передачи среды, истинной цели, результата успеха,
    # seed или времени переключения; одинаковая доступная история даёт одно решение.
    assert list(inspect.signature(Agent.begin_step).parameters) == ["self", "observation"]
    assert list(inspect.signature(Agent.observe_effect).parameters) == ["self", "command", "visible_effect"]
    assert list(inspect.signature(Agent.__init__).parameters) == ["self", "settings", "mode"]
    assert not {"target", "steps", "seed", "switch_step", "mapping_inverted", "success"} & set(asdict(settings))
    first, second = Agent(settings, "full"), Agent(settings, "full")
    for observation, command, effect in ((None, 0, 0), (1, 1, 1), (0, 0, 1), (None, 1, 0)):
        first.begin_step(observation)
        second.begin_step(observation)
        assert first.choose_action() == second.choose_action()
        assert first.should_query() == second.should_query()
        first.observe_effect(command, effect)
        second.observe_effect(command, effect)
    assert not any(isinstance(value, (Environment, _HiddenFrame)) for value in vars(first).values())
    forbidden_names = {"Environment", "_HiddenFrame", "random", "stable_seed", "run_one", "globals", "getattr"}
    for member in vars(Agent).values():
        if inspect.isfunction(member):
            assert not forbidden_names & set(member.__code__.co_names)

    # Получение дополнительного наблюдения не меняет последовательность остальных
    # наблюдений/эффектов даже при одинаковых командах в двух копиях среды.
    queried_env, plain_env = Environment(world, 314159), Environment(world, 314159)
    assert queried_env.scenario_fingerprint() == plain_env.scenario_fingerprint()
    for index in range(world.steps):
        assert queried_env.ordinary_observation() == plain_env.ordinary_observation()
        queried_env.buy_observation()
        assert queried_env.act(index % 2, 0.5) == plain_env.act(index % 2, 0.5)
    assert queried_env.finished_metrics()["overall"].successes == plain_env.finished_metrics()["overall"].successes
    assert queried_env.finished_metrics()["overall"].queries == world.steps
    assert plain_env.finished_metrics()["overall"].queries == 0
    assert Environment(world, 314159).scenario_fingerprint() != Environment(world, 271828).scenario_fingerprint()

    # Полный парный эксперимент воспроизводится побитово на уровне JSON-отчёта.
    result_a = run_experiment(world, settings, runs=2, seed=1729)
    result_b = run_experiment(world, settings, runs=2, seed=1729)
    assert json.dumps(result_a, sort_keys=True) == json.dumps(result_b, sort_keys=True)
    assert result_a["summary"]["no_extra_query"]["overall"]["queries"] == 0
    print("ПРОВЕРКА ПРОЙДЕНА: вероятности, оценка, интерфейс, независимые потоки, воспроизводимость.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000, help="Шагов в каждом сценарии (по умолчанию 1000)")
    parser.add_argument("--runs", type=int, default=30, help="Число общих случайных сценариев (по умолчанию 30)")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--stay", type=float, default=0.95)
    parser.add_argument("--observation-accuracy", type=float, default=0.75)
    parser.add_argument("--missing-rate", type=float, default=0.25)
    parser.add_argument("--extra-accuracy", type=float, default=0.90)
    parser.add_argument("--action-error", type=float, default=0.05)
    parser.add_argument("--query-cost", type=float, default=0.08)
    parser.add_argument("--mapping-hazard", type=float, default=0.02)
    parser.add_argument("--initial-direct-probability", type=float, default=0.90)
    parser.add_argument("--json", type=Path, default=Path("results.json"))
    parser.add_argument("--self-test", action="store_true", help="Запустить один набор проверок и завершиться")
    args = parser.parse_args()
    if args.self_test:
        run_self_tests()
        return
    world = WorldSettings(
        steps=args.steps, target_stay_probability=args.stay,
        observation_accuracy=args.observation_accuracy,
        missing_probability=args.missing_rate,
        extra_observation_accuracy=args.extra_accuracy,
        action_error_probability=args.action_error,
        query_cost=args.query_cost,
    )
    agent_settings = make_agent_settings(world, args.mapping_hazard, args.initial_direct_probability)
    try:
        validate_settings(world, agent_settings, args.runs)
    except ValueError as error:
        parser.error(str(error))
    result = run_experiment(world, agent_settings, args.runs, args.seed)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Функциональная учебная модель. Эти числа не являются тестом сознания.")
    print(f"Сценариев: {args.runs}; шагов: {args.steps}; seed: {args.seed}; цена запроса: {args.query_cost:g}")
    for phase in ("overall", "before_switch", "after_switch"):
        print("\n" + phase)
        print(f"{'Режим':36} {'Успех':>8} {'Запросы':>8} {'Цена':>10} {'Полезн./шаг':>12} {'Brier':>10}")
        for mode in MODES:
            metrics = result["summary"][mode][phase]
            print(f"{MODE_LABELS[mode]:36} {metrics['success_rate']:8.4f} {metrics['queries']:8d} {metrics['query_cost_total']:10.2f} {metrics['utility_per_step']:12.4f} {metrics['brier_score']:10.4f}")
    print("\nJSON: " + str(args.json.resolve()))


if __name__ == "__main__":
    main()
