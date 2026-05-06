#!/usr/bin/env python3
"""Lightweight Model Predictive Control demos.

The controller here is intentionally small and readable: it optimizes action
sequences for a 2D point-mass model with the cross-entropy method (CEM). This
is not a replacement for industrial MPC solvers, but it is a useful local
reproduction of the MPC idea:

    observe state -> roll out candidate future controls -> score costs
    -> keep elites -> refit action distribution -> execute first action
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PointMassDynamics:
    """First-order point-mass dynamics: x[t+1] = x[t] + dt * clip(u[t])."""

    dt: float = 0.18
    action_limit: float = 1.0

    def step(self, position: np.ndarray, action: np.ndarray) -> np.ndarray:
        action = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        return np.asarray(position, dtype=np.float32) + self.dt * action

    def rollout(self, position: np.ndarray, actions: np.ndarray) -> np.ndarray:
        positions = [np.asarray(position, dtype=np.float32)]
        current = positions[0]
        for action in actions:
            current = self.step(current, action)
            positions.append(current)
        return np.asarray(positions, dtype=np.float32)


class CEMMPCController:
    """CEM-based MPC for a 2D reaching task."""

    def __init__(
        self,
        dynamics: PointMassDynamics | None = None,
        horizon: int = 12,
        num_samples: int = 256,
        iterations: int = 4,
        elite_frac: float = 0.12,
        action_dim: int = 2,
        action_limit: float = 1.0,
        action_penalty: float = 0.02,
        terminal_weight: float = 5.0,
        seed: int | None = 0,
    ):
        self.dynamics = dynamics or PointMassDynamics(action_limit=action_limit)
        self.horizon = horizon
        self.num_samples = num_samples
        self.iterations = iterations
        self.elite_frac = elite_frac
        self.action_dim = action_dim
        self.action_limit = action_limit
        self.action_penalty = action_penalty
        self.terminal_weight = terminal_weight
        self.rng = np.random.default_rng(seed)

    def sequence_cost(self, position: np.ndarray, goal: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Score action sequences.

        Args:
            position: shape (2,)
            goal: shape (2,)
            actions: shape (N, horizon, action_dim)

        Returns:
            cost: shape (N,), lower is better
        """
        batch = actions.shape[0]
        positions = np.repeat(np.asarray(position, dtype=np.float32)[None, :], batch, axis=0)
        goal = np.asarray(goal, dtype=np.float32)[None, :]
        cost = np.zeros(batch, dtype=np.float32)

        for t in range(self.horizon):
            action = np.clip(actions[:, t, :], -self.action_limit, self.action_limit)
            positions = positions + self.dynamics.dt * action
            distance_cost = np.sum((positions - goal) ** 2, axis=1)
            control_cost = self.action_penalty * np.sum(action**2, axis=1)
            cost += distance_cost + control_cost

        terminal_cost = self.terminal_weight * np.sum((positions - goal) ** 2, axis=1)
        return cost + terminal_cost

    def plan(self, position: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, float]:
        mean = np.zeros((self.horizon, self.action_dim), dtype=np.float32)
        std = np.ones_like(mean, dtype=np.float32) * 0.8
        elite_count = max(1, int(self.num_samples * self.elite_frac))

        for _ in range(self.iterations):
            samples = self.rng.normal(mean, std, size=(self.num_samples, self.horizon, self.action_dim))
            samples = np.clip(samples, -self.action_limit, self.action_limit).astype(np.float32)
            costs = self.sequence_cost(position, goal, samples)
            elite_idx = np.argsort(costs)[:elite_count]
            elites = samples[elite_idx]
            mean = elites.mean(axis=0)
            std = elites.std(axis=0) + 1e-3

        final_cost = float(self.sequence_cost(position, goal, mean[None, :, :])[0])
        return np.clip(mean, -self.action_limit, self.action_limit), final_cost

    def act(self, position: np.ndarray, goal: np.ndarray) -> np.ndarray:
        plan, _ = self.plan(position, goal)
        return plan[0]


# Backwards-friendly alias for docs and quick imports.
MPCController = CEMMPCController


def demo() -> None:
    controller = CEMMPCController(seed=0)
    pos = np.array([-0.8, -0.6], dtype=np.float32)
    goal = np.array([0.75, 0.55], dtype=np.float32)
    for _ in range(20):
        action = controller.act(pos, goal)
        pos = controller.dynamics.step(pos, action)
    print("final_position", np.round(pos, 3), "goal", goal)


if __name__ == "__main__":
    demo()

