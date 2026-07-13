"""Custom evaluation script for Scenarios 1, 2, 3 and 4.
"""

from __future__ import annotations

import time
import numpy as np
import random

from src.config import load_yaml
from src.environment import build_env
from src.observations import ObservationBuilder
from src.policy_loader import build_policy
from src.policy_wrappers import wrap_agent, StudentAgentAdapter
from policies.coordinating_agent import StudentAgent as CoordinatingStudentAgent
from policies.basic_policies import GreedyFullTaskPolicy, RandomMotionPolicy
from overcooked_ai_py.agents.agent import Agent, AgentPair


class StickyActionWrapper(Agent):
    """Wraps an agent to repeat its previous action with a certain probability."""

    def __init__(self, base_agent: Agent, stick_prob: float = 0.0, seed: int | None = None):
        super().__init__()
        self.base_agent = base_agent
        self.stick_prob = float(stick_prob)
        self.rng = np.random.default_rng(seed)
        self.last_action = None

    def reset(self):
        super().reset()
        if hasattr(self, "base_agent"):
            self.base_agent.reset()
        self.last_action = None

    def set_agent_index(self, agent_index):
        super().set_agent_index(agent_index)
        self.base_agent.set_agent_index(agent_index)

    def set_mdp(self, mdp):
        super().set_mdp(mdp)
        self.base_agent.set_mdp(mdp)

    def action(self, state):
        if self.stick_prob > 0 and self.last_action is not None and self.rng.random() < self.stick_prob:
            # Return the last action
            return self.last_action, {
                "sticky_override": True,
                "policy_name": getattr(self.base_agent, "name", "sticky_wrapped")
            }

        action, info = self.base_agent.action(state)
        self.last_action = action
        return action, info


def run_scenario_custom(layout_name: str, partner_type: str, seeds: list[int], noise_prob: float = 0.0, stick_prob: float = 0.0):
    print(f"\n==================================================")
    print(f"Scenario: Layout={layout_name}, Partner={partner_type}, Noise={noise_prob}, Sticky={stick_prob}")
    print(f"==================================================")
    
    # Build environment
    env_config = {
        "layout_name": layout_name,
        "layout_file": None,
        "horizon": 400,
        "old_dynamics": True
    }
    env = build_env(env_config)
    obs_builder = ObservationBuilder(env, {"type": "featurized"})
    
    scores = []
    soups_delivered = []
    step_times = []
    timeouts_list = []
    
    for seed in seeds:
        np.random.seed(seed)
        
        # Build student agent
        student = CoordinatingStudentAgent()
        student_wrapped = StudentAgentAdapter(student, obs_builder, name="coordinating_student")
        agent0 = wrap_agent(student_wrapped, {"max_action_time_ms": 100}, seed=seed)
        
        # Build partner agent
        if partner_type == "greedy":
            partner_base = GreedyFullTaskPolicy(ingredient="onion")
        elif partner_type == "random":
            partner_base = RandomMotionPolicy(seed=seed)
        else:
            raise ValueError(f"Unknown partner type: {partner_type}")
            
        # Apply wrappers (first base wraps like max action time, noise, etc.)
        partner_wrapped = wrap_agent(partner_base, {
            "max_action_time_ms": 100,
            "random_action_prob": noise_prob
        }, seed=seed + 500)
        
        # Apply sticky actions wrapper on top
        if stick_prob > 0:
            partner_wrapped = StickyActionWrapper(partner_wrapped, stick_prob=stick_prob, seed=seed + 1000)
        
        agent_pair = AgentPair(agent0, partner_wrapped)
        env.reset(regen_mdp=False)
        agent_pair.reset()
        agent_pair.set_mdp(env.mdp)
        
        done = False
        first_delivery = None
        last_delivery = None
        soups = 0
        timeouts = 0
        
        while not done:
            state = env.state
            
            start_t = time.perf_counter()
            joint_action_and_infos = agent_pair.joint_action(state)
            elapsed = time.perf_counter() - start_t
            step_times.append(elapsed * 1000.0) # in ms
            
            joint_action, joint_infos = zip(*joint_action_and_infos)
            
            # Check timeouts
            if joint_infos[0].get("timeout_action_replaced", False):
                timeouts += 1
                
            next_state, reward, done, info = env.step(joint_action, joint_infos)
            
            if reward > 0:
                soups += int(reward / 20.0)
                if first_delivery is None:
                    first_delivery = state.timestep
                last_delivery = state.timestep
                
        if soups > 0:
            horizon = env_config["horizon"]
            first_val = first_delivery if first_delivery is not None else horizon
            last_val = last_delivery if last_delivery is not None else horizon
            penalty = min(100 * timeouts, 5000)
            score = 10000 * soups + 10 * (horizon - last_val) + (horizon - first_val) - penalty
        else:
            score = 0
            
        scores.append(score)
        soups_delivered.append(soups)
        timeouts_list.append(timeouts)
        print(f"Seed {seed}: Soups={soups}, Timeouts={timeouts}, Score={score:.1f}")
        
    mean_score = np.mean(scores)
    mean_soups = np.mean(soups_delivered)
    mean_time = np.mean(step_times)
    mean_timeouts = np.mean(timeouts_list)
    
    print(f"--- Summary ---")
    print(f"Mean Soups: {mean_soups:.2f}")
    print(f"Mean Timeouts: {mean_timeouts:.2f}")
    print(f"Mean Step Time: {mean_time:.2f} ms (Max: {np.max(step_times):.2f} ms)")
    print(f"Official Mean Score: {mean_score:.2f}")
    
    return {
        "mean_score": mean_score,
        "mean_soups": mean_soups,
        "mean_step_time_ms": mean_time,
        "mean_timeouts": mean_timeouts
    }


def main():
    seeds = [67, 68, 69]
    results = {}
    
    # Escenario 1: asymmetric_advantages, greedy
    results["scenario1_asymmetric_greedy"] = run_scenario_custom(
        layout_name="asymmetric_advantages", partner_type="greedy", seeds=seeds, noise_prob=0.0, stick_prob=0.0
    )
    
    # Escenario 2: coordination_ring, greedy + sticky (test 25% stickiness)
    results["scenario2_ring_sticky_25"] = run_scenario_custom(
        layout_name="coordination_ring", partner_type="greedy", seeds=seeds, noise_prob=0.0, stick_prob=0.25
    )
    
    # Escenario 3: counter_circuit, greedy + sticky + random (test 25% stickiness, 20% noise)
    results["scenario3_circuit_sticky_25_noisy_20"] = run_scenario_custom(
        layout_name="counter_circuit", partner_type="greedy", seeds=seeds, noise_prob=0.20, stick_prob=0.25
    )

    # Escenario 4 Baseline: test random_motion on different layouts (cramped_room, asymmetric_advantages, coordination_ring, counter_circuit)
    print("\n--- Running Scenario 4 Baselines (Random Partner) ---")
    results["scenario4_cramped_random"] = run_scenario_custom(
        layout_name="cramped_room", partner_type="random", seeds=seeds
    )
    results["scenario4_asymmetric_random"] = run_scenario_custom(
        layout_name="asymmetric_advantages", partner_type="random", seeds=seeds
    )
    results["scenario4_ring_random"] = run_scenario_custom(
        layout_name="coordination_ring", partner_type="random", seeds=seeds
    )
    results["scenario4_circuit_random"] = run_scenario_custom(
        layout_name="counter_circuit", partner_type="random", seeds=seeds
    )

    print("\n==================================================")
    print("ALL SCENARIOS COMPLETED")
    print("==================================================")
    for name, r in results.items():
        print(f"{name:32}: Soups={r['mean_soups']:.2f}, Timeouts={r['mean_timeouts']:.2f}, Step Time={r['mean_step_time_ms']:.2f}ms, Score={r['mean_score']:.1f}")


if __name__ == "__main__":
    main()
