"""Validation script for CoordinatingAgent.

Runs evaluations against various partner profiles (greedy, random, noisy, self-play)
across different layouts and prints the final competition scores.
"""

from __future__ import annotations

import time
import numpy as np

from src.config import load_yaml
from src.environment import build_env
from src.observations import ObservationBuilder
from src.policy_loader import build_policy
from src.policy_wrappers import wrap_agent, StudentAgentAdapter
from policies.coordinating_agent import StudentAgent as CoordinatingStudentAgent
from policies.basic_policies import GreedyFullTaskPolicy, RandomMotionPolicy
from overcooked_ai_py.agents.agent import AgentPair


def run_scenario(layout_name: str, partner_type: str, seeds: list[int], noise_prob: float = 0.0):
    print(f"\n==================================================")
    print(f"Scenario: Layout={layout_name}, Partner={partner_type}, Noise={noise_prob}")
    print(f"==================================================")
    
    # 1. Build environment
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
        # Set seeds
        np.random.seed(seed)
        
        # 2. Build agents
        student = CoordinatingStudentAgent()
        # Wrap student
        student_wrapped = StudentAgentAdapter(student, obs_builder, name="coordinating_student")
        agent0 = wrap_agent(student_wrapped, {"max_action_time_ms": 100}, seed=seed)
        
        # Build partner
        if partner_type == "greedy":
            partner_base = GreedyFullTaskPolicy(ingredient="onion")
        elif partner_type == "random":
            partner_base = RandomMotionPolicy(seed=seed)
        elif partner_type == "self":
            partner_base = CoordinatingStudentAgent()
            partner_base = StudentAgentAdapter(partner_base, obs_builder, name="coordinating_partner")
        else:
            raise ValueError(f"Unknown partner type: {partner_type}")
            
        partner_wrapped = wrap_agent(partner_base, {
            "max_action_time_ms": 100,
            "random_action_prob": noise_prob
        }, seed=seed + 500)
        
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
            
            # Time the decision making of our agent
            start_t = time.perf_counter()
            joint_action_and_infos = agent_pair.joint_action(state)
            elapsed = time.perf_counter() - start_t
            step_times.append(elapsed * 1000.0) # in ms
            
            joint_action, joint_infos = zip(*joint_action_and_infos)
            
            # Check timeouts
            if joint_infos[0].get("timeout_action_replaced", False):
                timeouts += 1
                
            next_state, reward, done, info = env.step(joint_action, joint_infos)
            
            # In Overcooked-AI, a delivery is made if reward > 0
            if reward > 0:
                soups += int(reward / 20.0) # Each soup is usually 20 points
                if first_delivery is None:
                    first_delivery = state.timestep
                last_delivery = state.timestep
                
        # Calculate Score
        # Score = 10000 * soups + 10 * (horizon - last) + (horizon - first) - penalty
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
    
    # 1. Cramped Room (Standard Layout)
    results["cramped_greedy"] = run_scenario("cramped_room", "greedy", seeds)
    results["cramped_noisy"] = run_scenario("cramped_room", "greedy", seeds, noise_prob=0.2)
    results["cramped_random"] = run_scenario("cramped_room", "random", seeds)
    results["cramped_self"] = run_scenario("cramped_room", "self", seeds)
    
    # 2. Forced Coordination (Standard Layout)
    results["forced_greedy"] = run_scenario("forced_coordination", "greedy", seeds)
    results["forced_self"] = run_scenario("forced_coordination", "self", seeds)

    # 3. Asymmetric Advantages (Standard Layout)
    results["asymmetric_greedy"] = run_scenario("asymmetric_advantages", "greedy", seeds)
    results["asymmetric_self"] = run_scenario("asymmetric_advantages", "self", seeds)

    # 4. Coordination Ring (Standard Layout)
    results["ring_greedy"] = run_scenario("coordination_ring", "greedy", seeds)
    results["ring_self"] = run_scenario("coordination_ring", "self", seeds)

    # 5. Counter Circuit (Standard Layout)
    results["circuit_greedy"] = run_scenario("counter_circuit", "greedy", seeds)
    results["circuit_self"] = run_scenario("counter_circuit", "self", seeds)
    
    print("\n==================================================")
    print("ALL SCENARIOS COMPLETED")
    print("==================================================")
    for name, r in results.items():
        print(f"{name:16}: Soups={r['mean_soups']:.2f}, Timeouts={r['mean_timeouts']:.2f}, Step Time={r['mean_step_time_ms']:.2f}ms, Score={r['mean_score']:.1f}")


if __name__ == "__main__":
    main()
