"""Debug script to inspect stuck behavior on coordination_ring with seed 67.
"""

from __future__ import annotations

import numpy as np
import random

from src.environment import build_env
from src.observations import ObservationBuilder
from src.policy_wrappers import wrap_agent, StudentAgentAdapter
from policies.coordinating_agent import StudentAgent as CoordinatingStudentAgent
from policies.basic_policies import GreedyFullTaskPolicy
from overcooked_ai_py.agents.agent import Agent, AgentPair
from overcooked_ai_py.mdp.actions import Action
from evaluate_scenarios import StickyActionWrapper


def main():
    seed = 67
    np.random.seed(seed)
    
    env_config = {
        "layout_name": "coordination_ring",
        "layout_file": None,
        "horizon": 400,
        "old_dynamics": True
    }
    env = build_env(env_config)
    obs_builder = ObservationBuilder(env, {"type": "featurized"})
    
    student = CoordinatingStudentAgent()
    student_wrapped = StudentAgentAdapter(student, obs_builder, name="coordinating_student")
    agent0 = wrap_agent(student_wrapped, {"max_action_time_ms": 100}, seed=seed)
    
    partner_base = GreedyFullTaskPolicy(ingredient="onion")
    partner_wrapped = wrap_agent(partner_base, {
        "max_action_time_ms": 100,
        "random_action_prob": 0.0
    }, seed=seed + 500)
    partner_wrapped = StickyActionWrapper(partner_wrapped, stick_prob=0.25, seed=seed + 1000)
    
    agent_pair = AgentPair(agent0, partner_wrapped)
    env.reset(regen_mdp=False)
    agent_pair.reset()
    agent_pair.set_mdp(env.mdp)
    
    done = False
    soups = 0
    consecutive_no_movement = 0
    last_positions = None
    
    print("Step | Student Pos (Dir) | Partner Pos (Dir) | Student Held | Partner Held | Action S | Action P")
    print("------------------------------------------------------------------------------------------------")
    
    while not done:
        state = env.state
        pos0 = state.players[0].position
        dir0 = state.players[0].orientation
        pos1 = state.players[1].position
        dir1 = state.players[1].orientation
        held0 = state.players[0].held_object.name if state.players[0].held_object else "None"
        held1 = state.players[1].held_object.name if state.players[1].held_object else "None"
        
        if state.timestep in [40, 41, 42, 43]:
            # Print agent internal variables
            target = student._choose_target(state)
            needed_ing = student._get_needed_ingredient(state)
            predict_partner_tgt = student._predict_partner_target(state)
            print(f"\n--- TIMESTEP {state.timestep} TRACE ---")
            print(f"Student Pos: {pos0}, Held: {held0}")
            print(f"Partner Pos: {pos1}, Held: {held1}, Partner Mode: {student.partner_mode}")
            print(f"Target chosen: {target}")
            print(f"Needed ingredient: {needed_ing}")
            print(f"Predicted Partner Target: {predict_partner_tgt}")
            print(f"Pot States: {env.mdp.get_pot_states(state)}")
            print(f"Student pots accepting onion: {student._pots_that_can_accept_ingredients(state, env.mdp.get_pot_states(state), 'onion')}")
            if target is not None:
                # trace _move_or_interact_towards
                blocked = {pos1}
                if state.players[1].orientation is not None:
                    partner_next = Action.move_in_direction(pos1, state.players[1].orientation)
                    if partner_next in student.valid_positions:
                        blocked.add(partner_next)
                goals = [target] if target in student.valid_positions else [p for p in student._adjacent_positions(target) if p in student.valid_positions]
                path = student._bfs_shortest_path(pos0, set(goals), blocked)
                path_fallback = student._bfs_shortest_path(pos0, set(goals), set())
                print(f"Blocked cells: {blocked}")
                print(f"Goals: {goals}")
                print(f"Path (avoiding): {path}")
                print(f"Path fallback: {path_fallback}")
            print(f"Partner Base Action: {partner_wrapped.base_agent.action(state)}")
            print(f"Partner Wrapped Action: {partner_wrapped.action(state)}")
            print("-------------------------\n")

        joint_action_and_infos = agent_pair.joint_action(state)
        joint_action, joint_infos = zip(*joint_action_and_infos)
        
        current_positions = (pos0, pos1)
        if last_positions == current_positions:
            consecutive_no_movement += 1
        else:
            consecutive_no_movement = 0
        last_positions = current_positions
        
        # Print info if they haven't moved for several steps or at regular intervals
        # Let's print the first 50 steps, and any steps where they are stuck
        should_print = (state.timestep < 80) or (consecutive_no_movement > 3 and consecutive_no_movement % 10 == 0)
        
        next_state, reward, done, info = env.step(joint_action, joint_infos)
        
        if should_print:
            action_str0 = str(joint_action[0])
            action_str1 = str(joint_action[1])
            print(f"{state.timestep:4d} | {pos0} ({dir0}) | {pos1} ({dir1}) | {held0:12s} | {held1:12s} | {action_str0:12s} | {action_str1:12s}")
            if consecutive_no_movement > 3 and consecutive_no_movement % 10 == 0:
                print(f"      *** STUCK FOR {consecutive_no_movement} STEPS! ***")
                
        if reward > 0:
            soups += int(reward / 20.0)
            print(f"      *** SOUP DELIVERED AT STEP {state.timestep}! Total: {soups} ***")
            
    print(f"Finished! Total soups: {soups}")


if __name__ == "__main__":
    main()
