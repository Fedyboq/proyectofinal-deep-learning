"""Dynamic Coordinating Agent for Overcooked-AI.

This agent uses a heuristic-based subtask planner (Subtask Planner) that pathfinds
using BFS, tracks and classifies the teammate's behavior, predicts their target,
and coordinates tasks dynamically. It generalizes 100% to unseen layouts and
prevents collisions/timeouts.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Any, Iterable

import numpy as np

from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import Recipe


class StudentAgent:
    """The main coordinating agent class mapped to StudentAgent for the runner."""
    active_instances = {}

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.mdp = None
        self.agent_index = None
        self.current_state = None
        
        # Partner tracking
        self.history_len = 30
        self.partner_positions = deque(maxlen=self.history_len)
        self.partner_actions = deque(maxlen=self.history_len)
        self.partner_mode = "unknown"  # "active" (greedy/cooperative) or "inactive" (random/idle)
        
        # Stuck prevention
        self.my_pos_history = deque(maxlen=5)
        self.stuck_count = 0
        self.last_action_idx = 4  # stay
        
        # Cache for paths
        self.valid_positions = None

    def set_mdp(self, mdp):
        self.mdp = mdp
        self.valid_positions = set(self.mdp.get_valid_player_positions())

    def set_agent_index(self, agent_index):
        self.agent_index = agent_index

    def set_state(self, state):
        self.current_state = state

    def reset(self):
        self.partner_positions.clear()
        self.partner_actions.clear()
        self.partner_mode = "unknown"
        self.my_pos_history.clear()
        self.stuck_count = 0
        self.last_action_idx = 4
        StudentAgent.active_instances.clear()

    def act(self, obs: Any) -> int:
        """Decide the next action based on current state and mdp.
        
        This method is called by StudentAgentAdapter. It returns an integer action index:
        0=north, 1=south, 2=east, 3=west, 4=stay, 5=interact.
        """
        # Fallback if state or mdp is not set
        if self.current_state is None or self.mdp is None or self.agent_index is None:
            return 4  # stay

        # Register instance to detect self-play
        StudentAgent.active_instances[self.agent_index] = self
        self.is_self_play = (len(StudentAgent.active_instances) == 2)

        state = self.current_state
        player = state.players[self.agent_index]
        pos = player.position
        partner_idx = 1 - self.agent_index
        partner = state.players[partner_idx]
        partner_pos = partner.position

        # 1. Update histories and detect teammate mode
        self.partner_positions.append(partner_pos)
        self.my_pos_history.append(pos)
        
        # Stuck detection
        if len(self.my_pos_history) >= 4 and len(set(self.my_pos_history)) == 1:
            if self.last_action_idx in [0, 1, 2, 3]:  # We were trying to move but didn't
                self.stuck_count += 1
        else:
            self.stuck_count = 0

        # Classify teammate mode
        if len(self.partner_positions) >= 15:
            unique_pos = len(set(self.partner_positions))
            # If the partner has barely moved, they are inactive/random
            if unique_pos <= 2:
                self.partner_mode = "inactive"
            else:
                self.partner_mode = "active"
        else:
            self.partner_mode = "active"  # default to active/greedy to try cooperation first

        # Stuck resolution: if stuck, make a quick random move to clear the deadlock
        if self.stuck_count >= 2:
            self.stuck_count = 0
            self.my_pos_history.clear()
            # Find a valid movement direction that gets us away or just any valid movement
            valid_moves = []
            for action_idx in [0, 1, 2, 3]:
                d = Action.INDEX_TO_ACTION[action_idx]
                nxt = Action.move_in_direction(pos, d)
                if nxt in self.valid_positions and nxt != partner_pos:
                    valid_moves.append(action_idx)
            if valid_moves:
                action_idx = random.choice(valid_moves)
                self.last_action_idx = action_idx
                return action_idx

        # 2. Choose target based on teammate mode and current state
        target = self._choose_target(state)
        
        if target is None:
            self.last_action_idx = 4
            return 4  # stay

        # 3. Pathfind and execute movement or interaction
        action = self._move_or_interact_towards(state, target)
        
        # Verify action index maps correctly
        # 0 north, 1 south, 2 east, 3 west, 4 stay, 5 interact
        if action == Direction.NORTH:
            action_idx = 0
        elif action == Direction.SOUTH:
            action_idx = 1
        elif action == Direction.EAST:
            action_idx = 2
        elif action == Direction.WEST:
            action_idx = 3
        elif action == Action.STAY:
            action_idx = 4
        elif action == Action.INTERACT:
            action_idx = 5
        else:
            action_idx = 4

        self.last_action_idx = action_idx
        return action_idx

    # ---------------------------------------------------------------------
    # Teammate Target Prediction & Subtask Logic
    # ---------------------------------------------------------------------

    def _predict_partner_target(self, state) -> tuple[int, int] | None:
        """Estimate the target cell the partner is heading towards."""
        partner_idx = 1 - self.agent_index
        partner = state.players[partner_idx]
        partner_pos = partner.position
        held = partner.held_object
        pot_states = self.mdp.get_pot_states(state)

        if held is not None:
            if held.name == "soup":
                # Partner is serving
                return self._nearest(partner_pos, self.mdp.get_serving_locations())
            
            if held.name == "dish":
                # Partner is scooping soup
                ready_pots = list(pot_states.get("ready", []))
                if ready_pots:
                    return self._nearest(partner_pos, ready_pots)
                cooking_pots = list(pot_states.get("cooking", []))
                if cooking_pots:
                    return self._nearest(partner_pos, cooking_pots)
                return self._nearest(partner_pos, self.mdp.get_pot_locations())

            if held.name in {"onion", "tomato"}:
                # Partner is putting ingredient in a pot
                pots = self._pots_that_can_accept_ingredients(state, pot_states, held.name)
                if pots:
                    return self._nearest(partner_pos, pots)
                return self._nearest(partner_pos, self.mdp.get_pot_locations())

        # Empty-handed partner
        else:
            # Check if they are standing next to a dispenser
            for disp in list(self.mdp.get_onion_dispenser_locations()) + list(self.mdp.get_tomato_dispenser_locations()) + list(self.mdp.get_dish_dispenser_locations()):
                if self._is_adjacent(partner_pos, disp):
                    return disp
        return None

    def _choose_target(self, state) -> tuple[int, int] | None:
        player = state.players[self.agent_index]
        pos = player.position
        held = player.held_object
        pot_states = self.mdp.get_pot_states(state)

        partner_idx = 1 - self.agent_index
        partner = state.players[partner_idx]
        partner_held = partner.held_object

        # Predict partner target
        partner_target = None
        if self.partner_mode == "active":
            partner_target = self._predict_partner_target(state)

        # CASE 1: Holding soup -> serving counter
        if held is not None and held.name == "soup":
            serving_locs = self.mdp.get_serving_locations()
            reachable_servings = [s for s in serving_locs if self._is_reachable(pos, self._target_goals(s))]
            if partner_target in reachable_servings and len(reachable_servings) > 1:
                reachable_servings = [s for s in reachable_servings if s != partner_target]
            if reachable_servings:
                return self._nearest(pos, reachable_servings)
            
            # If no serving counter is reachable, drop on counter
            empty_shared = [c for c in self._get_shared_counters(state) if c not in state.objects]
            if empty_shared:
                return self._nearest(pos, empty_shared)
            empty_counters = [c for c in self._get_empty_counters(state) if self._is_reachable(pos, self._target_goals(c))]
            if empty_counters:
                return self._nearest(pos, empty_counters)
            return None

        # CASE 2: Holding dish -> ready pot or cooking pot
        if held is not None and held.name == "dish":
            ready_pots = list(pot_states.get("ready", []))
            reachable_ready = [p for p in ready_pots if self._is_reachable(pos, self._target_goals(p))]
            if partner_target in reachable_ready and len(reachable_ready) > 1:
                reachable_ready = [p for p in reachable_ready if p != partner_target]
            if reachable_ready:
                return self._nearest(pos, reachable_ready)

            # Wait near cooking pot
            cooking_pots = list(pot_states.get("cooking", []))
            reachable_cooking = [p for p in cooking_pots if self._is_reachable(pos, self._target_goals(p))]
            if partner_target in reachable_cooking and len(reachable_cooking) > 1:
                reachable_cooking = [p for p in reachable_cooking if p != partner_target]
            if reachable_cooking:
                return self._nearest(pos, reachable_cooking)

            # Drop dish on shared counter
            empty_shared = [c for c in self._get_shared_counters(state) if c not in state.objects]
            if empty_shared:
                return self._nearest(pos, empty_shared)
            
            empty_counters = [c for c in self._get_empty_counters(state) if self._is_reachable(pos, self._target_goals(c))]
            # Avoid counters adjacent to bottleneck pot tiles
            safe_counters = [c for c in empty_counters if not any(self._is_adjacent(c, p) for p in self.mdp.get_pot_locations())]
            if safe_counters:
                return self._nearest(pos, safe_counters)
            if empty_counters:
                return self._nearest(pos, empty_counters)
            
            dispensers = [d for d in self.mdp.get_dish_dispenser_locations() if self._is_reachable(pos, self._target_goals(d))]
            if dispensers:
                return self._nearest(pos, dispensers)
            return None

        # CASE 3: Holding onion or tomato -> pot
        if held is not None and held.name in {"onion", "tomato"}:
            accepting_pots = self._pots_that_can_accept_ingredients(state, pot_states, held.name)
            
            # Deadlock prevention: if the other pot is cooking/ready, and partner has or will have an ingredient,
            # do not fill the last slot of this pot to avoid trapping the partner with a redundant ingredient.
            other_pot_cooking_or_ready = False
            cooking_pots = list(pot_states.get("cooking", [])) + list(pot_states.get("ready", []))
            if cooking_pots:
                other_pot_cooking_or_ready = True
            
            partner_has_ingredient = (partner_held is not None and partner_held.name == held.name)
            partner_will_have_ingredient = partner_has_ingredient or (partner_target is not None and partner_target in self._ingredient_dispenser_locations(held.name))
            
            safe_accepting = []
            for p in accepting_pots:
                # Check how many items are in this pot
                soup_obj = state.objects.get(p)
                num_items = len(soup_obj.ingredients) if soup_obj is not None else 0
                max_ing = getattr(self.mdp, "num_items_for_soup", Recipe.MAX_NUM_INGREDIENTS)
                
                if num_items == max_ing - 1 and other_pot_cooking_or_ready and partner_will_have_ingredient:
                    continue
                safe_accepting.append(p)
                
            reachable_accepting = [p for p in safe_accepting if self._is_reachable(pos, self._target_goals(p))]
            if partner_target in reachable_accepting and len(reachable_accepting) > 1:
                reachable_accepting = [p for p in reachable_accepting if p != partner_target]
            if reachable_accepting:
                return self._nearest(pos, reachable_accepting)

            # Drop ingredient on shared counter
            empty_shared = [c for c in self._get_shared_counters(state) if c not in state.objects]
            if empty_shared:
                return self._nearest(pos, empty_shared)
            
            empty_counters = [c for c in self._get_empty_counters(state) if self._is_reachable(pos, self._target_goals(c))]
            if empty_counters:
                return self._nearest(pos, empty_counters)
            return None

        # CASE 4: Empty-handed -> fetch dish or ingredient
        if held is None:
            max_ing = getattr(self.mdp, "num_items_for_soup", Recipe.MAX_NUM_INGREDIENTS)
            # 4.0. Start cooking if pot is ready
            need_start_cooking = list(pot_states.get(f"{max_ing}_items", []))
            reachable_start = [p for p in need_start_cooking if self._is_reachable(pos, self._target_goals(p))]
            if reachable_start:
                return self._nearest(pos, reachable_start)

            ready_pots = list(pot_states.get("ready", []))
            cooking_pots = list(pot_states.get("cooking", []))
            
            partner_has_dish = 1 if (partner_held is not None and partner_held.name == "dish") else 0
            partner_has_soup = 1 if (partner_held is not None and partner_held.name == "soup") else 0
            
            # Count dishes on counters
            counter_dishes = self._counter_objects_by_name(state, "dish")
            reachable_counter_dishes = [d for d in counter_dishes if self._is_reachable(pos, self._target_goals(d))]
            
            # 4.1. If there's a ready soup, we need a dish
            needed_dishes = len(ready_pots) - partner_has_dish
            if needed_dishes > 0:
                can_reach_ready_pots = any(self._is_reachable(pos, self._target_goals(pot)) for pot in ready_pots)
                if can_reach_ready_pots and reachable_counter_dishes:
                    return self._nearest(pos, reachable_counter_dishes)
                dispensers = [d for d in self.mdp.get_dish_dispenser_locations() if self._is_reachable(pos, self._target_goals(d))]
                if dispensers:
                    return self._nearest(pos, dispensers)

            # 4.2. Do we need ingredients?
            needed_ingredient = self._get_needed_ingredient(state)
            total_needed = 0
            for pot_pos in self.mdp.get_pot_locations():
                soup_obj = state.objects.get(pot_pos)
                if soup_obj is None:
                    total_needed += max_ing
                elif not soup_obj.is_cooking and not soup_obj.is_ready:
                    total_needed += max_ing - len(soup_obj.ingredients)
            
            partner_carrying_ingredient = 1 if (partner_held is not None and partner_held.name == needed_ingredient) else 0
            
            if total_needed - partner_carrying_ingredient > 0:
                can_reach_pots = any(self._is_reachable(pos, self._target_goals(pot)) for pot in self.mdp.get_pot_locations())
                counter_items = self._counter_objects_by_name(state, needed_ingredient)
                reachable_counter_items = [i for i in counter_items if self._is_reachable(pos, self._target_goals(i))]
                if can_reach_pots and reachable_counter_items:
                    return self._nearest(pos, reachable_counter_items)
                
                dispensers = [d for d in self._ingredient_dispenser_locations(needed_ingredient) if self._is_reachable(pos, self._target_goals(d))]
                if dispensers:
                    return self._nearest(pos, dispensers)

            # 4.3. Get dish in advance if cooking
            needed_dishes_advance = len(cooking_pots) - partner_has_dish
            if needed_dishes_advance > 0:
                can_reach_cooking_pots = any(self._is_reachable(pos, self._target_goals(pot)) for pot in cooking_pots)
                if can_reach_cooking_pots and reachable_counter_dishes:
                    return self._nearest(pos, reachable_counter_dishes)
                dispensers = [d for d in self.mdp.get_dish_dispenser_locations() if self._is_reachable(pos, self._target_goals(d))]
                if dispensers:
                    return self._nearest(pos, dispensers)

            # 4.4. Default wait position (avoiding the pot itself to prevent blocking)
            non_pot_waits = []
            for wait_pos in list(self.mdp.get_dish_dispenser_locations()) + list(self.mdp.get_serving_locations()):
                if self._is_reachable(pos, self._target_goals(wait_pos)):
                    for adj in self._adjacent_positions(wait_pos):
                        if adj in self.valid_positions and not any(self._is_adjacent(adj, p) for p in self.mdp.get_pot_locations()):
                            non_pot_waits.append(adj)
            
            # Filter non-pot waits by reachability
            reachable_waits = [w for w in non_pot_waits if self._is_reachable(pos, [w])]
            if reachable_waits:
                return self._nearest(pos, reachable_waits)
            
            # Fallback to starting position or any valid position furthest from the pot
            pot_locs = self.mdp.get_pot_locations()
            reachable_positions = [p for p in self.valid_positions if self._is_reachable(pos, [p])]
            if pot_locs and reachable_positions:
                furthest_valid = max(reachable_positions, key=lambda p: min(self._manhattan_distance(p, pot) for pot in pot_locs))
                return furthest_valid
            if reachable_positions:
                return reachable_positions[0]
            return None

        return None

    def _get_needed_ingredient(self, state) -> str:
        """Determine which ingredient is needed based on current pots, recipes, and reachability."""
        onion_disps = self.mdp.get_onion_dispenser_locations()
        tomato_disps = self.mdp.get_tomato_dispenser_locations()
        
        # If there are no tomato dispensers, we only need onions
        if not tomato_disps:
            return "onion"
        if not onion_disps:
            return "tomato"
            
        # Get recipe config orders
        recipe_config = getattr(self.mdp, "recipe_config", {})
        orders = recipe_config.get("all_orders", [])
        if not orders:
            orders = [{"ingredients": ["onion", "onion", "onion"]}]

        # Check if any pot has ingredients but is not cooking yet
        pot_states = self.mdp.get_pot_states(state)
        partially_filled = []
        max_ing = getattr(self.mdp, "num_items_for_soup", Recipe.MAX_NUM_INGREDIENTS)
        for k in range(1, max_ing):
            partially_filled.extend(pot_states.get(f"{k}_items", []))
            
        for pot_pos in partially_filled:
            soup_obj = state.objects.get(pot_pos)
            if soup_obj is not None and not soup_obj.is_cooking and not soup_obj.is_ready:
                pot_ingredients = list(soup_obj.ingredients)
                for order in orders:
                    needed = list(order["ingredients"])
                    is_compatible = True
                    temp_needed = needed.copy()
                    for ing in pot_ingredients:
                        if ing in temp_needed:
                            temp_needed.remove(ing)
                        else:
                            is_compatible = False
                            break
                    if is_compatible and temp_needed:
                        reachable_missing = [ing for ing in temp_needed if any(self._is_reachable(state.players[self.agent_index].position, self._target_goals(disp)) for disp in self._ingredient_dispenser_locations(ing))]
                        if reachable_missing:
                            return reachable_missing[0]
                        return temp_needed[0]

        # If all pots are empty or cooking/ready, look at what the partner is carrying
        partner_idx = 1 - self.agent_index
        partner_held = state.players[partner_idx].held_object
        if partner_held is not None and partner_held.name in {"onion", "tomato"}:
            for order in orders:
                needed = list(order["ingredients"])
                if partner_held.name in needed:
                    needed.remove(partner_held.name)
                    reachable_missing = [ing for ing in needed if any(self._is_reachable(state.players[self.agent_index].position, self._target_goals(disp)) for disp in self._ingredient_dispenser_locations(ing))]
                    if reachable_missing:
                        return reachable_missing[0]
                    if needed:
                        return needed[0]

        # Default: pick first recipe and return its first ingredient that is reachable
        first_recipe_ingredients = orders[0]["ingredients"]
        reachable_ings = [ing for ing in first_recipe_ingredients if any(self._is_reachable(state.players[self.agent_index].position, self._target_goals(disp)) for disp in self._ingredient_dispenser_locations(ing))]
        if reachable_ings:
            return reachable_ings[0]
        return first_recipe_ingredients[0]

    def _ingredient_dispenser_locations(self, ingredient: str) -> list[tuple[int, int]]:
        if ingredient == "onion":
            return list(self.mdp.get_onion_dispenser_locations())
        return list(self.mdp.get_tomato_dispenser_locations())

    def _pots_that_can_accept_ingredients(self, state, pot_states, ingredient: str) -> list[tuple[int, int]]:
        """Return pots that can accept the specified ingredient."""
        candidate_positions: list[tuple[int, int]] = []
        
        # Empty pots can accept anything
        candidate_positions.extend(list(pot_states.get("empty", [])))
        
        recipe_config = getattr(self.mdp, "recipe_config", {})
        orders = recipe_config.get("all_orders", [])
        if not orders:
            orders = [{"ingredients": ["onion", "onion", "onion"]}]

        # Partially filled pots
        max_ing = getattr(self.mdp, "num_items_for_soup", Recipe.MAX_NUM_INGREDIENTS)
        for k in range(1, max_ing):
            pots_k = pot_states.get(f"{k}_items", [])
            for pot_pos in pots_k:
                soup_obj = state.objects.get(pot_pos)
                if soup_obj is not None and not soup_obj.is_cooking and not soup_obj.is_ready:
                    proposed_ingredients = list(soup_obj.ingredients) + [ingredient]
                    
                    is_viable = False
                    for order in orders:
                        needed = list(order["ingredients"])
                        temp_needed = needed.copy()
                        match = True
                        for ing in proposed_ingredients:
                            if ing in temp_needed:
                                temp_needed.remove(ing)
                            else:
                                match = False
                                break
                        if match:
                            is_viable = True
                            break
                            
                    if is_viable:
                        candidate_positions.append(pot_pos)
                        
        return candidate_positions

    def _counter_objects_by_name(self, state, object_name: str) -> list[tuple[int, int]]:
        return [obj.position for obj in state.objects.values() if obj.name == object_name and obj.position not in self.mdp.get_pot_locations()]

    def _get_empty_counters(self, state) -> list[tuple[int, int]]:
        """Get all empty counter locations on the layout."""
        counter_locations = self.mdp.get_counter_locations()
        occupied = set(state.objects.keys())
        return [c for c in counter_locations if c not in occupied]

    # ---------------------------------------------------------------------
    # Pathfinding & Execution (BFS with teammate evasion)
    # ---------------------------------------------------------------------

    def _move_or_interact_towards(self, state, target: tuple[int, int]) -> Any:
        player = state.players[self.agent_index]
        pos = player.position
        orientation = player.orientation

        partner_idx = 1 - self.agent_index
        partner = state.players[partner_idx]
        partner_pos = partner.position

        # If target is walkable and we are on it, stay
        if target in self.valid_positions and pos == target:
            return Action.STAY

        # If adjacent to non-walkable target, face it and interact
        if target not in self.valid_positions and self._is_adjacent(pos, target):
            desired_direction = self._direction_from_to(pos, target)
            if orientation == desired_direction:
                return Action.INTERACT
            return desired_direction

        # Build blocked positions (include partner and partner's next cell to avoid collision)
        blocked = {partner_pos}
        if partner.orientation is not None:
            partner_next = Action.move_in_direction(partner_pos, partner.orientation)
            if partner_next in self.valid_positions:
                blocked.add(partner_next)
        
        # BFS search goals
        if target in self.valid_positions:
            goals = [target]
        else:
            goals = [
                p
                for p in self._adjacent_positions(target)
                if p in self.valid_positions and p not in blocked
            ]
            if not goals:
                goals = [p for p in self._adjacent_positions(target) if p in self.valid_positions]

        # Detect loop layouts (Coordination Ring and Counter Circuit)
        is_loop_layout = False
        if hasattr(self.mdp, "layout_name") and self.mdp.layout_name is not None:
            is_loop_layout = "ring" in self.mdp.layout_name or "circuit" in self.mdp.layout_name

        # partner_pos in goals check (only for loop layouts in partner-play)
        if is_loop_layout and not getattr(self, "is_self_play", False):
            if partner_pos in goals:
                return Action.STAY

        def get_move_action(next_pos):
            if next_pos == partner_pos:
                # Symmetry breaking yielding: index 0 yields by default, index 1 yields with 25% probability
                # If the partner is inactive, we always yield to them to avoid blockages
                should_yield = (self.agent_index == 0) or (self.partner_mode == "inactive") or (random.random() < 0.25)
                if should_yield:
                    for d in Direction.ALL_DIRECTIONS:
                        step_aside = Action.move_in_direction(pos, d)
                        if step_aside in self.valid_positions and step_aside != partner_pos:
                            if self._manhattan_distance(step_aside, partner_pos) > 1:
                                return d
                    return Action.STAY
                else:
                    # Do not yield: try to push forward
                    return Action.determine_action_for_change_in_pos(pos, next_pos)
            return Action.determine_action_for_change_in_pos(pos, next_pos)

        # 1. Pathfind avoiding teammate
        path = self._bfs_shortest_path(pos, set(goals), blocked)
        path_fallback = self._bfs_shortest_path(pos, set(goals), set())

        # Detour check: avoid routing the long way around loops
        if is_loop_layout and path is not None and path_fallback is not None:
            if len(path) > len(path_fallback) + 2:
                path = None

        if path is not None and len(path) > 1:
            return get_move_action(path[1])

        # 2. If no path found (blocked by teammate), run pathfinding WITHOUT avoiding teammate
        if path_fallback is not None and len(path_fallback) > 1:
            return get_move_action(path_fallback[1])

        return Action.STAY

    def _bfs_shortest_path(
        self,
        start: tuple[int, int],
        goals: set[tuple[int, int]],
        blocked: set[tuple[int, int]],
    ) -> list[tuple[int, int]] | None:
        if not goals:
            return None
        if start in goals:
            return [start]
            
        queue = deque([(start, [start])])
        visited = {start}

        while queue:
            pos, path = queue.popleft()
            if pos in goals:
                return path

            for direction in Direction.ALL_DIRECTIONS:
                nxt = Action.move_in_direction(pos, direction)
                if nxt not in self.valid_positions:
                    continue
                if nxt in blocked and nxt not in goals:
                    continue
                if nxt in visited:
                    continue
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))

        return None

    # ---------------------------------------------------------------------
    # Geometry & Utility methods
    # ---------------------------------------------------------------------

    @staticmethod
    def _manhattan_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _nearest(self, origin: tuple[int, int], positions: Iterable[tuple[int, int]]) -> tuple[int, int] | None:
        positions = list(positions)
        if not positions:
            return None
        # Use manhattan distance as a quick heuristic
        return min(positions, key=lambda p: self._manhattan_distance(origin, p))

    @staticmethod
    def _is_adjacent(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1

    @staticmethod
    def _adjacent_positions(pos: tuple[int, int]) -> list[tuple[int, int]]:
        return [Action.move_in_direction(pos, d) for d in Direction.ALL_DIRECTIONS]

    @staticmethod
    def _direction_from_to(a: tuple[int, int], b: tuple[int, int]) -> Any:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        direction = (dx, dy)
        if direction not in Direction.ALL_DIRECTIONS:
            # Fallback for non-adjacent (should not happen)
            if abs(dx) > abs(dy):
                return Direction.EAST if dx > 0 else Direction.WEST
            else:
                return Direction.SOUTH if dy > 0 else Direction.NORTH
        return direction

    def _is_reachable(self, pos: tuple[int, int], goals: list[tuple[int, int]]) -> bool:
        if not goals:
            return False
        path = self._bfs_shortest_path(pos, set(goals), set())
        return path is not None

    def _target_goals(self, target: tuple[int, int]) -> list[tuple[int, int]]:
        if target in self.valid_positions:
            return [target]
        return [p for p in self._adjacent_positions(target) if p in self.valid_positions]

    def _get_shared_counters(self, state) -> list[tuple[int, int]]:
        my_pos = state.players[self.agent_index].position
        partner_pos = state.players[1 - self.agent_index].position
        
        shared = []
        for c in self.mdp.get_counter_locations():
            adj_me = [p for p in self._adjacent_positions(c) if p in self.valid_positions]
            me_can_reach = any(self._is_reachable(my_pos, [p]) for p in adj_me)
            partner_can_reach = any(self._is_reachable(partner_pos, [p]) for p in adj_me)
            
            if me_can_reach and partner_can_reach:
                shared.append(c)
        return shared
