"""Seed policy. OpenEvolve changes only the seven numeric weights."""
from vmagent.gpu.policies import SchedulingPolicy

# EVOLVE-BLOCK-START
WEIGHTS = (0.4, 0.6, 0.3, 0.8, 0.25, 0.2, 0.25)
# EVOLVE-BLOCK-END


class WeightedPolicy(SchedulingPolicy):
    proactive_migration = False

    def __init__(self, weights):
        self.weights = weights

    def score(self, context, action):
        fragmentation, alignment, packing, waiting, preemption, migration, time = self.weights
        if action.kind == "place":
            delta = action.fragmentation_delta
            return fragmentation*delta/(1.+abs(delta))-alignment*action.tetris+packing*action.packing
        if action.kind == "wait":
            return waiting + time*min(2., action.delay_sec/300.)
        penalty = preemption if action.kind == "preempt" else migration
        return penalty + action.gpu_cost_sec/(action.gpu_cost_sec+300.) + time*min(2., action.delay_sec/300.)


class Policy(WeightedPolicy):
    def __init__(self):
        super().__init__(WEIGHTS)
