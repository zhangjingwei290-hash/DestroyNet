METHODS = ('ours_v12', 'ablation_no_adaptive_q', 'ablation_no_coupled_repair', 'ablation_no_multimode')
PAIR_NAMES = dict(zip(METHODS[1:], ('ours_vs_no_adaptive_q', 'ours_vs_no_coupled_repair', 'ours_vs_no_multimode')))
# Frozen action IDs are spatial=0, point=1, route=2.
# External reports use the experiment contract: point=0, spatial=1, route=2.
MODE_IDS = (1, 0, 2)
REPAIRS = ('greedy', 'regret2', 'regret3', 'noisy_greedy')
