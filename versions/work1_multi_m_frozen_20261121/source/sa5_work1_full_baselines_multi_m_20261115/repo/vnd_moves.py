import numpy as np

def moves(routes, name, rng):
    """Exhaustive one-move neighborhoods, shuffled traversal; all customer IDs preserved."""
    positions = [(ri, ci) for ri, row in enumerate(routes) for ci in range(len(row))]
    order = rng.permutation(len(positions))
    if name == 'relocate':
        targets = [(ri, ci) for ri, row in enumerate(routes) for ci in range(len(row)+1)] + [(len(routes), 0)]
        target_order = rng.permutation(len(targets))
        for oi in order:
            ri, ci = positions[oi]
            for ti in target_order:
                rj, cj = targets[ti]
                if ri == rj and cj in (ci, ci+1):
                    continue
                trial = [list(row) for row in routes]
                customer = trial[ri].pop(ci)
                if rj == len(routes):
                    trial.append([customer])
                else:
                    trial[rj].insert(cj-int(ri == rj and cj > ci), customer)
                yield [row for row in trial if row], 1
    elif name == 'swap':
        for i in range(len(order)):
            ri, ci = positions[order[i]]
            for j in range(i+1, len(order)):
                rj, cj = positions[order[j]]
                trial = [list(row) for row in routes]
                trial[ri][ci], trial[rj][cj] = trial[rj][cj], trial[ri][ci]
                yield trial, 2
    elif name == '2opt':
        for ri in rng.permutation(len(routes)):
            row = routes[ri]
            endpoints = [(i, j) for i in range(len(row)) for j in range(i+1, len(row))]
            for index in rng.permutation(len(endpoints)):
                i, j = endpoints[index]
                trial = [list(route) for route in routes]
                trial[ri][i:j+1] = reversed(trial[ri][i:j+1])
                yield trial, j-i+1
    elif name == '2opt_star':
        route_order = rng.permutation(len(routes))
        for a in range(len(route_order)):
            ri = route_order[a]
            for b in range(a+1, len(route_order)):
                rj = route_order[b]
                cuts = [(i, j) for i in range(len(routes[ri])+1) for j in range(len(routes[rj])+1)]
                for index in rng.permutation(len(cuts)):
                    i, j = cuts[index]
                    if (i == 0 and j == 0) or (i == len(routes[ri]) and j == len(routes[rj])):
                        continue
                    trial = [list(row) for row in routes]
                    trial[ri] = routes[ri][:i]+routes[rj][j:]
                    trial[rj] = routes[rj][:j]+routes[ri][i:]
                    yield [row for row in trial if row], max(1, len(routes[ri])-i+len(routes[rj])-j)
    else:
        raise ValueError(name)
