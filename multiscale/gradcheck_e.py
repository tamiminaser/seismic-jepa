"""Float64 synthetic tests for the four prediction horizons and their adjoints.

Run from the repository root with python multiscale/gradcheck_e.py.
The transition has the deployment topology. The jump factors have only seven
rows so these checks require no fitted models or simulation data.
"""
import numpy as np

from paths_e import LEADS, LAGS, N, WIDTH, REGIONS, Transition
from dynamics import FACE, LINKS
from jumps import CHANNELS, RANK, Jumps, Projection, penalty
from train_e import simulate
from trajectory import inner

ANCHOR = 6
SPEED = -.71
AGREEMENT = .63
STRENGTH = .81


def check(name, result, expected):
    if not np.isfinite([result, expected]).all():
        raise ArithmeticError(name)
    relative = abs(result-expected)/max(abs(result), abs(expected), 1.e-12)
    print(f'{name:33s} analytic {result: .8g}, numerical {expected: .8g}, rel {relative:.2g}')
    np.testing.assert_allclose(result, expected, rtol=2.e-6, atol=2.e-10, err_msg=name)


def central(fn, eps=1.e-5):
    return (fn(eps)-fn(-eps))/(2*eps)


def synthetic(rng):
    enc = [rng.normal(size=(WIDTH, FACE if i < 6 else 24))/np.sqrt(WIDTH)
           for i in range(len(LINKS))]
    dim = 2*WIDTH + 6*FACE + sum(e.shape[1] for e in enc) + sum(w for t,w,s in LAGS)
    weights = [rng.normal(size=(dim, WIDTH))/np.sqrt(dim) for _ in REGIONS]
    net = Transition(enc, weights, LAGS)
    # Make the transform nonsymmetric, so omitting its transpose fails the test.
    transform = np.eye(CHANNELS)+rng.normal(size=(CHANNELS, CHANNELS))*.07
    dual = rng.normal(size=(7, N*CHANNELS))/np.sqrt(N*CHANNELS)
    targets = rng.normal(size=(len(LEADS), 7, N*CHANNELS))/np.sqrt(7)
    jumps = Jumps(transform, dual, targets)
    heads = [Projection(17+47*h) for h in LEADS]
    for head in heads:
        head.online = np.linalg.qr(head.online.astype(float))[0]
        # A distinct, fixed target detects accidental differentiation of both sides.
        head.teacher = head.online + .01*rng.normal(size=head.online.shape)
        head.g = np.zeros_like(head.online)
    seq = rng.normal(size=(ANCHOR+max(LEADS)+1, N, WIDTH))
    return net, jumps, heads, seq


def check_direct(rng, jumps, history):
    x = history[ANCHOR]
    y = jumps.predict(x)
    for i, h in enumerate(LEADS):
        direction = np.zeros_like(y)
        direction[i] = rng.normal(size=y[i].shape)
        check(f'Jump adjoint {80*h} ms',
              np.sum(x[:, :CHANNELS]*jumps.backward(direction)), np.sum(y*direction))


def check_agreement(rng, jumps, heads, history, truth):
    """Subtract the zero-agreement gradient to isolate both paths."""
    for projected in (False, True):
        active = heads if projected else None
        both = np.zeros_like(history)
        base = np.zeros_like(history)
        values = penalty(jumps, active, history, truth, ANCHOR, both, AGREEMENT, STRENGTH)
        disabled = penalty(jumps, active, history, truth, ANCHOR, base, 0., STRENGTH)
        np.testing.assert_array_equal(values[:2], disabled[:2])
        if disabled[2] != 0 or values[2] <= 0:
            raise AssertionError('Agreement switch did not isolate the penalty')
        grad = both-base
        support = [ANCHOR] + [ANCHOR+h for h in LEADS]
        np.testing.assert_array_equal(grad[[i for i in range(len(history)) if i not in support]], 0.)
        np.testing.assert_array_equal(grad[:, :, CHANNELS:], 0.)
        for i in support:
            # Perturb only one input to the consistency term at a time.
            delta = rng.normal(size=history[i].shape)
            def objective(step):
                hs = list(history)
                hs[i] = hs[i]+step*delta
                return penalty(jumps, active, hs, truth, ANCHOR, np.zeros_like(history),
                               AGREEMENT, STRENGTH)[2]
            label = 'projected' if projected else 'plain'
            lead = 'anchor' if i == ANCHOR else f'{80*(i-ANCHOR)} ms'
            check(f'Agreement {label} {lead}', np.sum(grad[i]*delta), central(objective))


def check_rollout(rng, net, jumps, heads, seq, history):
    teachers = [h.teacher.copy() for h in heads]
    for head in heads:
        head.g.fill(0.)
    gs = [np.zeros_like(w) for w in net.weights]
    values = simulate(net, seq, SPEED, ANCHOR, gs, jumps, heads, AGREEMENT, STRENGTH)
    if not (values > 0).all():
        raise AssertionError('Expected state, recursive, direct and agreement losses')
    dheads = [h.g.copy() for h in heads]
    dw = [rng.normal(size=w.shape)/np.sqrt(w.shape[0]) for w in net.weights]

    def objective(step):
        perturbed = Transition(net.encoders,
                               [w+step*d for w,d in zip(net.weights,dw)], LAGS)
        return simulate(perturbed, seq, SPEED, ANCHOR, None, jumps, heads,
                        AGREEMENT, STRENGTH).sum()

    check('Ten-step transition, all losses', inner(gs, dw), central(objective))
    # The predictions are independent of the training-only projections. Reuse
    # their forward trajectory for the four separate projection differences.
    for j, head in enumerate(heads):
        online = head.online.copy()
        direction = rng.normal(size=online.shape)/np.sqrt(CHANNELS)

        def projected(step):
            head.online = online+step*direction
            return penalty(jumps, heads, history, seq, ANCHOR, np.zeros_like(history),
                           AGREEMENT, STRENGTH).sum()

        check(f'Projection {80*LEADS[j]} ms', np.sum(direction*dheads[j]), central(projected))
        np.testing.assert_array_equal(head.teacher, teachers[j])
        for moving in (False, True):
            head.online = online.copy()
            head.teacher = teachers[j].copy()
            head.g = dheads[j].copy()
            head.moving = moving
            head.update()
            np.testing.assert_allclose(head.online.T@head.online, np.eye(RANK), atol=2.e-12)
            expected = .8*teachers[j]+.2*head.online if moving else teachers[j]
            np.testing.assert_allclose(head.teacher, expected, rtol=0., atol=1.e-14)
            np.testing.assert_array_equal(head.g, 0.)
        head.online = online
        head.teacher = teachers[j].copy()
    print('Verified stop-gradient, orthonormal projections and frozen and moving teachers.')


def main():
    rng = np.random.default_rng(2873)
    net, jumps, heads, seq = synthetic(rng)
    hs = list(seq[:net.depth+1])
    while len(hs) < len(seq):
        hs.append(net.step(hs, SPEED))
    history = np.stack(hs)
    check_direct(rng, jumps, history)
    check_agreement(rng, jumps, heads, history, seq)
    check_rollout(rng, net, jumps, heads, seq, history)


if __name__ == '__main__':
    main()
