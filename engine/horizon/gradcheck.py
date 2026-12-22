"""Directional derivative checks using synthetic states. No shots or trained transitions."""
import numpy as np

from dynamics import (FACE, LAGS, LINKS, N, REGIONS, ROOT, WIDTH, Transition)
from trajectory import FutureHead, adjoint, inner, loss_gradient, metric, rollout


def check(name, analytic, estimate):
    rel = abs(analytic-estimate) / max(abs(analytic), abs(estimate), 1.e-12)
    print(f'{name:28s} analytic {analytic: .8g}, numerical {estimate: .8g}, rel {rel:.2g}')
    np.testing.assert_allclose(analytic, estimate, rtol=2.e-6, atol=2.e-10)


def central(function, eps=1.e-5):
    return (function(eps)-function(-eps))/(2*eps)


def main():
    rng = np.random.default_rng(1954)
    # Use float64 states, weights and gradients with the same 512-node topology
    # and four delayed taps. The offline basis retains deployment precision.
    enc = [rng.normal(size=(WIDTH, FACE if i < 6 else 24))/np.sqrt(WIDTH)
           for i in range(len(LINKS))]
    dim = WIDTH + sum(e.shape[1] for e in enc) + sum(w for _, w, _ in LAGS) + WIDTH + 6*FACE
    weights = [rng.normal(size=(dim, WIDTH))/np.sqrt(dim) for _ in REGIONS]
    net = Transition(enc, weights, LAGS)
    seq = rng.normal(size=(net.depth+1+7, N, WIDTH))
    r, beta = -.71, .3

    # Verify the local metric against differences of decoded displacement.
    b = np.load(ROOT/'exchange/results/basis.npy').astype(float)
    frames = (seq[0]@b.T).reshape(N, 4, -1)
    check('Kinetic proxy', np.sum((seq[0]@metric())*seq[0]),
          np.sum(np.diff(frames, axis=1)**2))
    h, y, direction = seq[:3]
    # Isolate just the energy term by subtracting the state-only objective.
    def energy(x):
        return loss_gradient(x, y, beta)[0] - loss_gradient(x, y, 0.)[0]
    grad = loss_gradient(.65*h, y, beta)[1] - loss_gradient(.65*h, y, 0.)[1]
    check('Energy derivative', np.sum(direction*grad), central(lambda s: energy(.65*h+s*direction)))

    history = seq[:net.depth+1]
    grad_history = np.zeros_like(history)
    probe = seq[-1]
    adjoint(net, probe, r, grad_history)
    for i in range(len(history)):
        tangent = np.zeros_like(history)
        tangent[i] = history[i]
        check(f'State adjoint lag {net.depth-i}', np.sum(grad_history*tangent),
              np.sum(probe*net.step(tangent, r)))

    head = FutureHead(17)
    for attr in ('map', 'online', 'teacher', 'g'):
        setattr(head, attr, getattr(head, attr).astype(float))
    teacher = head.teacher.copy()
    gradients = [np.zeros_like(w) for w in weights]
    rollout(net, seq, r, beta, gradients, head)
    online_grad = head.g.copy()
    dw = [rng.normal(size=w.shape)/np.sqrt(dim) for w in weights]

    def objective(step):
        perturbed = Transition(enc, [w+step*d for w, d in zip(weights,dw)], LAGS)
        return rollout(perturbed, seq, r, beta, head=head)

    check('Seven-step transition', inner(gradients, dw), central(objective))
    online = head.online.copy()
    delta = rng.normal(size=online.shape)/np.sqrt(WIDTH)

    def head_objective(step):
        head.online = online+step*delta
        return rollout(net, seq, r, beta, head=head)

    check('Online projection', np.sum(online_grad*delta), central(head_objective))
    np.testing.assert_array_equal(head.teacher, teacher)
    for moving in (False, True):
        head.online, head.teacher, head.g = online.copy(), teacher.copy(), online_grad.copy()
        head.moving = moving
        head.update()
        np.testing.assert_allclose(head.online.T@head.online, np.eye(online.shape[1]), atol=2.e-12)
        expected = .8*teacher+.2*head.online if moving else teacher
        np.testing.assert_allclose(head.teacher, expected, atol=1.e-14)
    print('Verified fixed targets during differentiation and both teacher update rules.')


if __name__ == '__main__':
    main()
