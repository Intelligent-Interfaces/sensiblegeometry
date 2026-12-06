/// <reference types="node" />
import { describe, it, expect } from 'vitest';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { generateJAX, type JAXNetworkLayer } from './JAXExporter';

const allGrades = { scalar: true, vector: true, bivector: true, trivector: true };
const scalarAndVector = { scalar: true, vector: true, bivector: false, trivector: false };

function resolvePythonBin(): string {
  if (process.env.PYTHON) return process.env.PYTHON;
  const repoVenvPython = resolve(process.cwd(), '../.venv/bin/python3');
  if (existsSync(repoVenvPython)) return repoVenvPython;
  return 'python3';
}

function runGeneratedJaxPython(generatedCode: string, harnessCode: string): string {
  const script = `${generatedCode}\n\n${harnessCode}\n`;
  return execFileSync(resolvePythonBin(), ['-'], {
    input: script,
    encoding: 'utf-8',
    timeout: 60_000,
  }).trim();
}

describe('JAXExporter runtime JAX/Flax validation', () => {
  it(
    'preserves raw Euler recurrent state on a zero-step call while applying norm and dropout downstream',
    () => {
      const code = generateJAX([
        {
          type: 'input',
          nodes: 2,
          grades: allGrades,
          tau: 1.0,
          activation: 'identity',
          initialization: 'glorot_uniform',
          normalization: false,
          dropout: 0,
        },
        {
          type: 'ltc_recurrent',
          nodes: 3,
          grades: scalarAndVector,
          tau: 1.2,
          activation: 'geometric_sigmoid',
          initialization: 'he_normal',
          normalization: true,
          dropout: 0.25,
        },
      ]);

      const out = runGeneratedJaxPython(
        code,
        `
key = jax.random.PRNGKey(0)
x = jax.random.normal(key, (2, 2, 8))
model = CliffordLTCNetwork()
params = model.init(key, x)

# Valid recurrent state respecting scalar+vector grade mask (indices 0..3 active, 4..7 zero)
raw = jax.random.normal(jax.random.PRNGKey(7), (2, 3, 8)) * 3.5
mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
prev_h = raw * mask

# Zero-step deterministic call
y_det, next_h_det = model.apply(params, x, (prev_h,), dt=0.0, deterministic=True)
assert len(next_h_det) == 1
assert jnp.allclose(next_h_det[0], prev_h, atol=1e-6), "Zero-step deterministic call must preserve raw state"
assert not jnp.allclose(y_det, prev_h, atol=1e-3), "Downstream output should reflect geometric layer norm"

# Zero-step stochastic call with dropout active
y_stoch, next_h_stoch = model.apply(
    params, x, (prev_h,), dt=0.0, deterministic=False, rngs={"dropout": jax.random.PRNGKey(11)}
)
assert jnp.allclose(next_h_stoch[0], prev_h, atol=1e-6), "Zero-step stochastic call must preserve raw state"
assert not jnp.allclose(y_stoch, y_det, atol=1e-5), "Downstream output should reflect active dropout"
print("ZERO_STEP_OK")
`
      );

      expect(out).toBe('ZERO_STEP_OK');
    },
    30_000
  );

  it(
    'yields zero loss and no parameter update at an exact fit (for both 3D and 2D targets)',
    () => {
      const code = generateJAX([
        {
          type: 'input',
          nodes: 1,
          grades: allGrades,
          tau: 1.0,
          activation: 'identity',
          initialization: 'glorot_uniform',
          normalization: false,
          dropout: 0,
        },
        {
          type: 'ltc_recurrent',
          nodes: 2,
          grades: allGrades,
          tau: 1.0,
          activation: 'geometric_sigmoid',
          initialization: 'glorot_uniform',
          normalization: false,
          dropout: 0,
        },
        {
          type: 'output',
          nodes: 1,
          grades: allGrades,
          tau: 1.0,
          activation: 'identity',
          initialization: 'dirac',
          normalization: false,
          dropout: 0,
        },
      ]);

      const out = runGeneratedJaxPython(
        code,
        `
key = jax.random.PRNGKey(42)
x = jax.random.normal(key, (2, 1, 8))
model = CliffordLTCNetwork()
params = model.init(key, x)
pred, _ = model.apply(params, x, (), 0.016)

for target in (pred, pred[:, 0, :]):
    batch = {"wind": x, "target": target, "dt": 0.016}
    loss = float(compute_loss(params, batch))
    assert loss < 1e-12, f"Expected zero loss at exact fit, got {loss}"
    updated = train_step(params, batch, lr=0.1)
    diffs = jax.tree_util.tree_map(lambda a, b: float(jnp.max(jnp.abs(a - b))), params, updated)
    max_diff = max(jax.tree_util.tree_leaves(diffs))
    assert max_diff < 1e-7, f"Expected no parameter update at exact fit, got max_diff={max_diff}"

print("EXACT_FIT_OK")
`
      );

      expect(out).toBe('EXACT_FIT_OK');
    },
    30_000
  );

  it(
    'requires an RNG during training when dropout is enabled while allowing deterministic eval without one',
    () => {
      const layers: JAXNetworkLayer[] = [
        {
          type: 'input',
          nodes: 2,
          grades: allGrades,
          tau: 1.0,
          activation: 'identity',
          initialization: 'glorot_uniform',
          normalization: false,
          dropout: 0,
        },
        {
          type: 'clifford_hidden',
          nodes: 4,
          grades: allGrades,
          tau: 1.0,
          activation: 'geometric_relu',
          initialization: 'he_normal',
          normalization: false,
          dropout: 0.4,
        },
        {
          type: 'output',
          nodes: 1,
          grades: allGrades,
          tau: 1.0,
          activation: 'identity',
          initialization: 'glorot_uniform',
          normalization: false,
          dropout: 0,
        },
      ];
      const code = generateJAX(layers);

      const out = runGeneratedJaxPython(
        code,
        `
key = jax.random.PRNGKey(3)
x = jax.random.normal(key, (4, 2, 8))
target = jax.random.normal(jax.random.PRNGKey(4), (4, 1, 8))
model = CliffordLTCNetwork()
params = model.init(key, x)

# Deterministic evaluation succeeds without an RNG
eval_a, _ = model.apply(params, x)
eval_b, _ = model.apply(params, x, deterministic=True)
assert jnp.allclose(eval_a, eval_b, atol=1e-7)

batch = {"wind": x, "target": target, "dt": 0.016}

# Training without an RNG must raise ValueError
try:
    train_step(params, batch, lr=0.05)
    raise AssertionError("Expected ValueError when training with dropout and rng=None")
except ValueError as err:
    assert "rng" in str(err).lower()

# Training with distinct fresh PRNG keys succeeds and produces distinct updates
updated_1 = train_step(params, batch, lr=0.05, rng=jax.random.PRNGKey(101))
updated_2 = train_step(params, batch, lr=0.05, rng=jax.random.PRNGKey(202))
diffs = jax.tree_util.tree_map(lambda a, b: float(jnp.max(jnp.abs(a - b))), updated_1, updated_2)
assert max(jax.tree_util.tree_leaves(diffs)) > 1e-6, "Distinct dropout keys should yield distinct updates"
print("DROPOUT_RNG_OK")
`
      );

      expect(out).toBe('DROPOUT_RNG_OK');
    },
    30_000
  );

  it(
    'rejects mismatched target shapes in train_step',
    () => {
      const code = generateJAX([
        {
          type: 'input',
          nodes: 2,
          grades: allGrades,
          tau: 1.0,
          activation: 'identity',
          initialization: 'glorot_uniform',
          normalization: false,
          dropout: 0,
        },
        {
          type: 'output',
          nodes: 2,
          grades: allGrades,
          tau: 1.0,
          activation: 'identity',
          initialization: 'glorot_uniform',
          normalization: false,
          dropout: 0,
        },
      ]);

      const out = runGeneratedJaxPython(
        code,
        `
key = jax.random.PRNGKey(9)
x = jax.random.normal(key, (2, 2, 8))
model = CliffordLTCNetwork()
params = model.init(key, x)

# 2D target expands to (2, 1, 8), which does not match model output (2, 2, 8)
bad_2d = jax.random.normal(jax.random.PRNGKey(10), (2, 8))
try:
    train_step(params, {"wind": x, "target": bad_2d, "dt": 0.016}, lr=0.01)
    raise AssertionError("Expected ValueError for 2D target on 2-node output")
except ValueError as err:
    assert "Expected target shape" in str(err)

# 3D target with wrong node count (2, 3, 8) vs (2, 2, 8)
bad_3d = jax.random.normal(jax.random.PRNGKey(11), (2, 3, 8))
try:
    train_step(params, {"wind": x, "target": bad_3d, "dt": 0.016}, lr=0.01)
    raise AssertionError("Expected ValueError for mismatched 3D target")
except ValueError as err:
    assert "Expected target shape" in str(err)

print("TARGET_GUARD_OK")
`
      );

      expect(out).toBe('TARGET_GUARD_OK');
    },
    30_000
  );
});
