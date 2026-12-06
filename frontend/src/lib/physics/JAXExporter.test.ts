import { describe, it, expect } from 'vitest';
import { generateJAX, gradeMask, initializerExpr, type JAXNetworkLayer } from './JAXExporter';

const allGrades = { scalar: true, vector: true, bivector: true, trivector: true };
const scalarOnly = { scalar: true, vector: false, bivector: false, trivector: false };

describe('JAXExporter', () => {
  it('reflects configured input, hidden, LTC, and output widths without collapsing', () => {
    const layers: JAXNetworkLayer[] = [
      { type: 'input', nodes: 3, grades: allGrades, tau: 1.0, activation: 'identity' },
      { type: 'clifford_hidden', nodes: 8, grades: allGrades, tau: 1.0, activation: 'geometric_sigmoid' },
      { type: 'ltc_recurrent', nodes: 4, grades: allGrades, tau: 1.2, activation: 'geometric_sigmoid' },
      { type: 'output', nodes: 4, grades: allGrades, tau: 1.0, activation: 'identity' },
    ];

    const code = generateJAX(layers);
    expect(code).toContain('if h.shape[1] != 3:');
    expect(code).toContain('self.param("w1", nn.initializers.glorot_normal(), (3, 8, 8))');
    expect(code).toContain('self.param("ltc_w2", nn.initializers.glorot_normal(), (8, 4, 8))');
    expect(code).toContain('self.param("w3", nn.initializers.glorot_normal(), (4, 4, 8))');
    expect(code).toContain('Returns: (output_mv [batch, 4, 8], next_hidden tuple)');
    expect(code).toContain('return h, tuple(next_hidden)');
    expect(code).not.toContain('jnp.mean(h, axis=1)');
    expect(code).not.toContain('jnp.broadcast_to');
  });

  it('applies per-layer grade masks so scalar-only differs from full grades', () => {
    expect(gradeMask(scalarOnly)).toEqual([1, 0, 0, 0, 0, 0, 0, 0]);
    expect(gradeMask(allGrades)).toEqual([1, 1, 1, 1, 1, 1, 1, 1]);

    const codeScalar = generateJAX([
      { type: 'input', nodes: 1, grades: scalarOnly, tau: 1.0, activation: 'identity' },
      { type: 'output', nodes: 1, grades: scalarOnly, tau: 1.0, activation: 'identity' },
    ]);
    const codeFull = generateJAX([
      { type: 'input', nodes: 1, grades: allGrades, tau: 1.0, activation: 'identity' },
      { type: 'output', nodes: 1, grades: allGrades, tau: 1.0, activation: 'identity' },
    ]);

    expect(codeScalar).toContain('mask_0 = jnp.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=h.dtype)');
    expect(codeFull).toContain('mask_0 = jnp.array([1, 1, 1, 1, 1, 1, 1, 1], dtype=h.dtype)');
  });

  it('honors configured layer activation (identity vs geometric_sigmoid) and zero-LTC safety', () => {
    const layers: JAXNetworkLayer[] = [
      { type: 'input', nodes: 1, grades: allGrades, tau: 1.0, activation: 'identity' },
      { type: 'clifford_hidden', nodes: 6, grades: allGrades, tau: 1.0, activation: 'identity' },
      { type: 'output', nodes: 2, grades: allGrades, tau: 1.0, activation: 'tanh' },
    ];

    const code = generateJAX(layers);
    expect(code).toContain('if name in ("swish", "silu"):');
    expect(code).toContain('apply_activation(clifford_linear(h, w1, b1), "identity")');
    expect(code).toContain('apply_activation(clifford_linear(h, w2, b2), "tanh")');
    expect(code).toContain('return h, tuple(next_hidden)');
    expect(code).not.toContain('hidden_new[:, -1]');
  });

  it('aligns 2D targets with 3D predictions in train_step to prevent cross-batch broadcasting', () => {
    const code = generateJAX([
      { type: 'input', nodes: 1, grades: allGrades, tau: 1.0, activation: 'identity' },
      { type: 'output', nodes: 1, grades: allGrades, tau: 1.0, activation: 'identity' },
    ]);

    expect(code).toContain('target = batch["target"]');
    expect(code).toContain('if target.ndim == 2:');
    expect(code).toContain('target = target[:, None, :]');
    expect(code).toContain('if pred.shape != target.shape:');
    expect(code).toContain('raise ValueError(f"Expected target shape {pred.shape}, got {target.shape}")');
    expect(code).toContain('equiv_error = jnp.mean((pred_norm - target_norm) ** 2)');
    expect(code).toContain('HAS_DROPOUT = False');
  });

  it('honors per-layer initialization, geometric layer normalization, and dropout settings', () => {
    expect(initializerExpr('glorot_uniform')).toBe('nn.initializers.glorot_uniform()');
    expect(initializerExpr('he_normal')).toBe('nn.initializers.he_normal()');
    expect(initializerExpr('dirac')).toBe('dirac_init');

    const baseLayers: JAXNetworkLayer[] = [
      { type: 'input', nodes: 2, grades: allGrades, tau: 1.0, activation: 'identity', initialization: 'glorot_uniform', normalization: false, dropout: 0 },
      { type: 'clifford_hidden', nodes: 4, grades: allGrades, tau: 1.0, activation: 'geometric_relu', initialization: 'glorot_uniform', normalization: false, dropout: 0 },
      { type: 'ltc_recurrent', nodes: 4, grades: allGrades, tau: 1.0, activation: 'geometric_sigmoid', initialization: 'he_normal', normalization: false, dropout: 0 },
      { type: 'output', nodes: 2, grades: allGrades, tau: 1.0, activation: 'identity', initialization: 'dirac', normalization: false, dropout: 0 },
    ];

    const regLayers: JAXNetworkLayer[] = baseLayers.map((l, idx) =>
      idx === 1 ? { ...l, initialization: 'he_normal', normalization: true, dropout: 0.25 } : l
    );

    const baseCode = generateJAX(baseLayers);
    const regCode = generateJAX(regLayers);

    expect(baseCode).toContain('self.param("w1", nn.initializers.glorot_uniform(), (2, 4, 8))');
    expect(baseCode).toContain('self.param("ltc_w2", nn.initializers.he_normal(), (4, 4, 8))');
    expect(baseCode).toContain('self.param("w3", dirac_init, (4, 2, 8))');
    expect(baseCode).not.toContain('h = geometric_layer_norm(h)');
    expect(baseCode).not.toContain('nn.Dropout(');

    expect(regCode).not.toBe(baseCode);
    expect(regCode).toContain('self.param("w1", nn.initializers.he_normal(), (2, 4, 8))');
    expect(regCode).toContain('h = geometric_layer_norm(h) * mask_1');
    expect(regCode).toContain('h = nn.Dropout(rate=0.25)(h, deterministic=deterministic)');
  });
});
