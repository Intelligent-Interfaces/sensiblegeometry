import { describe, it, expect } from 'vitest';
import { generateJAX, gradeMask, type JAXNetworkLayer } from './JAXExporter';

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
});
