import { describe, it, expect } from 'vitest';
import { generateJAX, type JAXNetworkLayer } from './JAXExporter';

const baseGrades = { scalar: true, vector: true, bivector: true, trivector: false };

describe('JAXExporter', () => {
  it('reflects configured node widths and non-LTC layers in generated parameter shapes', () => {
    const makeLayers = (hiddenNodes: number, ltcNodes: number): JAXNetworkLayer[] => [
      { type: 'input', nodes: 1, grades: baseGrades, tau: 1.0, activation: 'identity' },
      { type: 'clifford_hidden', nodes: hiddenNodes, grades: baseGrades, tau: 1.0, activation: 'geometric_sigmoid' },
      { type: 'ltc_recurrent', nodes: ltcNodes, grades: baseGrades, tau: 1.2, activation: 'geometric_sigmoid' },
      { type: 'output', nodes: 1, grades: baseGrades, tau: 1.0, activation: 'identity' },
    ];

    const codeSmall = generateJAX(makeLayers(1, 1));
    const codeLarge = generateJAX(makeLayers(8, 4));

    expect(codeSmall).toContain('self.param("w1", nn.initializers.glorot_normal(), (1, 1, 8))');
    expect(codeSmall).toContain('self.param("ltc_w2", nn.initializers.glorot_normal(), (1, 1, 8))');

    expect(codeLarge).toContain('self.param("w1", nn.initializers.glorot_normal(), (1, 8, 8))');
    expect(codeLarge).toContain('self.param("ltc_w2", nn.initializers.glorot_normal(), (1, 4, 8))');
    expect(codeLarge).toContain('liquid_tau = 1.0 / (1.0 / self.ltc_tau2 + f_norm)');
    expect(codeLarge).not.toContain('jnp.ndarray = nn.initializers');
  });

  it('handles architectures with no LTC layer without indexing an empty hidden state', () => {
    const layersNoLTC: JAXNetworkLayer[] = [
      { type: 'input', nodes: 1, grades: baseGrades, tau: 1.0, activation: 'identity' },
      { type: 'clifford_hidden', nodes: 6, grades: baseGrades, tau: 1.0, activation: 'geometric_sigmoid' },
      { type: 'output', nodes: 1, grades: baseGrades, tau: 1.0, activation: 'identity' },
    ];

    const code = generateJAX(layersNoLTC);
    expect(code).toContain('self.param("w1", nn.initializers.glorot_normal(), (1, 6, 8))');
    expect(code).toContain('self.param("w2", nn.initializers.glorot_normal(), (1, 1, 8))');
    expect(code).toContain('return jnp.mean(h, axis=1), tuple(next_hidden)');
    expect(code).not.toContain('hidden_new[:, -1]');
  });
});
