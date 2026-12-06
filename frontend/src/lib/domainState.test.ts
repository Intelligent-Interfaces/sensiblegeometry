import { describe, it, expect } from 'vitest';
import { domainState, getDomainMetricUnits } from './domainState.svelte';

describe('DomainState metric invalidation and units', () => {
  it('clears stale liveMetrics when switching from WIND_TURBINES to UMBRELLAS', () => {
    domainState.setActiveDomain('WIND_TURBINES');
    domainState.liveMetrics = {
      trackingError: 30.0,
      cumulativeDeviation: 892.3,
      responseTime: 0.0,
      parameterCount: 4,
    };

    expect(domainState.liveMetrics).not.toBeNull();
    domainState.setActiveDomain('UMBRELLAS');
    expect(domainState.activeDomain).toBe('UMBRELLAS');
    expect(domainState.liveMetrics).toBeNull();
  });

  it('returns domain-appropriate metric units for turbines, robotics, and drones', () => {
    expect(getDomainMetricUnits('WIND_TURBINES')).toEqual({ errorUnit: 'RPM', driftUnit: 'RPM·s' });
    expect(getDomainMetricUnits('ROBOTICS')).toEqual({ errorUnit: 'rad', driftUnit: 'rad·s' });
    expect(getDomainMetricUnits('DRONES')).toEqual({ errorUnit: 'm', driftUnit: 'm·s' });
    expect(getDomainMetricUnits('UMBRELLAS')).toEqual({ errorUnit: 'u', driftUnit: 'u·s' });
  });
});
