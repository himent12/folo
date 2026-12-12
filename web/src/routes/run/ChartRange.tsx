/** Toggle the live epoch axis between the measured range and the full training schedule. */
import Segmented from '$lib/ui/Segmented';
import type { RunModel } from './runModel';

export default function ChartRange(props: { model: RunModel }) {
  return (
    <Segmented
      size="sm" label="Chart range" bind:value={props.model.horizon}
      options={[{ value: 'observed', label: 'So far' }, { value: 'full', label: `All ${props.model.run().epochs}` }]}
    />
  );
}
