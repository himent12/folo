// Mock scenarios (`?scenario=`) and the capabilities reported in each.

import type { Capabilities } from '../types';
import { GPU_NAME } from './runs';

export type Scenario =
  | 'normal'
  | 'empty'
  | 'error'
  | 'loading'
  | 'oom'
  | 'gpu-unplugged'
  | 'short-run'
  | 'tensor-cores-off'
  | 'no-tensor-cores'
  | 'finishing'
  | 'train-split'
  | 'no-throughput'
  | 'amp-refused'
  | 'stale'
  | 'stale-lists'
  | 'no-wasm'
  | 'no-labeling'
  | 'all-agents'
  | 'no-bench'
  | 'bench-agent-fails'
  | 'bench-loop-gen0'
  | 'bench-failed-only'
  | 'cloud-none'
  | 'cloud-off'
  | 'cloud-trouble'
  | 'cloud-training'
  | 'cloud-upload';

/** The `stale` scenario: how long the server answers before it stops. */
export const STALE_AFTER = 3000;

const TC_NOT_REQUESTED = 'off (not requested: FOLO_GPU_TENSOR_CORES=1 or --tensor-cores)';

/** `/api/system`'s `capabilities` matching folo-server's mock wording (`MockTensorCores`). */
export function capabilities(scenario: Scenario): Capabilities {
  const status =
    scenario === 'tensor-cores-off'
      ? TC_NOT_REQUESTED
      : scenario === 'no-tensor-cores'
        ? `off: ${GPU_NAME} (Dx12) has no cooperative matrices in wgpu`
        : null;
  return {
    device: 'gpu:0',
    shader_f16: true,
    tensor_cores: { available: scenario !== 'no-tensor-cores', enabled: status === null, reason: status },
    amp:
      status === null
        ? { available: true, reason: null }
        : {
            available: false,
            reason:
              `mixed-precision training (amp) needs a GPU with tensor cores (f16 cooperative matrices): gpu:0 has tensor cores ${status}; ` +
              'train without amp (f32), or on such a GPU (`folo train --amp` asks for them; start `folo serve` or `folo mcp` with `--tensor-cores`)',
          },
  };
}
