import type { Meta, SliceAnalysis } from '../api/types';
import { evidenceFixture } from '../mock/fixtures';

export { evidenceFixture };

export const meta: Meta = {
  app_version: '3.0.0',
  research_use_only: true,
  models: [
    { model_id: 'neurovision-dualhead-v2', task: '2d_slice', status: 'active', sha256: 'abc' },
    { model_id: 'sulcus-glioma-3d-v1', task: '3d_glioma_pipeline', status: 'not_trained', sha256: null },
  ],
  withdrawn: [],
  attending_sign_in_enabled: true,
};

const PX = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

export function sliceResult(accepted: boolean): SliceAnalysis {
  return {
    prediction: {
      label: 'Glioma',
      probabilities: { Meningioma: accepted ? 0.02 : 0.4, Glioma: accepted ? 0.95 : 0.5, Pituitary: accepted ? 0.03 : 0.1 },
      conformal_set: accepted ? ['Glioma'] : ['Meningioma', 'Glioma'],
      coverage_target: 0.95,
    },
    decision: {
      accepted,
      reasons: accepted ? [] : ['conformal set has 2 classes', 'out of distribution'],
      ood: { method: 'mahalanobis', score: accepted ? 74 : 2140, threshold: 118, is_ood: !accepted, energy: accepted ? -9.1 : -0.5 },
    },
    measurements: {
      pixel_spacing_mm: 0.8,
      spacing_from_dicom: false,
      area_mm2: 410.2,
      rano: { major_mm: 15.8, minor_mm: 13, product_cm2: 2.05, major_line: [[10, 10], [40, 40]], minor_line: [[20, 30], [30, 20]] },
    },
    images: { size: [128, 128], slice_png: PX, mask_png: PX, cam_png: PX },
    model: { model_id: 'neurovision-dualhead-v2', sha256: '728e97161aabc3b49d9a571d85cf5b47e17a157557e25b67f5a0ad40b29e94bd' },
  };
}
