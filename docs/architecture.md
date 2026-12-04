# Final model architecture

All models preserve the standard YOLO11n backbone, neck, detection head, and detection loss.
Model 1 has no enhancement. Model 2 adds learned preprocessing. Final Model 3 adds optional,
image-conditioned correction while retaining YOLO11n.

## Controller and parameter head

A 256×256 copy of the prepared RGB image enters five 3×3 stride-2 convolutions with channel
sizes 3→16→32→32→32→32 and LeakyReLU(0.1). The 32×8×8 output is flattened to 2,048 features,
then mapped to 64 hidden units. The 64→14 parameter head predicts three white-balance gains,
one gamma value, eight tone slopes, one contrast strength, and one sharpening strength.
Controls are bounded and initialized to neutral settings; exact transforms are in
[`adaptive_yolo.py`](../models/adaptive_yolo.py).

## Model 3 gates and normalization

A second 64→6 linear head produces five filter logits and one global logit. Sigmoid gates
are independent scalars shared across every pixel and RGB channel of an image. They are not
class-specific masks, do not sum to one, and do not skip computation.

For the fixed sequence white balance → gamma → tone → contrast → sharpening:

```text
z0 = original image x
ui = filter_i(z[i-1], theta_i)
z[i] = (1 - gate_i) * z[i-1] + gate_i * minmax(ui)
detector_input = (1 - alpha) * x + alpha * z[5]
```

Min–max normalization uses one shared range across C,H,W, separately per image. A range
≤1e-6 keeps the filtered values unchanged. Normalization happens before each local blend.
This differs from controller LayerNorm, which the final model does not have.

The parameter head chooses the filter transform; each gate chooses how much of the normalized
output to use. Even a neutral filter can be changed by min–max normalization, so neutral
parameters alone do not replace the explicit identity bypass. The global gate provides
an additional blend of the full pipeline with the original image.

Both heads start with zero weights/biases: parameters are neutral and gates equal 0.5.
Normalization means this is not guaranteed to be an identity pipeline at initialization.
Filters and blends use float32 arithmetic. Both heads, the controller, and YOLO11n train
jointly from detection loss, without manual gate labels or target corrected images.

## Final experiment

The chosen checkpoint is **Model 3, lr0=0.0005, epoch 83**, selected by validation mAP50–95.
The run completed 100 epochs, with a native resume after epoch 93. It has no LayerNorm,
ASFF, spatial fusion, or wider detector. Learning rate is a training choice, not an
architectural change. Test comparisons do not isolate gating from that choice.

Our contributions are the project-specific filter/controller implementation, YOLO11n
integration, gating and normalization, data preparation, monitoring, and evaluation.
YOLO and the underlying image-adaptive/gated processing ideas are credited in the report.
