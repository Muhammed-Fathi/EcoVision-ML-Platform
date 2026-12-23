# Experimental Grad-CAM (CP03)

`gradcam.explain(runtime, image, class_id)` implements the CP00 v1 interface for the shared CP01 `NeuralRuntime`. It uses `runtime.prepare` and `runtime.forward_tensor`, differentiates the **requested raw class logit** (not a probability or predicted-class substitute), and hooks `runtime.cam_target_layer`. For activations \(A^k\) and target-logit gradients, it computes \(\alpha_k = (1/Z)\sum_{i,j}\partial y^c/\partial A^k_{ij}\), then \(L^c = \operatorname{ReLU}(\sum_k \alpha_k A^k)\). The nonconstant map is normalized to [0, 1], bilinearly expanded to 224 × 224, and encoded as a labeled PNG overlay.

The output contains exactly `status`, `overlay_png`, `class_id`, `method`, and `reason`. A controlled failure returns `status="unavailable"`, a reason, and `overlay_png=None`; no default, interpolated placeholder, or fabricated heatmap is substituted. Reasons intentionally do not expose local paths or raw exception messages. The caller must serialize explanation/inference calls on a shared model: temporary module hooks are not safe for concurrent calls. The implementation removes its hook in `finally`, clears transient gradients while restoring any pre-existing parameter gradients, and restores every module's individual train/eval flag, and explicitly re-enables autograd even inside an outer inference-mode context.

## What it means—and does not mean

Grad-CAM is a coarse, class-conditioned visualization of how gradients of one chosen output score weight spatial feature maps at a selected convolutional layer. It can help inspect which regions are associated with that model output. Its spatial resolution and appearance depend on the selected layer, model, input transform and rendering; positive heat is not a calibrated probability or a complete account of model reasoning.

It does **not** establish that highlighted tissue caused a prediction, prove model faithfulness, identify a disease mechanism, or measure lesion extent. It is not a verified disease segmentation mask, a clinical/field diagnosis, or evidence that unhighlighted pixels were unused. Grad-CAM's channel-wise spatial gradient averaging can broaden or include locations not directly used by a convolutional model; saliency should not be validated only by visual appeal. PlantVillage backgrounds can carry label-correlated information, so a plausible-looking map does not rule out shortcut learning or dataset bias.

## Architecture target-layer contract

CP03 does not construct, train, select, or preprocess a model. It consumes only the layer explicitly supplied by CP01 as `runtime.cam_target_layer`, which must be the final suitable spatial feature module for the loaded architecture, participate in `runtime.forward_tensor`'s logit graph, and emit a differentiable `[N,C,H,W]` tensor with nontrivial spatial extent. CP01 should record the concrete module selection in the model metadata/artifact manifest:

- **Custom CNN:** its final convolutional spatial feature block before pooling/classification.
- **MobileNetV3-Small:** the final spatial feature block (the last convolution in `features[-1]` is a suitable torchvision 0.21 structure-level fixture target).
- **EfficientNet-B0:** the final spatial feature block (the last convolution in `features[-1]` is a suitable torchvision 0.21 structure-level fixture target).

Torchvision module paths above describe synthetic structural compatibility checks, not a promise that every future CP01 implementation has identical internals. The runtime's registered target is authoritative; no architecture-name branching or alternate preprocessing is performed here.

## Qualification status

Unit tests use seeded/deterministic, randomly initialized or hand-configured synthetic fixture networks. The checked-in example is explicitly marked **FIXTURE ONLY — NOT A TRAINED MODEL EXPLANATION**. No verified CP01 model weights, artifact manifest, or preprocessing metadata were available at implementation time. Therefore actual-model Grad-CAM qualification is **PENDING_INTEGRATION**. After CP01 supplies verified artifacts and target-layer metadata, integration must verify checkpoint/hash/class-map binding, target-layer graph reachability, exact runtime transform alignment, finite maps on representative inputs from authorized data, and end-to-end serialized service behavior. Random torchvision weights are never downloaded or presented as trained predictions.

## References

- Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,” IJCV (2019), [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).
- Adebayo et al., “Sanity Checks for Saliency Maps,” NeurIPS (2018), [arXiv:1810.03292](https://arxiv.org/abs/1810.03292).
- Draelos & Carin, “Use HiResCAM instead of Grad-CAM for faithful explanations of convolutional neural networks,” [arXiv:2011.08891](https://arxiv.org/abs/2011.08891).
- Noyan, “Uncovering bias in the PlantVillage dataset,” [arXiv:2206.04374](https://arxiv.org/abs/2206.04374).
