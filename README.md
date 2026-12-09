# CA-KD: Class-Aware Knowledge Distillation for Real-Time Skeleton Action Recognition on CCTV

PyTorch implementation of **"From Multi-Stream to Single-Stream: Real-Time Skeleton Action
Recognition on CCTV via Class-Aware Knowledge Distillation"** (K. Khudaybergenov, *Information*, MDPI).

The five-stream LFHAR teacher (GLF, JDLF, ADLF, LALF and FDLF branches with a class-wise
ensemble) is distilled into a **single-stream GCN student** that runs in real time behind a
YOLO-Pose + ByteTrack front end.

```
                 training only                                   deployment
 x ─► [ LFHAR teacher, frozen ] ─► z_s, w_{s,c}, h^T                x ─► [ student ] ─► action
 x ─► [ student ] ─► ẑ, h^S ─► ψ ─► L = CE + λ1·L_KD + λ2·L_F
```

## Method in code

| Paper | Code |
|---|---|
| α<sub>s,c</sub> = softmax<sub>s</sub>(w<sub>s,c</sub>) (Eq. 1) | `ClassWiseFusion.alpha()` in [cakd/models/teacher.py](cakd/models/teacher.py) |
| β<sub>s</sub>(x,y), q<sup>τ</sup>(x,y) (Eq. 2) | `cakd_target()` in [cakd/losses.py](cakd/losses.py) |
| ω<sub>c</sub> = 1 + η Δ<sub>c</sub> / max Δ (Eq. 3) | `class_weights()` and [scripts/compute_omega.py](scripts/compute_omega.py) |
| L<sub>KD</sub>, L<sub>F</sub>, total loss (Eqs. 4–5) | `DistillationLoss` in [cakd/losses.py](cakd/losses.py) |
| Algorithm 1 | `train_student_epoch()` in [cakd/engine.py](cakd/engine.py) |
| Teacher: 5 GCN branches + class-wise 1D-conv fusion | `LFHARTeacher` in [cakd/models/teacher.py](cakd/models/teacher.py) |
| Student: one LFHAR-type GCN branch + softmax head | `Student` in [cakd/models/student.py](cakd/models/student.py) |
| GLF / JDLF / ADLF / LALF / FDLF descriptors | `FeatureBank` in [cakd/features.py](cakd/features.py) |
| Baselines: no KD, vanilla KD, DKD, multi-teacher averaging, FitNets | `kd.mode = none / vanilla / dkd / avg / fitnet` |
| Robustness: keypoint noise, joint occlusion, frame drop | [cakd/robustness.py](cakd/robustness.py) |
| NTU → HARUZ (25 Kinect joints → 13 shared COCO joints) | `ntu_to_coco17()` in [cakd/data.py](cakd/data.py) |
| Real-time pipeline: per-ID FIFO, T = 64, stride 8 | [cakd/pipeline.py](cakd/pipeline.py), [scripts/realtime.py](scripts/realtime.py) |
| PyTorch → ONNX (opset 17) → TensorRT FP16 / INT8 | [scripts/export_onnx.py](scripts/export_onnx.py), [scripts/build_trt.py](scripts/build_trt.py) |

Special cases of the CA-KD target, which are checked in the tests:
- S = 1 gives vanilla KD.
- β = 1/S gives multi-teacher averaging.
- γ = 0 gives the fixed class-wise prior α<sub>s,y</sub>.

## Installation

```bash
pip install -r requirements.txt          # or: pip install -e .
```

The code is plain PyTorch. DGL is not required: the multi-relation graph convolution of each
branch (Eq. 10 of HILF-GT) is written with `matmul`, so it exports to ONNX and TensorRT.
TensorRT (`tensorrt` 10.x) is needed only for `scripts/build_trt.py`.

## Data

**HARUZ** has frame-level CSV rows: `video_id, frame_id, subject_id`, 17 COCO keypoints and a `label`.
- Keypoints can be given as wide columns (`x0,y0,c0,…,x16,y16,c16`) or as one `keypoints` column with 51 numbers.
- The CC and CI protocols also need the `camera_id` and `institution_id` columns.
- The 10 classes are: Walking, Standing, Sitting, Reading, Writing (normal) and Running, Falling, Fighting, Pushing, Throwing (dangerous).

```bash
python scripts/prepare_data.py haruz --csv "data/haruz/*.csv" --out data/haruz.npz
```

**NTU RGB+D 60/120** uses the raw `.skeleton` files. Coordinates are the 2D colour-image projections.

```bash
python scripts/prepare_data.py ntu --dir <nturgbd_skeletons> --missing <missing_list.txt> --out data/ntu60.npz
python scripts/prepare_data.py ntu --dir <nturgbd_skeletons> --to-coco --max-person 1 --out data/ntu60_coco.npz
```

**Descriptor selection** is done once per dataset on the training split. It picks the P = 32 joint pairs and U = 14 limb angles with the largest frame-to-frame variation:

```bash
python scripts/select_descriptors.py -c configs/haruz_cc.yaml --out data/descriptors_haruz.json
```

## Training (Algorithm 1)

Set the held-out camera or institution IDs in `configs/haruz_cc.yaml` / `configs/haruz_ci.yaml` first.
Any config value can be overridden with `--set key=value`.

```bash
# 0) teacher (skip if you convert an existing LFHAR checkpoint, see below)
python scripts/train_teacher.py -c configs/haruz_cc.yaml --set out_dir=runs/teacher_cc
# 1) student without KD
python scripts/train_student.py -c configs/haruz_cc.yaml --set kd.mode=none out_dir=runs/nokd_cc
# 2) class weights omega_c on validation data
python scripts/compute_omega.py -c configs/haruz_cc.yaml --teacher runs/teacher_cc/best.pt \
       --student runs/nokd_cc/best.pt --out runs/omega_cc.json
# 3) CA-KD student (tau=4, gamma=1, eta=1, lambda1=1, lambda2=0.5)
python scripts/train_student.py -c configs/haruz_cc.yaml --set kd.mode=cakd out_dir=runs/cakd_cc
# baselines: kd.mode=vanilla | dkd | avg | fitnet;  student inputs: model.student_input=fdlf | jm | fdlf_m
# ablations: kd.gamma=0, kd.use_omega=false, kd.lambda2=0, kd.tau=2 ...
```

Optimisation settings:
- SGD with Nesterov momentum 0.9 and weight decay 1e-4.
- Learning rate 0.1 with cosine decay, 120 epochs, T = 64.
- Augmentation: rotation ±15°, scaling 0.9–1.1, Gaussian jitter σ² = 0.01, temporal crop-and-resample.
- The frozen teacher sees the same augmented sequence as the student.
- Run with `seed=0,1,2` to get the three seeds.

**Using an existing LFHAR teacher.** Map its weights onto this layout:
- Each branch goes to `branches.<glf|jdlf|adlf|lalf|fdlf>.*`.
- The class-wise fusion goes to `fusion.conv.weight` with shape `(C, 1, S)`, where `weight[c, 0, s] = w_{s,c}`.

Then save the result with `cakd.utils.save_checkpoint(..., kind="teacher")`. CA-KD needs only the stream logits z<sub>s</sub>, the fusion weights w<sub>s,c</sub> and the embedding h<sup>T</sup>. Any teacher that provides these three can be used.

## Evaluation

```bash
python scripts/evaluate.py -c configs/haruz_cc.yaml --ckpt runs/cakd_cc/best.pt \
       --compare runs/nokd_cc/best.pt --robustness --out runs/cakd_cc/eval.json
```

This reports:
- Accuracy, macro-F1 and per-class F1.
- McNemar's test against the `--compare` model.
- The robustness suite:
  - noise σ ∈ {0.02, 0.05} of the box diagonal;
  - occlusion of 20 % or 30 % of the joints;
  - frame drop of 30 % or 50 %.

**NTU → HARUZ transfer and few-shot fine-tuning.** Train on `configs/ntu2haruz.yaml`, then fine-tune on HARUZ:

```bash
python scripts/train_student.py -c configs/haruz_cc.yaml \
       --set data.few_shot=10 train.init=runs/ntu2haruz/best.pt kd.mode=none
```

## Deployment

```bash
python scripts/export_onnx.py --ckpt runs/cakd_cc/best.pt --out export/student.onnx
python scripts/build_trt.py --onnx export/student.onnx --precision fp16 --out export/student_fp16.engine
python scripts/build_trt.py --onnx export/student.onnx --precision int8 --out export/student_int8.engine \
       -c configs/haruz_cc.yaml --calib-n 500
python scripts/realtime.py --source rtsp://<camera> --pose yolov8m-pose.pt --har export/student.onnx --show
```

The exported model:
- takes normalised keypoints `(B, 1, 64, 17, 3)`, using `cakd.features.normalize_skeleton`;
- returns class probabilities;
- includes the descriptor computation (FDLF) inside the ONNX graph.

`scripts/benchmark.py` reports parameters, GFLOPs and throughput.

## Tests

```bash
python -m pytest tests -q
```

The tests run on random and synthetic tensors only. They cover:
- descriptor values;
- the CA-KD special cases;
- every KD mode, with backpropagation;
- the teacher's fusion formula;
- the robustness operators;
- McNemar's test;
- agreement between ONNX export and onnxruntime;
- the real-time buffer logic;
- one optimisation pass of the training loop.

## Implementation notes

- **Descriptors.** They follow Section 3.1 of HILF-GT (*Information* 2026, 17(8), 729). FDLF stacks JDLF, ADLF and LALF along the node axis; JDLF and ADLF are zero-padded to two channels.
- **FDLF relation graph.** It is block-diagonal:
  - pair–pair edges when two pairs share a joint;
  - skeleton bones between joints;
  - angle–angle edges when two angles share a bone.

  It also has cross edges: pair → its joints, and angle → its vertex.
- **Normalisation.** The origin is the middle of the spine (the mean of the shoulders and hips for COCO) in the first valid frame. Because the input is 2D CCTV keypoints in pixels, the sequence is also divided by the median torso length (`data.scale_norm`).
- **Multiple persons.** Each person is processed as a separate batch element and the embeddings are averaged (ST-GCN convention). HARUZ uses one tracked person per sequence.
- **Fused teacher embedding.** h<sup>T</sup> = Σ<sub>s</sub> ᾱ<sub>s</sub> h<sub>s</sub>, where ᾱ<sub>s</sub> is the class-averaged α<sub>s,c</sub>.
- **Teacher training.** The loss is cross-entropy on the fused logits plus per-stream cross-entropy (`teacher.aux_stream_loss`), so every z<sub>s</sub> remains a calibrated classifier.
- **Measured cost.** GFLOPs and throughput depend on T, the skeleton and the counting tool. Report the values measured with `scripts/benchmark.py` for the configuration you actually run.

## Citation

```bibtex
@article{khudaybergenov2026cakd,
  title   = {From Multi-Stream to Single-Stream: Real-Time Skeleton Action Recognition on CCTV
             via Class-Aware Knowledge Distillation},
  author  = {Khudaybergenov, Kabul},
  journal = {Information},
  year    = {2026},
  publisher = {MDPI}
}
```
