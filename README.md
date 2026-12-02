# Single-image 3D face reconstruction with DECA

Computer Vision · Riga Technical University

## Objective and method

I chose DECA to examine which facial proportions are visible in a photograph and how much depth a learned model can recover from one view. I supplied one frontal photograph and one near-profile photograph. Each fit used one image independently. The frontal fit does not use the profile photograph as an inference input; the profile is used afterwards as a visual reference.

The coarse encoder predicts identity shape, expression, head and jaw pose, camera and appearance parameters. FLAME converts shape, expression and pose into a coarse head. A second encoder describes local facial detail. The detail decoder combines this code with expression and jaw pose to predict a UV displacement field. DECA densifies the face surface and displaces points along its normals for the detailed OBJ. The screenshots use neutral shading so skin colour has less influence on the reading of shape.

[Official implementation](https://github.com/yfeng95/DECA/tree/a11554ae2a2b0f3998cf1fa94dd4db03babb34a2) · [Feng et al., SIGGRAPH 2021](https://arxiv.org/abs/2012.04012) · [Li et al., FLAME](https://flame.is.tue.mpg.de/)

## Photographs and preprocessing

The frontal view shows both eyes and cheeks, a closed mouth and the chin. In the profile image the nose points towards the left edge, and the nose–lip–chin outline is clear. Both photographs use a similar plain wall background. The camera height, focal length and exact rotation angle were not measured.

The photographs are supplied privately as separate ORTUS uploads. The runner checks each file against its SHA-256, applies its EXIF orientation, converts to RGB and creates lossless PNG working copies. When FAN detects one face with 68 finite landmarks, those points are saved on an RGB copy resized to a maximum side of 1024 pixels. Otherwise a documented manual square crop is used. The recorded points or the manual crop are passed to DECA for its 224 × 224 input. A full profile can put projected far-side features on top of near-side features.

| Input | Original filename | Preparation used for the exported mesh |
| --- | --- | --- |
| Frontal | frontal_new.webp | FAN 68 landmarks on a 768 x 1024 RGB copy, followed by the official DECA square crop (1.25) to 224 x 224 |
| Profile | profile_new.webp | FAN 68 landmarks on a 768 x 1024 RGB copy, followed by the official DECA square crop (1.25) to 224 x 224 |

Frontal: 1152 × 1536 pixels (WEBP); FAN returned 68 finite points for one face.

Profile: 1152 × 1536 pixels (WEBP); FAN returned 68 finite points for one face.

## Execution and reproducibility

Run host: Windows 11 (build 26300). Processor: Intel Core Ultra 7 255H. RAM: 31.4 GB. GPU: Intel Arc 140T GPU (16 GB), not used for inference. Python 3.10.11, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, NumPy 1.23.5. The runner uses CPU-only PyTorch for the two encoders, FLAME and the detail decoder, with a Numba-based CPU rasterizer. [Environment and package versions](evidence/environment.txt)

This run uses Windows 11 and CPU-only inference. To reproduce it on Windows, open PowerShell in the project root. Place the two original photographs in the folder named originals, using their original filenames shown above. The working directory for each command is the project root.

```powershell
.\setup_windows.ps1
.\.venv\Scripts\python.exe assets.py --flame "C:\path\to\FLAME2020.zip"
.\.venv\Scripts\python.exe assignment.py --host-label "Windows 11 CPU"
```

Replace the model path with your local FLAME 2020 ZIP or generic_model.pkl. Obtain it from the official FLAME portal after accepting the applicable terms. The Windows setup script clones the pinned DECA revision and installs dependencies into the existing isolated Python 3.10.11 environment. The asset script verifies the authors' pretrained checkpoint before installing it alongside the licensed FLAME model. Each run goes to a new directory under runs/. [FLAME downloads](https://flame.is.tue.mpg.de/download.php) · [Checkpoint source](https://github.com/yfeng95/DECA/blob/a11554ae2a2b0f3998cf1fa94dd4db03babb34a2/fetch_data.sh)

Upstream commit: a11554ae2a2b0f3998cf1fa94dd4db03babb34a2. Checkpoint SHA-256: e714ed293054cba5eea9c96bd3b6b57880074cd84b3fd00d606cbaf0bee7c5c2. The runner verifies every loaded parameter of the coarse encoder, detail encoder and detail decoder against the checkpoint. The separate albedo model is disabled.

The launcher calls the official demos/demo_reconstruct.py main function, with OBJ, keypoint and image export enabled and full-original-size rendering disabled. The repository checkout is unmodified. Our adapter loads tensors on the CPU, supplies the stored detector landmarks and implements triangle rasterization with a CPU depth buffer. The original model layers, pretrained tensors, FLAME decoding and OBJ writer are used. A small visualization adapter keeps a CPU preview from overwriting the normalized landmark coordinates. The per-input logs include the command and settings.

## Results

### Frontal photograph

- landmarks: mesh exported and re-opened. [Actual log](evidence/frontal_landmarks.log)

The coarse OBJ has 5,023 vertices and 9,976 triangles. The detailed OBJ has 59,315 vertices and 117,380 triangles. Both screenshots were captured from the same re-opened detailed OBJ. The viewer removes its estimated rigid head orientation, then rotates the camera relative to the face. Both fits use the same orthographic scale and lighting.

![Frontal photograph, front view of the detailed mesh](figures/frontal_input_front_view.png)

![Frontal photograph, side view of the detailed mesh](figures/frontal_input_side_view.png)

The median distance between DECA's projected points and the 68 image-detector points was 4.1 pixels in the 224-pixel crop. This tests 2D agreement. FAN also supplied the crop, and its far-side profile landmarks are estimates.

### Profile photograph

- landmarks: mesh exported and re-opened. [Actual log](evidence/profile_landmarks.log)

The coarse OBJ has 5,023 vertices and 9,976 triangles. The detailed OBJ has 59,315 vertices and 117,380 triangles. Both screenshots were captured from the same re-opened detailed OBJ. The viewer removes its estimated rigid head orientation, then rotates the camera relative to the face. Both fits use the same orthographic scale and lighting.

![Profile photograph, front view of the detailed mesh](figures/profile_input_front_view.png)

![Profile photograph, side view of the detailed mesh](figures/profile_input_side_view.png)

The median distance between DECA's projected points and the 68 image-detector points was 7.2 pixels in the 224-pixel crop. This tests 2D agreement. FAN also supplied the crop, and its far-side profile landmarks are estimates.

## Analysis and limitations

I compared horizontal facial proportions using distances between approximate image landmarks. Expressing each span as a percentage of the distance between the outside eye corners allows a visual comparison across image scales.

| Feature width / outer-eye distance | Frontal photo | Projected frontal fit |
| --- | ---: | ---: |
| Nose | 31.6% | 28.3% |
| Mouth | 49.2% | 53.5% |

The nose width ratio was closer to the photograph than the mouth ratio. Small differences can arise from landmark placement and the weak-perspective camera.

For the independent check I used the actual profile photograph that was withheld from the frontal fit. I oriented the mesh so its nose pointed in the same direction as the profile photograph, and aligned the upper nasal bridge and lower chin using a 2D similarity transform. The table gives forward displacement relative to the real photo as a percentage of bridge-to-chin distance. Positive values indicate more forward projection in the model. The real-photo points were approximately digitised on the visible contour from the supplied image previews and rescaled to the source dimensions; they are not calibrated ground truth. The mesh points are standard midline FLAME landmarks. Their correspondence with the photo annotations is approximate.

| Mesh input | Nose tip | Upper lip | Lower lip |
| --- | ---: | ---: | ---: |
| Frontal | -1.6% | +0.9% | +5.0% |
| Profile | -2.2% | +2.1% | +6.0% |

The nose tip from the frontal fit fell behind the observed profile contour by about 1.6% of the reference span. The chin was an alignment anchor, so this comparison cannot independently validate its position. The private download includes a side-by-side image using exactly that alignment.

For the nose tip, the absolute forward discrepancy for the profile fit was 2.2% of the anchor span. The change from the frontal fit was +0.6 percentage points. The profile fit used this photograph as its input, so it is an in-view comparison.

The frontal photograph shows cheek width and the jaw outline, but the depth of the cheeks, the forward projection of the nose and the underside of the chin are weakly constrained. The profile gives a clearer depth contour on one side while hiding the opposite eye, cheek and jaw. Facial hair and shadows can alter the apparent jaw boundary. The dense face surface does not represent the hairstyle. Camera perspective, a slight change in head pitch and manual point placement can all affect these comparisons.

A plausible rotation is evidence of a coherent rendered surface. Physical accuracy would require an independent calibrated reference, for example a structured-light scan registered to the model over the same visible face region. This assignment reports image proportions and normalized discrepancies only.

## Contributions and sources

I supplied the two photographs for this individual experiment. The reconstruction model, FLAME implementation and native demo are credited above. ChatGPT (Codex) helped prepare the environment, CPU rendering adapter, crop verification, approximate image annotations, labelled views and English report. The execution logs and measurements are generated from the actual run. [2D-FAN software](https://github.com/1adrianb/face-alignment)

## Submission

ORTUS receives the personal GitHub repository link, two original photographs and the labelled PNG views as individual files. If the profile failed, the folder contains the actual error capture. The private results folder also contains raw OBJ exports, crop previews and the same-side comparison. Provide lecturer access if the repository is private.
