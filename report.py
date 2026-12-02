"""Write the English project report from this run's files and measurements."""
from assets import WEIGHTS_SHA256


def format_error(message):
    return " ".join(message.replace(chr(96), "'").split())[:440]


def write_readme(path, revision, records, environment, outcomes, fr, side_errors):
    repo = "https://github.com/yfeng95/DECA"
    paragraphs = [
        "# Single-image 3D face reconstruction with DECA",
        "Computer Vision · Riga Technical University",
        "## Objective and method",
        "I chose DECA to examine which facial proportions are visible in a photograph and how much depth a learned model can recover from one view. I supplied one frontal photograph and one near-profile photograph. Each fit used one image independently. The frontal fit does not use the profile photograph as an inference input; the profile is used afterwards as a visual reference.",
        "The coarse encoder predicts identity shape, expression, head and jaw pose, camera and appearance parameters. FLAME converts shape, expression and pose into a coarse head. A second encoder describes local facial detail. The detail decoder combines this code with expression and jaw pose to predict a UV displacement field. DECA densifies the face surface and displaces points along its normals for the detailed OBJ. The screenshots use neutral shading so skin colour has less influence on the reading of shape.",
        f"[Official implementation]({repo}/tree/{revision}) · [Feng et al., SIGGRAPH 2021](https://arxiv.org/abs/2012.04012) · [Li et al., FLAME](https://flame.is.tue.mpg.de/)",
        "## Photographs and preprocessing",
        "The frontal view shows both eyes and cheeks, a closed mouth and the chin. In the profile image the nose points towards the left edge, and the nose–lip–chin outline is clear. Both photographs use a similar plain wall background. The camera height, focal length and exact rotation angle were not measured.",
        "The photographs are supplied privately as separate ORTUS uploads. The runner checks each file against its SHA-256, applies its EXIF orientation, converts to RGB and creates lossless PNG working copies. When FAN detects one face with 68 finite landmarks, those points are saved on an RGB copy resized to a maximum side of 1024 pixels. Otherwise a documented manual square crop is used. The recorded points or the manual crop are passed to DECA for its 224 × 224 input. A full profile can put projected far-side features on top of near-side features.",
        "| Input | Original filename | Preparation used for the exported mesh |\n| --- | --- | --- |"
    ]
    for role, result in outcomes.items():
        paragraphs[-1] += f"\n| {role.capitalize()} | {records[role]['file']} | {result['method']} |"
    for role, record in records.items():
        paragraphs.append(f"{role.capitalize()}: {record['size'][0]} × {record['size'][1]} pixels ({record.get('format', 'image')}); {record.get('detection', 'stored landmarks')}.")
    paragraphs.extend([
        "## Execution and reproducibility",
        f"Run host: {environment['host']}. Processor: {environment['cpu']}. Python {environment['python']}, PyTorch {environment['torch']}, torchvision {environment['torchvision']}, NumPy {environment['numpy']}. The runner uses CPU-only PyTorch for the two encoders, FLAME and the detail decoder, with a Numba-based CPU rasterizer. [Environment and package versions](evidence/environment.txt)",
        "This run uses Windows 11 and CPU-only inference. To reproduce it on Windows, open PowerShell in the project root. Place the two original photographs in the folder named originals, using their original filenames shown above. The working directory for each command is the project root.",
        "§§§powershell\n.\\setup_windows.ps1\n.\\.venv\\Scripts\\python.exe assets.py --flame \"C:\\path\\to\\FLAME2020.zip\"\n.\\.venv\\Scripts\\python.exe assignment.py --host-label \"Windows 11 CPU\"\n§§§".replace("§", chr(96)),
        "Replace the model path with your local FLAME 2020 ZIP or generic_model.pkl. Obtain it from the official FLAME portal after accepting the applicable terms. The Windows setup script clones the pinned DECA revision and installs dependencies into the existing isolated Python 3.10.11 environment. The asset script verifies the authors' pretrained checkpoint before installing it alongside the licensed FLAME model. Each run goes to a new directory under runs/. [FLAME downloads](https://flame.is.tue.mpg.de/download.php) · [Checkpoint source](https://github.com/yfeng95/DECA/blob/" + revision + "/fetch_data.sh)",
        f"Upstream commit: {revision}. Checkpoint SHA-256: {WEIGHTS_SHA256}. The runner verifies every loaded parameter of the coarse encoder, detail encoder and detail decoder against the checkpoint. The separate albedo model is disabled.",
        "The launcher calls the official demos/demo_reconstruct.py main function, with OBJ, keypoint and image export enabled and full-original-size rendering disabled. The repository checkout is unmodified. Our adapter loads tensors on the CPU, supplies the stored detector landmarks and implements triangle rasterization with a CPU depth buffer. The original model layers, pretrained tensors, FLAME decoding and OBJ writer are used. A small visualization adapter keeps a CPU preview from overwriting the normalized landmark coordinates. The per-input logs include the command and settings.",
        "## Results"
    ])
    for role, result in outcomes.items():
        paragraphs.append("### " + role.capitalize() + " photograph")
        for attempt in result["attempts"]:
            line = f"- {attempt['name']}: {attempt['status']}. [Actual log](evidence/{attempt['log_name']})"
            if attempt.get("error"):
                line += " — " + format_error(attempt["error"])
            if paragraphs[-1].startswith("- "):
                paragraphs[-1] += "\n" + line
            else:
                paragraphs.append(line)
        if result["ok"]:
            c, cf, v, f = result["counts"]
            paragraphs.append(f"The coarse OBJ has {c:,} vertices and {cf:,} triangles. The detailed OBJ has {v:,} vertices and {f:,} triangles. Both screenshots were captured from the same re-opened detailed OBJ. The viewer removes its estimated rigid head orientation, then rotates the camera relative to the face. Both fits use the same orthographic scale and lighting.")
            for view in ("front", "side"):
                paragraphs.append(f"![{role.capitalize()} photograph, {view} view of the detailed mesh](figures/{role}_input_{view}_view.png)")
            if result.get("residual") is not None:
                paragraphs.append(f"The median distance between DECA's projected points and the 68 image-detector points was {result['residual']:.1f} pixels in the 224-pixel crop. This tests 2D agreement. FAN also supplied the crop, and its far-side profile landmarks are estimates.")
        else:
            paragraphs.append(f"![{role.capitalize()} attempt, actual error output](figures/{role}_input_error.png)")
    paragraphs.append("## Analysis and limitations")
    if fr:
        rows = ["| Feature width / outer-eye distance | Frontal photo | Projected frontal fit |", "| --- | ---: | ---: |"]
        for name,(photograph, model) in fr.items():
            rows.append(f"| {name.capitalize()} | {photograph:.1f}% | {model:.1f}% |")
        paragraphs.extend(["I compared horizontal facial proportions using distances between approximate image landmarks. Expressing each span as a percentage of the distance between the outside eye corners allows a visual comparison across image scales.", "\n".join(rows)])
        best = min(fr, key=lambda x: abs(fr[x][1] - fr[x][0]))
        other = "mouth" if best == "nose" else "nose"
        if abs(abs(fr[best][1]-fr[best][0])-abs(fr[other][1]-fr[other][0])) >= 0.1:
            paragraphs.append(f"The {best} width ratio was closer to the photograph than the {other} ratio. Small differences can arise from landmark placement and the weak-perspective camera.")
        else:
            paragraphs.append("At the precision reported here, the differences in the two width ratios were similar.")
    if "frontal" in side_errors:
        paragraphs.append("For the independent check I used the actual profile photograph that was withheld from the frontal fit. I oriented the mesh so its nose pointed in the same direction as the profile photograph, and aligned the upper nasal bridge and lower chin using a 2D similarity transform. The table gives forward displacement relative to the real photo as a percentage of bridge-to-chin distance. Positive values indicate more forward projection in the model. The real-photo points were approximately digitised on the visible contour from the supplied image previews and rescaled to the source dimensions; they are not calibrated ground truth. The mesh points are standard midline FLAME landmarks. Their correspondence with the photo annotations is approximate.")
        table = ["| Mesh input | Nose tip | Upper lip | Lower lip |", "| --- | ---: | ---: | ---: |"]
        for role, err in side_errors.items():
            table.append(f"| {role.capitalize()} | {err['nose_tip']:+.1f}% | {err['upper_lip']:+.1f}% | {err['lower_lip']:+.1f}% |")
        paragraphs.append("\n".join(table))
        val = side_errors["frontal"]["nose_tip"]
        if abs(val) < 0.5:
            msg = "The frontal mesh placed the nose tip within 0.5% of the reference span in the forward direction."
        else:
            msg = f"The nose tip from the frontal fit fell {'ahead of' if val > 0 else 'behind'} the observed profile contour by about {abs(val):.1f}% of the reference span."
        paragraphs.append(msg + " The chin was an alignment anchor, so this comparison cannot independently validate its position. The private download includes a side-by-side image using exactly that alignment.")
        if "profile" in side_errors:
            p = abs(side_errors["profile"]["nose_tip"])
            change = p - abs(val)
            paragraphs.append(f"For the nose tip, the absolute forward discrepancy for the profile fit was {p:.1f}% of the anchor span. The change from the frontal fit was {change:+.1f} percentage points. The profile fit used this photograph as its input, so it is an in-view comparison.")
    if not outcomes["profile"]["ok"]:
        paragraphs.append("A profile-output comparison was unavailable. The logs above distinguish the failing processing stage. The input still provides a held-out check of the frontal fit.")
    paragraphs.extend([
        "The frontal photograph shows cheek width and the jaw outline, but the depth of the cheeks, the forward projection of the nose and the underside of the chin are weakly constrained. The profile gives a clearer depth contour on one side while hiding the opposite eye, cheek and jaw. Facial hair and shadows can alter the apparent jaw boundary. The dense face surface does not represent the hairstyle. Camera perspective, a slight change in head pitch and manual point placement can all affect these comparisons.",
        "A plausible rotation is evidence of a coherent rendered surface. Physical accuracy would require an independent calibrated reference, for example a structured-light scan registered to the model over the same visible face region. This assignment reports image proportions and normalized discrepancies only.",
        "## Contributions and sources",
        "I supplied the two photographs for this individual experiment. The reconstruction model, FLAME implementation and native demo are credited above. ChatGPT (Codex) helped prepare the environment, CPU rendering adapter, crop verification, approximate image annotations, labelled views and English report. The execution logs and measurements are generated from the actual run. [2D-FAN software](https://github.com/1adrianb/face-alignment)",
        "## Submission",
        "ORTUS receives the personal GitHub repository link, two original photographs and the labelled PNG views as individual files. If the profile failed, the folder contains the actual error capture. The private results folder also contains raw OBJ exports, crop previews and the same-side comparison. Provide lecturer access if the repository is private."
    ])
    if not outcomes["frontal"]["ok"]:
        paragraphs.insert(1, "**Incomplete run. The required frontal reconstruction failed.** The logs describe this diagnostic run.")
    path.write_text("\n\n".join(paragraphs)+"\n", encoding="utf-8")


def defence(outcomes, offsets):
    frontal = outcomes["frontal"]["ok"]
    profile = outcomes["profile"]["ok"]
    views = 2 * sum(result["ok"] for result in outcomes.values())
    text = [
        "# Preparazione alla defence",
        "## Come spiegare il mio lavoro",
        "Ho preso due fotografie. Ho passato prima la frontale a DECA e poi, separatamente, quella di profilo. L'immagine visibile determina indizi come i contorni del naso e della bocca. Una sola proiezione lascia ambigua la profondità. La rete usa le regolarità apprese durante l'addestramento per stimarla.",
        "Quando FAN trova 68 punti validi, questi servono a ritagliare il volto; altrimenti uso un ritaglio quadrato manuale. DECA usa quel ritaglio da 224 × 224 per stimare forma, espressione e posa. FLAME trasforma questi parametri in una superficie 3D di base. Il ramo di dettaglio produce una mappa di spostamenti per affinare la superficie. Posso mostrare la differenza aprendo il file OBJ di base e quello dettagliato.",
        "Per le figure ho ruotato la stessa mesh. Nella verifica indipendente ho confrontato la vista laterale della mesh frontale con la mia vera foto di profilo. Ho allineato radice del naso e mento e poi controllato la sporgenza del naso e delle labbra. I due punti usati per allineare le immagini non sono una verifica indipendente di se stessi."
    ]
    if "frontal" in offsets:
        val = offsets["frontal"]["nose_tip"]
        loc = "più avanti" if val > 0 else "più indietro"
        text.append(f"Nella mia esecuzione la punta del naso stimata dalla frontale risulta circa {abs(val):.1f}% {loc} rispetto al riferimento, usando come unità la distanza fra i due punti di allineamento. È una discrepanza dell'immagine. Per un errore in millimetri servirebbe una scansione calibrata, con una registrazione 3D documentata.")
    if not profile:
        text.append("Il profilo non ha prodotto una mesh verificata. Mostro la cattura del log e i tentativi registrati nel README.")
    text.extend([
        "## Griglia e file",
        "| Criterio | Punti possibili | Evidenza |\n| --- | ---: | --- |\n"
        "| Foto e preprocessing | 2 | Due fotografie originali separate in ORTUS, procedura e ritagli documentati |\n"
        f"| Configurazione e inferenza | 3 | Frontale: {'mesh esportata' if frontal else 'obiettivo mancante'}. Profilo: {'mesh esportata' if profile else 'tentativo con errore documentato'} |\n"
        f"| Viste etichettate | 2 | {views} viste valide da OBJ, due per mesh riuscita |\n"
        "| Riproducibilità e GitHub | 2 | Commit, sorgenti, comandi, ambiente e log nella cartella GitHub. Pubblicare sul proprio account e verificare accesso docente |\n"
        "| Analisi e limiti | 1 | Proporzioni frontali e verifica su profilo quando disponibili, regioni nascoste e limiti nel README |",
        "Estrai lo ZIP. Per ruotare il modello con il mouse apri Private/Viewer/Visore_3D.html nella cartella estratta. Apri in alternativa il file *_detail.obj in MeshLab. La cartella GitHub contiene i file da pubblicare. Su ORTUS carica separatamente i file di ORTUS/ e aggiungi l'URL del repository."
    ])
    return "\n\n".join(text) + "\n"
